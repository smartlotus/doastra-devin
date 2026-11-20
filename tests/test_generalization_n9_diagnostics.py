"""P0 offline audit semantics: transitions, rankings, resampling, coincidence, trace sample.

The real-data import path (import_formal_run) needs the completed N9 run and final package and is
exercised by the operator's n9-audit run; these tests pin the computed semantics on synthetic
records with the same schema, so a bad refactor cannot pass silently.
"""
import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.generalization import n9_diagnostics as diag


def payload():
    rows = []
    for model in ('act_d24_3101', 'act_d24_3102', 'diffusion_d24_4301'):
        for condition, kind in (('home', 'home'), ('joint_x_m020', 'joint'), ('joint_x_p020', 'joint'),
                                ('target_y_m020', 'target')):
            for seed in range(91000, 91010):
                success = {'home': seed % 10 < 3, 'joint_x_m020': seed % 10 == 3,
                           'joint_x_p020': seed % 10 in (3, 4), 'target_y_m020': seed % 10 < 2}[condition]
                rows.append({'model_id': model, 'condition_id': condition, 'kind': kind,
                             'reset_seed': seed, 'valid': True, 'success': success})
    return {'schema': 'post-n9-transition-audit-v1', 'models': ['act_d24_3101', 'act_d24_3102', 'diffusion_d24_4301'],
            'conditions': ['home', 'joint_x_m020', 'joint_x_p020', 'target_y_m020', 'joint_y_m020', 'joint_y_p020'],
            'records': rows}


class TransitionTests(unittest.TestCase):
    def test_four_states_reconcile_with_pairs(self):
        table = diag.transition_table(payload())
        for row in table:
            self.assertEqual(row['retained_success'] + row['loss'] + row['gain'] + row['both_fail'], row['pairs'])
            self.assertEqual(row['home_success_pairs'], row['retained_success'] + row['loss'])
        row = next(r for r in table if r['model_id'] == 'act_d24_3101' and r['condition_id'] == 'joint_x_m020')
        self.assertEqual((row['gain'], row['loss'], row['retained_success']), (1, 3, 0))
        self.assertEqual(row['loss_home_rate'], 1.0)

    def test_target_only_rows_carry_marginals_and_eligibility_note(self):
        table = diag.transition_table(payload())
        target = next(r for r in table if r['condition_id'] == 'target_y_m020')
        self.assertTrue(target['target_only'])
        self.assertIn('pair', target['eligibility_note'])
        joint = next(r for r in table if r['condition_id'] == 'joint_x_m020')
        self.assertFalse(joint['target_only'])

    def test_missing_condition_row_is_absent_not_imagined(self):
        p = payload()
        table = diag.transition_table(p)
        missing = [r for r in table if r['condition_id'] in ('joint_y_m020', 'joint_y_p020')]
        self.assertEqual(missing, [])


class RankingTests(unittest.TestCase):
    def test_three_rules_share_budget_and_capacity(self):
        candidates = ['joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020']
        proposals = diag.rank_allocations(payload(), candidates, budget=16, max_per_cell=8)
        for rule in ('balanced', 'raw_failure', 'paired_risk'):
            quotas = proposals[rule]['quotas']
            self.assertEqual(sum(quotas.values()), 16)
            self.assertTrue(all(q <= 8 for q in quotas.values()))
            self.assertFalse(proposals[rule]['execution_enabled'])
        self.assertEqual({k: v for k, v in proposals['balanced']['quotas'].items() if k != 'home'},
                         {name: 4 for name in candidates})
        self.assertEqual(proposals['balanced']['quotas']['home'], 0)
        self.assertIn('teachers', proposals['teacher_inputs'])

    def test_zero_anchor_conditions_do_not_crash_ranking(self):
        p = payload()
        home = {row['reset_seed'] for row in p['records']
                if row['condition_id'] == 'home' and row['model_id'] == 'act_d24_3101'}
        p['records'] = [row for row in p['records'] if not (row['condition_id'] == 'joint_y_m020')]
        proposals = diag.rank_allocations(p, ['joint_x_m020', 'joint_x_p020', 'joint_y_m020'],
                                          budget=16, max_per_cell=8)
        self.assertEqual(sum(proposals['paired_risk']['quotas'].values()), 16)

    def test_string_boolean_records_are_refused(self):
        p = payload()
        for row in p['records']:
            if row['model_id'] == 'act_d24_3101' and row['condition_id'] == 'home':
                row['valid'] = 'true'
                break
        with self.assertRaises(ValueError):
            diag.rank_allocations(p, ['joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020'],
                                  budget=16, max_per_cell=8)

    def test_block_resample_is_deterministic_and_reports_variation(self):
        p = payload()
        first = diag.block_resample(p, ['joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020'],
                                    budget=16, max_per_cell=8, replicates=25)
        second = diag.block_resample(p, ['joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020'],
                                     budget=16, max_per_cell=8, replicates=25)
        self.assertEqual(first, second)
        self.assertEqual(first['replicates'], 25)
        self.assertIn('paired_equals_raw_frequency', first)
        for rule in ('balanced', 'raw_failure', 'paired_risk'):
            self.assertIn('top_condition_frequency', first['rules'][rule])

    def test_coincidence_reports_quota_vectors(self):
        result = diag.allocation_coincidence(payload(), ['joint_x_m020', 'joint_x_p020'],
                                             budget=16, max_per_cell=8)
        self.assertIn('quota_vectors', result)
        self.assertFalse(result.get('execution_enabled', False))
        self.assertTrue(all(sum(v.values()) == 16 for v in result['quota_vectors'].values()))


class TraceSampleTests(unittest.TestCase):
    def test_sample_is_bounded_and_marks_empty_classes(self):
        p = payload()
        for row in p['records']:
            row['final_dxy'] = 0.01
            row['final_yaw_error_deg'] = 1.0
            row['coverage'] = 0.5
            row['steps'] = 100
            row['timeout'] = False
            row['trace'] = f'traces/{row["model_id"]}-{row["reset_seed"]}.npz'
        result = diag.trace_sample(p, 'runs/n9_spatial_response_5703c375964a')
        keys = [(row['model_id'], row['condition_id'], row['class'], row['reset_seed']) for row in result['sample']]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(all(91000 <= row['reset_seed'] <= 91009 for row in result['sample']))
        per_class = {}
        for row in result['sample']:
            per_class.setdefault((row['model_id'], row['condition_id'], row['class']), []).append(row['reset_seed'])
        self.assertTrue(all(len(v) <= 2 for v in per_class.values()))
        self.assertIn('home_reference', {row['class'] for row in result['sample']})
        self.assertIn('unobservable', result)
        empty_text = json.dumps(result['empty_classes'])
        self.assertIn('gain: empty', empty_text)  # no condition ever gains in this fixture


if __name__ == '__main__':
    unittest.main()
