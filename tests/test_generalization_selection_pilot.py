"""P2 selection-pilot contracts: pool provenance, exact-size equal arms, capacity and windows.

Also covers the raw shifted-failure baseline and the two-teacher equal aggregation the paired
score must beat, plus the coincidence-to-simplicity decision input.
"""
import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.generalization import selection_pilot as pilot
from research.generalization.acquisition import aggregate_scores, paired_scores, raw_failure_scores
from research.generalization.contracts import digest, read_json

DRAFT = ROOT / 'configs/generalization/post_n9_selection_draft.json'
CONDITIONS = ['joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020']


def draft():
    return copy.deepcopy(read_json(DRAFT))


def pool(cohort='cohort_a', per_condition=8, attempt_surplus=True, seed0=130000):
    rows = []
    seed = seed0
    for cell in ['home'] + CONDITIONS:
        attempts = 16 if attempt_surplus else per_condition
        for index in range(attempts):
            rows.append({'id': f'{cohort}-{cell}-{index}', 'sha256': digest(f'{cell}-{index}-{seed}'),
                         'cohort': cohort, 'cell': cell, 'seed': seed, 'split': 'train',
                         'source': 'simulation_expert', 'accepted': index < per_condition})
            seed += 1
    return rows


class DesignValidationTests(unittest.TestCase):
    def test_registered_draft_validates(self):
        self.assertEqual(pilot.compile_pilot_plan(draft())['training_runs'], 18)

    def test_evaluation_window_overlaps_n9_is_refused(self):
        cfg = draft()
        cfg['seed_windows']['evaluation'] = [91000, 91059]
        with self.assertRaises(ValueError):
            pilot.validate_selection_design(cfg)

    def test_evaluation_total_must_follow_the_matrix(self):
        cfg = draft()
        cfg['evaluation']['total_episodes'] = 5401
        with self.assertRaises(ValueError):
            pilot.validate_selection_design(cfg)

    def test_occupied_windows_are_refused(self):
        cfg = draft()
        with self.assertRaises(ValueError):
            pilot.validate_selection_design(cfg, occupied=[{'start': 140010, 'end': 140030, 'source': 'other-stage'}])

    def test_teacher_aggregation_change_is_refused(self):
        cfg = draft()
        cfg['teachers_aggregation'] = 'available_mean'
        with self.assertRaises(ValueError):
            pilot.validate_selection_design(cfg)

    def test_compiled_plan_reports_costs(self):
        plan = pilot.compile_pilot_plan(draft())
        self.assertEqual(plan['evaluation_episodes'], 5400)
        self.assertEqual(plan['candidate_attempts_total'], 240)
        self.assertEqual(plan['training_updates_total'], 18 * 5000)
        self.assertFalse(plan['execution_enabled'])


class PoolProvenanceTests(unittest.TestCase):
    def test_short_cohort_is_infeasible_without_refill(self):
        rows = [row for row in pool() if row['id'] != 'cohort_a-home-7']
        with self.assertRaises(ValueError, msg='infeasible') as caught:
            pilot.pool_provenance(rows, 'cohort_a', draft())
        self.assertIn('INFEASIBLE', str(caught.exception))

    def test_duplicate_attempt_identity_is_refused(self):
        rows = pool()
        rows[3] = copy.deepcopy(rows[0])
        with self.assertRaises(ValueError):
            pilot.pool_provenance(rows, 'cohort_a', draft())

    def test_candidate_view_is_first_eight_in_frozen_order(self):
        provenance = pilot.pool_provenance(pool(), 'cohort_a', draft())
        for cell, members in provenance['candidate_view'].items():
            self.assertEqual(len(members), 8)
            self.assertEqual(members, sorted(members))
        self.assertIn('never the best-looking', draft()['candidate_view_rule'])

    def test_provenance_digest_is_order_stable(self):
        first = pilot.pool_provenance(pool(), 'cohort_a', draft())
        shuffled = list(reversed(pool()))
        second = pilot.pool_provenance(shuffled, 'cohort_a', draft())
        self.assertEqual(first['pool_identity'], second['pool_identity'])


class EqualSizeSelectionTests(unittest.TestCase):
    def test_balanced_arm_is_equal_share(self):
        selection = pilot.select_members(pool(), 'cohort_a', 'balanced', draft())
        self.assertEqual(selection['equal_size_check'],
                         {'total': 24, 'home': 8, 'shifted': 16, 'min_per_shifted_met': True,
                          'max_per_shifted_met': True})
        self.assertEqual(set(selection['quota_vector'].values()), {4})
        self.assertEqual(len(selection['members']), len(set(selection['members'])))

    def test_score_arm_consumes_the_registered_quota_vector(self):
        quotas = {'joint_x_m020': 8, 'joint_x_p020': 4, 'joint_y_m020': 2, 'joint_y_p020': 2}
        selection = pilot.select_members(pool(cohort='cohort_b'), 'cohort_b', 'paired_risk', draft(), quota_vector=quotas)
        self.assertEqual(selection['per_condition_counts'], quotas)
        self.assertEqual(len(selection['home_members']), 8)

    def test_quota_vector_capacity_and_sum_violations(self):
        for bad in ({'joint_x_m020': 17, 'joint_x_p020': -1, 'joint_y_m020': 0, 'joint_y_p020': 0},
                    {'joint_x_m020': 8, 'joint_x_p020': 4, 'joint_y_m020': 4}, ):
            with self.assertRaises(ValueError, msg=str(bad)):
                pilot.select_members(pool(), 'cohort_a', 'raw_failure', draft(), quota_vector=bad)
        over = {'joint_x_m020': 9, 'joint_x_p020': 3, 'joint_y_m020': 2, 'joint_y_p020': 2}
        with self.assertRaises(ValueError):
            pilot.select_members(pool(), 'cohort_a', 'raw_failure', draft(), quota_vector=over)
        zero_cell = {'joint_x_m020': 0, 'joint_x_p020': 9, 'joint_y_m020': 4, 'joint_y_p020': 3}
        with self.assertRaises(ValueError):
            pilot.select_members(pool(), 'cohort_a', 'raw_failure', draft(), quota_vector=zero_cell)

    def test_selection_is_deterministic_under_the_frozen_seed(self):
        first = pilot.select_members(pool(), 'cohort_a', 'balanced', draft())
        second = pilot.select_members(pool(), 'cohort_a', 'balanced', draft())
        self.assertEqual(first, second)
        changed = draft()
        changed['selection_seed'] = 860002
        other = pilot.select_members(pool(), 'cohort_a', 'balanced', changed)
        self.assertNotEqual(first['members'], other['members'])

    def test_all_arms_share_one_candidate_view(self):
        quotas = {'joint_x_m020': 6, 'joint_x_p020': 4, 'joint_y_m020': 3, 'joint_y_p020': 3}
        rows = pool()
        balanced = pilot.select_members(rows, 'cohort_a', 'balanced', draft())
        paired = pilot.select_members(rows, 'cohort_a', 'paired_risk', draft(), quota_vector=quotas)
        self.assertEqual(balanced['pool_identity'], paired['pool_identity'])
        self.assertEqual(len(balanced['members']), 24)
        self.assertEqual(len(paired['members']), 24)
        self.assertEqual(len(set(balanced['members']) | set(paired['members'])) <= 40, True)


class ScorerBaselineTests(unittest.TestCase):
    def test_raw_failure_ignores_home_pairs(self):
        records = [{'condition': 'home', 'reset_seed': s, 'valid': True, 'success': s < 2}
                   for s in range(10)]
        records += [{'condition': 'joint_x_m020', 'reset_seed': s, 'valid': True, 'success': s >= 5}
                    for s in range(10)]
        payload = {'schema': 'paired-development-outcomes-v1', 'split': 'development',
                   'checkpoint_id': 'teacher', 'records': records}
        raw = raw_failure_scores(payload, ['home', 'joint_x_m020'], (0, 9))
        self.assertEqual(raw[0]['shift_failures'], 5)
        self.assertAlmostEqual(raw[0]['score'], 0.5)
        paired = paired_scores(payload, ['home', 'joint_x_m020'], (0, 9))
        self.assertEqual(paired[0]['home_success_shift_failure'], 2)

    def test_conservative_aggregation_blocks_one_ineligible_teacher(self):
        def row(condition, value):
            return {'condition': condition, 'score': value, 'status': 'ELIGIBLE'}
        sets = [{'checkpoint_id': 'a', 'scores': [row('joint_x_m020', 0.8), row('joint_x_p020', 0.2)]},
                {'checkpoint_id': 'b', 'scores': [row('joint_x_m020', None), row('joint_x_p020', 0.4)]}]
        conservative = aggregate_scores(sets, 'conservative_mean')
        joint = {r['condition']: r for r in conservative['scores']}
        self.assertEqual(joint['joint_x_m020']['score'], None)
        self.assertIn('b', joint['joint_x_m020']['teachers_missing'])
        self.assertAlmostEqual(joint['joint_x_p020']['score'], 0.3)
        available = aggregate_scores(sets, 'available_mean')
        joint = {r['condition']: r for r in available['scores']}
        self.assertAlmostEqual(joint['joint_x_m020']['score'], 0.8)
        self.assertEqual(joint['joint_x_m020']['teachers_missing'], ['b'])


if __name__ == '__main__':
    unittest.main()
