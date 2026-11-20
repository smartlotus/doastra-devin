"""P1 repeat-diagnostic contracts: subset, repeat identity, streams, budget, pause scope."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.generalization import repeatability as rep
from research.generalization.contracts import read_json

DRAFT = ROOT / 'configs/generalization/post_n9_repeatability_draft.json'


def draft():
    return copy.deepcopy(read_json(DRAFT))


class DesignValidationTests(unittest.TestCase):
    def test_registered_draft_validates(self):
        cfg = rep.validate_repeat_design(draft())
        self.assertFalse(cfg['execution_enabled'])

    def test_execution_flag_or_status_flip_is_refused(self):
        for key, value in (('status', 'LAUNCHABLE'), ('execution_enabled', True)):
            cfg = draft()
            cfg[key] = value
            with self.assertRaises(ValueError, msg=key):
                rep.validate_repeat_design(cfg)

    def test_checkpoint_identity_drift_is_refused(self):
        cfg = draft()
        cfg['models'][0]['checkpoint'] = 'runs/n5_dose_response/train_d24_3101/checkpoints/step_009999'
        with self.assertRaises(ValueError):
            rep.validate_repeat_design(cfg)

    def test_subset_below_budget_note(self):
        cfg = rep.validate_repeat_design(draft())
        estimate = rep.cost_estimate(cfg)
        self.assertEqual(estimate['episodes'], 480)
        self.assertLess(estimate['active_hours'], cfg['budget']['total_active_hours_cap'])
        self.assertAlmostEqual(estimate['active_hours'], cfg['budget']['estimated_active_hours'], places=3)


class SubsetAndIdentityTests(unittest.TestCase):
    def test_subset_is_the_first_forty_by_index(self):
        self.assertEqual(rep.subset_resets(draft())[:3], [91000, 91001, 91002])
        self.assertEqual(rep.subset_resets(draft())[-1], 91039)
        self.assertEqual(len(rep.subset_resets(draft())), 40)

    def test_inference_streams_are_registered_distinct_and_repeat_sensitive(self):
        first = rep.derive_inference_seed('act_d24_3101', 1, 91000)
        again = rep.derive_inference_seed('act_d24_3101', 1, 91000)
        repeat2 = rep.derive_inference_seed('act_d24_3101', 2, 91000)
        other = rep.derive_inference_seed('act_d24_3102', 1, 91000)
        self.assertEqual(first, again)
        self.assertNotEqual(first, repeat2)
        self.assertNotEqual(first, other)
        self.assertTrue(all(rep.INFERENCE_SEED_BASE <= rep.derive_inference_seed('act_d24_3101', r, 91000)
                            < rep.INFERENCE_SEED_BASE + rep.INFERENCE_SEED_SPAN for r in (1, 2)))

    def test_repeat_identity_changes_keys_without_touching_n9_identities(self):
        cfg = rep.validate_repeat_design(draft())
        model = cfg['models'][0]
        processes = {'model.safetensors': 'a', 'policy_preprocessor.json': 'b', 'policy_postprocessor.json': 'c'}
        zero = rep.n9_module().stable_key(rep.JOB_SALT, rep.SCHEMA, 'n9-spatial-single-v1', 'x', model['mode'],
                                         'a', 'b', 'c', 'home', 'home', [0., 0.], 91000, 0, 1101000, 1000)
        one = rep.repeat_jobs(cfg, model, 1, processes, code='x')[0]
        self.assertNotEqual(one['key'], zero)
        self.assertEqual(one['repeat'], 1)
        self.assertNotEqual(one['inference_seed'], 1000000 + one['seed'])

    def test_no_key_collision_with_registered_n9_home_keys(self):
        result = rep.assert_no_n9_collision(draft())
        self.assertEqual(result['overlap'], 0)
        self.assertGreater(result['n9_home_keys'], 0)
        self.assertEqual(result['repeat_keys'], 6 * 2 * 40)

    def test_job_key_count_matches_matrix(self):
        cfg = rep.validate_repeat_design(draft())
        keys = set()
        for model in cfg['models']:
            for repeat in cfg['repeats']:
                jobs = rep.repeat_jobs(cfg, model, repeat, {'model.safetensors': 'a',
                                                            'policy_preprocessor.json': 'b',
                                                            'policy_postprocessor.json': 'c'}, code='x')
                self.assertEqual(len(jobs), 40)
                keys |= {job['key'] for job in jobs}
        self.assertEqual(len(keys), 480)


class PreparedPlanTests(unittest.TestCase):
    def test_prepare_run_is_bound_and_nonlaunchable(self):
        cfg = draft()
        with mock.patch.object(rep, 'batch_plans', return_value={}):
            plan = rep.prepare_run(cfg)
        self.assertEqual(plan['status'], 'PREPARED_NOT_EXECUTED')
        self.assertFalse(plan['execution_enabled'])
        self.assertTrue(plan['run'].startswith('runs/l1_repeat_home_'))
        self.assertIn('budget', plan)
        self.assertIn('inference_seed_rule', plan)
        self.assertIn(plan['identity'][:12], plan['run'])
        self.assertIn('P0 audit receipt present', plan['conditions_before_execution'])

    def test_prepare_run_refuses_a_reused_destination(self):
        cfg = draft()
        with mock.patch.object(rep, 'batch_plans', return_value={}):
            plan = rep.prepare_run(cfg)
        target = ROOT / plan['run']
        target.mkdir(parents=True, exist_ok=True)
        try:
            with self.assertRaises(ValueError):
                rep.prepare_run(cfg)
        finally:
            target.rmdir()

    def test_pause_identity_contract_mentions_batch_and_bytes(self):
        with mock.patch.object(rep, 'batch_plans', return_value={}):
            plan = rep.prepare_run(draft())
        contract = rep.pause_identity_contract(draft(), plan)
        self.assertEqual(contract['verdict'], 'PENDING_REAL_CYCLE')
        checks = contract['checks']
        self.assertIn('batch_membership_preserved', checks)
        self.assertIn('completed_bytes_intact', checks)


class PauseScopeTests(unittest.TestCase):
    def test_scope_of_each_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            control = Path(directory)
            self.assertFalse(rep.p1_stop_requested(control))
            for stage, honoured in ((rep.STAGE_ID, True), ('p1', True), ('n9', False), ('cubeplace', False),
                                    ('', True), (None, True), ('all', True), ('project', True)):
                (control / 'STOP').write_text(json.dumps({'stage': stage}), encoding='utf-8')
                self.assertEqual(rep.p1_stop_requested(control), honoured, msg=str(stage))
                (control / 'STOP').unlink()
            (control / 'STOP').write_text('not json', encoding='utf-8')
            self.assertTrue(rep.p1_stop_requested(control))


class RepeatLedgerTests(unittest.TestCase):
    def _node(self, run, model_id, repeat, outcomes, valid=True):
        node = run / f'{model_id}_home_repeat{repeat:02d}'
        (node / 'episodes').mkdir(parents=True, exist_ok=True)
        for seed, success in outcomes.items():
            (node / 'episodes' / f'{model_id}-{repeat}-{seed}.json').write_text(json.dumps({
                'seed': seed, 'repeat': repeat, 'success': success, 'valid': valid,
                'condition': 'home', 'variant': 'act_a0'}), encoding='utf-8')
        return node

    def test_repeat_ledger_compares_both_repeats_and_the_original(self):
        import shutil
        run = ROOT / '.runtime/p1_ledger_test_run'
        shutil.rmtree(run, ignore_errors=True)
        try:
            self._node(run, 'act_d24_3101', 1, {seed: seed < 3 for seed in range(91000, 91010)})
            self._node(run, 'act_d24_3101', 2, {seed: seed < 4 for seed in range(91000, 91010)})
            cfg = draft()
            cfg['source_n9']['final_report'] = 'reports/nonexistent/REPORT.json'
            payload = rep.repeat_analysis(run, 'runs/n9_spatial_response_5703c375964a', cfg)
            pairs = {(row['model_id'], row['comparison']) for row in payload['pairs']}
            self.assertIn(('act_d24_3101', 'original_vs_repeat1'), pairs)
            self.assertIn(('act_d24_3101', 'original_vs_repeat2'), pairs)
            self.assertIn(('act_d24_3101', 'repeat1_vs_repeat2'), pairs)
            self.assertIn('spatial_reference_error', payload)
            csv_rows = rep.repeat_csv_rows(payload)
            self.assertEqual(len(csv_rows), 1 + len(payload['pairs']))
            markdown = rep.repeat_diagnostics_markdown(payload, cfg)
            self.assertIn('Noise-vs-shift diagnostic', markdown)
            self.assertIn('does not isolate a causal spatial effect', markdown)
        finally:
            shutil.rmtree(run, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
