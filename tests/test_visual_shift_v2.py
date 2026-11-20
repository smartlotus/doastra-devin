"""Pre-registered contracts for L1 visual-shift pilot v2: the checkpoint rule and its guards."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import visual_shift_v2 as v2  # noqa: E402

CONFIG = ROOT / 'configs/generalization/l1_visual_shift_v2.json'


def write_receipt(checkpoint_dir, value):
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    (Path(checkpoint_dir) / 'checkpoint.json').write_text(
        __import__('json').dumps({'validation_l1': value}), encoding='utf-8')


class V2ContractTests(unittest.TestCase):
    def config(self):
        return v2.load_config(CONFIG)

    def test_v2_config_is_accepted_and_bound(self):
        cfg = self.config()
        self.assertEqual(len(cfg['data']['training_ids']), 24)
        self.assertEqual(cfg['training']['updates'], 5000)
        self.assertEqual(cfg['training']['schedule_denominator'], 5000)
        self.assertEqual(cfg['optimizer_seeds'], [4404, 4405, 4406])
        self.assertEqual([w['seed_base'] for w in cfg['evaluation_windows']],
                         [150300, 150400, 150500])
        self.assertEqual(cfg['parent_protocol'], 'l1-visual-shift-pilot-v1')

    def test_only_two_checkpoint_rules_are_registered(self):
        self.assertEqual(v2.CHECKPOINT_RULES, ('validation_best_five_cell_5ep', 'fixed_step_001000'))
        cfg = self.config()
        self.assertEqual(cfg['checkpoint_rule']['id'], 'validation_best_five_cell_5ep')
        self.assertTrue(cfg['checkpoint_rule']['registered_before_training'])
        self.assertTrue(cfg['checkpoint_rule']['matched_across_arms'])

    def test_rejects_a_rule_invented_after_outcomes(self):
        cfg = self.config()
        broken = dict(cfg)
        broken['checkpoint_rule'] = dict(cfg['checkpoint_rule'], id='lowest_val_loss_over_closed_loop')
        with self.assertRaises(ValueError):
            v2.validate(broken)
        broken = dict(cfg)
        broken['checkpoint_rule'] = dict(cfg['checkpoint_rule'], registered_before_training=False)
        with self.assertRaises(ValueError):
            v2.validate(broken)
        broken = dict(cfg)
        broken['checkpoint_rule'] = dict(cfg['checkpoint_rule'], matched_across_arms=False)
        with self.assertRaises(ValueError):
            v2.validate(broken)

    def test_rejects_reusing_v1_seeds_or_windows(self):
        cfg = self.config()
        broken = dict(cfg)
        broken['optimizer_seeds'] = [4401, 4404, 4405]
        with self.assertRaises(ValueError):
            v2.validate(broken)
        broken = dict(cfg)
        broken['evaluation_windows'] = [{'seed_pair': 1, 'seed_base': 150000, 'count': 100},
                                        {'seed_pair': 2, 'seed_base': 150400, 'count': 100},
                                        {'seed_pair': 3, 'seed_base': 150500, 'count': 100}]
        with self.assertRaises(ValueError):
            v2.validate(broken)

    def test_rejects_unfrozen_training_or_screen_drift(self):
        cfg = self.config()
        broken = dict(cfg)
        broken['training'] = dict(cfg['training'], schedule_denominator=100)
        with self.assertRaises(ValueError):
            v2.validate(broken)
        broken = dict(cfg)
        broken['screen'] = dict(cfg['screen'], mean_shifted_gain_min=0.02)
        with self.assertRaises(ValueError):
            v2.validate(broken)

    def test_resolve_checkpoint_reads_receipts_not_outcomes(self):
        """The rule resolves from the run's own validation receipts; success never enters."""
        import tempfile
        cfg = self.config()
        jobs = v2.training_jobs(cfg)
        with tempfile.TemporaryDirectory(dir=ROOT / 'reports/l1_visual_shift') as tmp:
            root = Path(tmp)
            for job in jobs:
                name = f"train_{job['arm'].lower()}_seed{job['optimizer_seed']}"
                for step, value in (('000100', 0.80), ('001000', 0.62), ('002000', 0.41),
                                    ('003000', 0.45), ('004000', 0.52), ('005000', 0.60)):
                    write_receipt(root / name / 'checkpoints' / f'step_{step}', value)
            resolved = v2.resolve_checkpoint(cfg, root)
            self.assertEqual(len(resolved), 6)
            self.assertEqual({value['step'] for value in resolved.values()}, {2000})
            self.assertTrue(all(value['rule'] == 'validation_best_five_cell_5ep'
                                for value in resolved.values()))
            for value in resolved.values():
                self.assertTrue(value['checkpoint'].endswith('step_002000'))

    def test_fixed_rule_points_at_001000(self):
        import tempfile
        cfg = self.config()
        cfg = dict(cfg)
        cfg['checkpoint_rule'] = dict(cfg['checkpoint_rule'], id='fixed_step_001000')
        jobs = v2.training_jobs(cfg)
        with tempfile.TemporaryDirectory(dir=ROOT / 'reports/l1_visual_shift') as tmp:
            root = Path(tmp)
            for job in jobs:
                name = f"train_{job['arm'].lower()}_seed{job['optimizer_seed']}"
                write_receipt(root / name / 'checkpoints' / 'step_001000', 0.62)
                write_receipt(root / name / 'checkpoints' / 'step_005000', 0.60)
            resolved = v2.resolve_checkpoint(cfg, root)
            self.assertEqual({value['step'] for value in resolved.values()}, {1000})
            self.assertTrue(all(v['checkpoint'].endswith('step_001000') for v in resolved.values()))

    def test_untrained_and_missing_checkpoints_are_not_candidates(self):
        import tempfile
        cfg = self.config()
        jobs = v2.training_jobs(cfg)
        with tempfile.TemporaryDirectory(dir=ROOT / 'reports/l1_visual_shift') as tmp:
            root = Path(tmp)
            job = jobs[0]
            name = f"train_{job['arm'].lower()}_seed{job['optimizer_seed']}"
            (root / name / 'checkpoints' / 'step_000000').mkdir(parents=True)
            with self.assertRaises(ValueError):
                v2.resolve_checkpoint(cfg, root)

    def test_matrix_is_six_models_thirty_cells(self):
        cfg = self.config()
        matrix_jobs = v2.training_jobs(cfg)
        cells = v2.evaluation_cells(cfg, matrix_jobs)
        self.assertEqual(len(matrix_jobs), 6)
        self.assertEqual(len(cells), 30)
        self.assertEqual(len({c['condition'] for c in cells}), 5)
        digest12 = v2.protocol_digest(cfg)[:12]
        self.assertTrue(matrix_jobs[0]['run'].startswith(f'runs/l1_visual_shift_{digest12}/'))
        self.assertNotIn('augmented', matrix_jobs[0]['run'])

    def test_v2_needs_its_own_authorization_and_v1_does_not_transfer(self):
        marker = ROOT / 'reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V2.json'
        if marker.exists():
            self.skipTest('a v2 authorization file is present')
        with self.assertRaises(PermissionError):
            v2.require_launch_authorization('a test action')

    def test_v2_cites_the_v1_observation_that_motivated_the_change(self):
        cfg = self.config()
        source = cfg['provenance']['v1_observation']
        self.assertTrue((ROOT / source).is_file())
        body = (ROOT / source).read_text(encoding='utf-8')
        self.assertIn('0/100', body)


if __name__ == '__main__':
    unittest.main()
