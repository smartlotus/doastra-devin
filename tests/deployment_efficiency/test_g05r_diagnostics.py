"""CPU tests for the two Phase-5 offline diagnostics.

Both tools are `read-only analysis`, and both carry pre-registered thresholds.
The tests pin exactly that: the arithmetic of the thresholds (including the
"not measurable" case), the coverage shares on a synthetic episode whose answer
is known by construction, and the refusal path of the GPU probe.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import g05r_diagnostics as diag  # noqa: E402
from research.deployment_efficiency import g05r_pose_probe as probe_mod  # noqa: E402


def write_episode(path, *, dxy, yaw, frames=None):
    """A tiny expert NPZ with just the truth arrays the diagnostics read."""
    count = len(dxy)
    payload = {
        'dxy': np.asarray(dxy, dtype=float),
        'yaw_error_deg': np.asarray(yaw, dtype=float),
        'block_xy': np.zeros((count, 2)),
        'target_xy': np.zeros((count, 2)),
        'block_yaw': np.asarray(yaw, dtype=float) / 57.29577951308232,
        'target_yaw': np.zeros(count),
    }
    if frames is not None:
        payload.update(frames)
    with open(path, 'wb') as stream:
        np.savez(stream, **payload)
    return path


def dataset_document(root, rows):
    return root / 'dataset.json', {
        'schema_version': 1, 'source': 'simulation_expert',
        'episodes': rows, 'learner_features': [], 'privileged_state': {},
    }


class TriggerArithmetic(unittest.TestCase):
    """The pre-registered thresholds, applied to known inputs."""

    def test_sparse_near_goal_fires(self):
        verdict = diag.trigger_verdicts(near_share=0.01, balance=0.2, outside_mean=0.0)
        self.assertTrue(verdict['near_goal_yaw_sparse']['fired'])

    def test_dense_near_goal_does_not_fire(self):
        verdict = diag.trigger_verdicts(near_share=0.40, balance=1.0, outside_mean=0.0)
        self.assertFalse(verdict['near_goal_yaw_sparse']['fired'])
        # The sign half is satisfied (balance 1.0) but the share half is not, and the
        # trigger requires both: this is the exact case the real data produced.
        self.assertFalse(verdict['rotation_pattern_missing']['fired'])

    def test_rotation_pattern_fires_only_with_both_halves(self):
        verdict = diag.trigger_verdicts(near_share=0.01, balance=0.95, outside_mean=0.0)
        self.assertTrue(verdict['rotation_pattern_missing']['fired'])

    def test_off_manifold_without_receipts_is_not_measurable(self):
        verdict = diag.trigger_verdicts(near_share=0.4, balance=0.0, outside_mean=None)
        self.assertIsNone(verdict['off_manifold_recovery']['fired'])

    def test_off_manifold_fires_at_the_registered_share(self):
        self.assertTrue(diag.trigger_verdicts(near_share=0.4, balance=0.0,
                                              outside_mean=0.95)[
            'off_manifold_recovery']['fired'])
        self.assertFalse(diag.trigger_verdicts(near_share=0.4, balance=0.0,
                                               outside_mean=0.5)[
            'off_manifold_recovery']['fired'])

    def test_percentiles_handle_an_empty_sample(self):
        self.assertTrue(all(value is None for value in diag.percentiles([]).values()))
        self.assertAlmostEqual(diag.percentiles([1.0, 3.0])['50'], 2.0)


class CoverageAudit(unittest.TestCase):
    """The audit on material whose answer is known by construction.

    One shared scratch root per class: the host guard terminates a process that has
    performed too many temporary directory removals, so each test gets a
    subdirectory instead of its own ``TemporaryDirectory``.
    """

    @classmethod
    def setUpClass(cls):
        cls._root = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls._base = Path(cls._root.name)

    @classmethod
    def tearDownClass(cls):
        cls._root.cleanup()

    def setUp(self):
        self.root = self._base / self._testMethodName
        self.root.mkdir(parents=True, exist_ok=True)

    def _dataset(self, rows):
        path, doc = dataset_document(self.root, rows)
        path.write_text(json.dumps(doc), encoding='utf-8')
        return path

    def test_near_goal_share_and_dilution(self):
        # Two frames: one far with a large yaw error, one near the target with the
        # same yaw error. Exactly one of two frames is a near-goal rotation frame,
        # and it sits in the last quarter, so both shares are pinned.
        episode = write_episode(self.root / 'ep0.npz', dxy=[0.10, 0.010], yaw=[10.0, 10.0])
        path = self._dataset([{'id': 'ep0', 'path': str(episode), 'split': 'train',
                               'cell': 'home', 'frames': 2}])
        report = diag.audit(splits=('train',), run=self.root / 'no-run',
                            dataset_path=path)
        self.assertEqual(report['frames']['total'], 2)
        self.assertEqual(report['near_goal_rotation']['frames'], 1)
        self.assertAlmostEqual(report['near_goal_rotation']['share_of_frames'], 0.5)
        self.assertAlmostEqual(report['dilution']['share_of_frames_in_last_quarter'], 0.5)
        self.assertEqual(report['near_goal_rotation']['per_cell']['home']['frames'], 1)
        self.assertIsNone(report['inputs']['g05f_run'])
        self.assertEqual(report['off_manifold_failures']['per_model'], {})
        self.assertIsNone(report['registered_triggers']['off_manifold_recovery']['fired'])
        self.assertIn('verdict', report)
        self.assertTrue(report['caveats'])
        self.assertTrue(report['not_available'])
        self.assertEqual(sorted(report['plan_candidates']),
                         ['a_proprio_two_frame', 'b_spatial_vision', 'c_domain_matched'])

    def test_failure_distance_uses_the_summary_space(self):
        episode = write_episode(self.root / 'ep0.npz',
                                dxy=[0.2, 0.15, 0.1, 0.05, 0.02, 0.01],
                                yaw=[60.0, 50.0, 40.0, 30.0, 20.0, 10.0])
        path = self._dataset([{'id': 'ep0', 'path': str(episode), 'split': 'train',
                               'cell': 'home', 'frames': 6}])
        run = self.root / 'run'
        (run / 'receipts').mkdir(parents=True, exist_ok=True)
        # One failure sitting exactly on the cloud centre, one far outside it.
        for index, (dxy, yaw) in enumerate(((0.05, 30.0), (0.5, 120.0))):
            (run / 'receipts' / f'u{index}.json').write_text(json.dumps(
                {'kind': 'quality', 'model_id': 'BC_ONLY_seed5101', 'success': False,
                 'final_dxy': dxy, 'final_yaw_error_deg': yaw}), encoding='utf-8')
        report = diag.audit(splits=('train',), run=run, dataset_path=path)
        model = report['off_manifold_failures']['per_model']['BC_ONLY_seed5101']
        self.assertEqual(model['failures'], 2)
        self.assertGreater(model['share_outside_expert_p99'], 0.0)
        self.assertLessEqual(model['share_outside_expert_p99'], 1.0)
        self.assertIn('summary', report['off_manifold_failures']['space'])

    def test_successful_episodes_are_not_counted_as_failures(self):
        episode = write_episode(self.root / 'ep0.npz', dxy=[0.2, 0.01], yaw=[30.0, 1.0])
        path = self._dataset([{'id': 'ep0', 'path': str(episode), 'split': 'train',
                               'cell': 'home', 'frames': 2}])
        run = self.root / 'run'
        (run / 'receipts').mkdir(parents=True, exist_ok=True)
        (run / 'receipts' / 'ok.json').write_text(json.dumps(
            {'kind': 'quality', 'model_id': 'BC_ONLY_seed5101', 'success': True,
             'final_dxy': 0.01, 'final_yaw_error_deg': 1.0}), encoding='utf-8')
        report = diag.audit(splits=('train',), run=run, dataset_path=path)
        self.assertEqual(report['off_manifold_failures']['per_model'], {})


class RidgeProbe(unittest.TestCase):
    def test_recovers_a_linear_signal_and_rejects_noise(self):
        generator = np.random.default_rng(0)
        train_x = generator.normal(size=(200, 8))
        eval_x = generator.normal(size=(100, 8))
        weights = generator.normal(size=(8, 2))
        train_y = train_x @ weights
        eval_y = eval_x @ weights
        r2, _weights = probe_mod.ridge_r2(train_x, train_y, eval_x, eval_y)
        self.assertGreater(r2, 0.99)
        noise_r2, _ = probe_mod.ridge_r2(train_x, generator.normal(size=(200, 2)),
                                         eval_x, generator.normal(size=(100, 2)))
        self.assertLess(noise_r2, 0.2)

    def test_pose_targets_are_relative_and_trigonometric(self):
        xy, yaw = probe_mod.pose_targets(np.array([[0.3, 0.2]]), np.array([[0.1, 0.1]]),
                                         np.array([np.pi / 2]), np.array([0.0]))
        self.assertTrue(np.allclose(xy, [[0.2, 0.1]]))
        self.assertTrue(np.allclose(yaw, [[1.0, 0.0]], atol=1e-9))


class PoseProbeRefusal(unittest.TestCase):
    """The GPU path is gated; the gate is checked in-process, without a child run."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name) / 'run'

    def test_cpu_needs_no_authorization(self):
        self.assertIsNone(probe_mod.require_authorization(self.run, 'digest', device='cpu'))

    def test_cuda_without_authorization_is_refused(self):
        message = probe_mod.require_authorization(self.run, 'digest', device='cuda')
        self.assertIn('REFUSED', message)
        self.assertIn('pose-linear-probe', message)

    def test_an_authorization_for_another_digest_or_action_is_refused(self):
        self.run.mkdir(parents=True, exist_ok=True)
        (self.run / 'authorization.json').write_text(json.dumps(
            {'schema': 'deployment-efficiency-authorization-v1',
             'execution_enabled': True, 'authorized_by_user': 'test',
             'authorized_actions': ['something-else'],
             'protocol_digest': 'digest', 'cap_hours': 1.0}), encoding='utf-8')
        self.assertIn('REFUSED',
                      probe_mod.require_authorization(self.run, 'digest', device='cuda'))
        (self.run / 'authorization.json').write_text(json.dumps(
            {'schema': 'deployment-efficiency-authorization-v1',
             'execution_enabled': True, 'authorized_by_user': 'test',
             'authorized_actions': ['pose-linear-probe'],
             'protocol_digest': 'another-digest', 'cap_hours': 1.0}), encoding='utf-8')
        self.assertIn('REFUSED',
                      probe_mod.require_authorization(self.run, 'digest', device='cuda'))

    def test_a_matching_authorization_passes_the_gate(self):
        self.run.mkdir(parents=True, exist_ok=True)
        (self.run / 'authorization.json').write_text(json.dumps(
            {'schema': 'deployment-efficiency-authorization-v1',
             'execution_enabled': True, 'authorized_by_user': 'test',
             'authorized_actions': ['pose-linear-probe'],
             'protocol_digest': 'digest', 'cap_hours': 1.0}), encoding='utf-8')
        self.assertIsNone(probe_mod.require_authorization(self.run, 'digest', device='cuda'))


if __name__ == '__main__':
    unittest.main()
