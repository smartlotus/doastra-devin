"""CPU-only counterexamples; no real simulation, GPU, or project data touched."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from research.diagnostics_20261010.evidence_audit import (
    EvidenceError, audit_project, audit_episode, _export,
)
from research.diagnostics_20261010.chunk_provenance import ChunkCapture, compare_saved_arrays
from research.diagnostics_20261010.attempt_capture import capture_attempt


class EvidenceFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / 'extensions/manipulation_lab/runs/evaluation/test_B_886102_xy_only'
        self.episode = self.run / 'episodes/000'
        self.episode.mkdir(parents=True)
        (self.root / 'reports').mkdir()
        spec = {'cube_half_size': .012, 'lift_height': .03,
                'place_tolerance': .018, 'max_delta': .008}
        self.manifest = {'identity_hash': 'freeze-test-id', 'identity': {'spec': spec}}
        (self.run / 'manifest.json').write_text(json.dumps(self.manifest), encoding='utf-8')
        self.actions = np.asarray([[.1, 0, 0, 1], [.3, .2, 0, -1]], dtype=float)
        self._write_trace()

    def _write_trace(self):
        n = len(self.actions)
        np.savez_compressed(
            self.episode / 'trace.npz', action=self.actions,
            fixed_contact=np.asarray([False, True, True]),
            moving_contact=np.asarray([False, True, True]),
            table_contact=np.asarray([True, False, False]),
            object_pose=np.asarray([[.24, .07, .012, 1, 0, 0, 0],
                                    [.24, .07, .052, 1, 0, 0, 0],
                                    [.24, .07, .052, 1, 0, 0, 0]]),
            goal_pose=np.asarray([[.24, .08, .012, 1, 0, 0, 0]] * 3),
            proposed_action=self.actions)
        trace_hash = hashlib.sha256((self.episode / 'trace.npz').read_bytes()).hexdigest()
        self.receipt = {'seed': 918003, 'index': 0, 'steps': n,
                        'identity': self.manifest['identity_hash'],
                        'trace_sha256': trace_hash,
                        'termination': 'policy_failure', 'success': False,
                        'error': 'Action leaves the development workspace',
                        'clipped_actions': 7}
        (self.episode / 'episode.json').write_text(json.dumps(self.receipt), encoding='utf-8')

    def test_no_fake_rejected_command_or_clip_time(self):
        item = audit_episode(self.episode / 'episode.json')
        self.assertTrue(item['trace_sha256_verified'])
        self.assertEqual(item['recorded_failure_class'], 'workspace_target_violation')
        self.assertEqual(item['accepted_actions'], 2)
        self.assertEqual(item['raw_clipping_attempt_count_receipt'], 7)
        self.assertFalse(item['raw_clip_step_indices_identifiable'])
        self.assertFalse(item['rejected_action_value_identifiable'])
        self.assertFalse(item['raw_action_field_present'])
        self.assertTrue(item['post_clip_pre_feedback_field_present'])
        self.assertTrue(item['observed_behavior']['ever_valid_lift_sampled'])

    def test_sha256_rejects_tamper(self):
        self.actions[0] = [0.9, .2, .0, 1.0]
        self._write_trace()
        self.receipt['trace_sha256'] = '0' * 64
        (self.episode / 'episode.json').write_text(json.dumps(self.receipt), encoding='utf-8')
        with self.assertRaisesRegex(EvidenceError, 'SHA256 mismatch'):
            audit_episode(self.episode / 'episode.json')

    def test_project_audit_and_output_refusal(self):
        pattern = 'extensions/manipulation_lab/runs/evaluation/*/episodes/*/episode.json'
        report = audit_project(self.root, pattern)
        self.assertEqual(report['episodes_verified'], 1)
        self.assertEqual(report['termination_counts']['policy_failure'], 1)
        self.assertEqual(report['raw_clip_step_timings_resolved'], 0)
        with self.assertRaisesRegex(EvidenceError, 'under project_root/reports'):
            _export(report, self.root, 'runs/destructive.json')
        _export(report, self.root, 'reports/diagnostics/cube.json')
        self.assertTrue((self.root / 'reports/diagnostics/cube.json').exists())
        with self.assertRaisesRegex(EvidenceError, 'overwrite'):
            _export(report, self.root, 'reports/diagnostics/cube.json')

    def test_missing_receipt_fails_closed(self):
        with self.assertRaisesRegex(EvidenceError, 'no matching'):
            audit_project(self.root, 'extensions/manipulation_lab/runs/evaluation/other/episodes/*/episode.json')


class CaptureTests(unittest.TestCase):
    def test_h6_lane_progression_is_reconciled(self):
        c = ChunkCapture(horizon=6, action_dim=2)
        a = np.asarray([[0.1 * i, -0.01 * i] for i in range(6)])
        b = np.asarray([[0.2 * i, 0.02 * i] for i in range(6)])
        c.on_replan({'step': 0, 'chunk': a})
        c.on_replan({'step': 6, 'chunk': b})
        applied = np.vstack((a, b[:2]))
        r = c.compare_to_executed(applied)
        self.assertTrue(r['matches'])
        self.assertEqual(r['lane_counts'], {'0': 2, '1': 2, '2': 1, '3': 1, '4': 1, '5': 1})
        self.assertTrue(compare_saved_arrays(**{**c.arrays(), 'action_xy': applied})['matches'])

    def test_h1_is_lane_zero_only_and_mismatch_is_visible(self):
        c = ChunkCapture()
        a = np.ones((6, 2), dtype=float) * .1
        b = np.ones((6, 2), dtype=float) * .2
        c.on_replan({'step': 0, 'chunk': a})
        c.on_replan({'step': 1, 'chunk': b})
        ok = c.compare_to_executed([[.1, .1], [.2, .2]])
        self.assertEqual(ok['lane_counts'], {'0': 2})
        self.assertTrue(ok['matches'])
        broken = c.compare_to_executed([[.1, .1], [.3, .3]])
        self.assertFalse(broken['matches'])
        self.assertGreater(broken['max_abs_error'], 0.099)

    def test_malformed_chunks_rejected(self):
        c = ChunkCapture()
        with self.assertRaises(ValueError):
            c.on_replan({'step': 0, 'chunk': np.zeros((5, 2))})
        with self.assertRaises(ValueError):
            c.on_replan({'step': 1, 'chunk': np.zeros((6, 2))})
        c.on_replan({'step': 0, 'chunk': np.zeros((6, 2))})
        with self.assertRaises(ValueError):
            c.on_replan({'step': 0, 'chunk': np.zeros((6, 2))})


class AttemptTests(unittest.TestCase):
    def test_preserve_raw_postclip_and_candidate(self):
        item = capture_attempt(step=72, raw_model_action=[1.5, 0, 0, .2],
                               post_clip_pre_feedback_action=[1, 0, 0, .2],
                               executed_candidate_action=[1, .5, 0, 1],
                               control_target_before=[.318, .0, .09],
                               max_delta=.008, accepted=False,
                               rejection_reason='Action leaves the development workspace')
        self.assertTrue(item['raw_action_clipped'])
        self.assertTrue(item['workspace_violation_predicted'])
        self.assertAlmostEqual(item['control_target_candidate_xyz_m'][0], .326)
        self.assertEqual(item['attempt_step_index'], 72)

    def test_missing_exception_and_invalid_bounds_fail(self):
        kwargs = dict(step=1, raw_model_action=[1, 0, 0, 1],
                      post_clip_pre_feedback_action=[1, 0, 0, 1],
                      executed_candidate_action=[1, 0, 0, 1],
                      control_target_before=[.2, 0, .09], max_delta=.008,
                      accepted=False)
        with self.assertRaisesRegex(ValueError, 'rejection_reason required'):
            capture_attempt(**kwargs)
        with self.assertRaises(ValueError):
            capture_attempt(**{**kwargs, 'rejection_reason': 'bad',
                               'executed_candidate_action': [1.1, 0, 0, 1]})


if __name__ == '__main__':
    unittest.main()
