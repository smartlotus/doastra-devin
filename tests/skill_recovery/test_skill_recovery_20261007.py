"""CPU tests for the 2026-10-07 teacher-anchored recovery cycle.

Covers the pure, GPU-free paths the new plan depends on: the schema-dispatched
bundle loader and the terminal-pseudo-label rule, the unified physical error
metrics, the image_mode routing fix, the replan-boundary windows, the BN mode
hook/snapshot isolation, the deterministic teacher-only split, the in-situ
relabel quotas and phase buckets, the generalized key-based dev pairing, and
the chain's stage plan and decision gates.

No GPU work, no simulator, no checkpoint of any real run is loaded.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from research.skill_recovery import common  # noqa: E402


class BundleSchemaDispatchTest(unittest.TestCase):
    """Plan §6.1: the loader dispatches per schema and validates fields."""

    @classmethod
    def setUpClass(cls):
        cls.g05 = common.load_bundle(common.BUNDLE_PATH)

    def test_frozen_g05_bundle_still_loads(self):
        self.assertEqual(self.g05['schema'], 'g05-data-bundle-v1')
        self.assertEqual(len(self.g05['train_ids']), 40)

    def _extended_bundle(self, with_action_frames=True, with_extension=True):
        entry = dict(self.g05['catalog'][self.g05['train_ids'][0]])
        doc = json.loads(json.dumps(self.g05))
        doc['schema'] = 'rbc-extended-data-bundle-v1'
        if not with_action_frames:
            entry.pop('action_frames', None)
        doc['catalog']['f' + '0' * 63] = dict(entry, id='f' + '0' * 63)
        if with_extension:
            doc['extension'] = {'base_bundle': 'x', 'added_episodes': 1}
        return doc

    def test_extended_bundle_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'EXTENDED_BUNDLE.json'
            path.write_text(json.dumps(self._extended_bundle()), encoding='utf-8')
            bundle = common.load_bundle(path)
            self.assertEqual(bundle['schema'], 'rbc-extended-data-bundle-v1')

    def test_extended_bundle_without_action_frames_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'EXTENDED_BUNDLE.json'
            path.write_text(json.dumps(self._extended_bundle(False)),
                            encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'action_frames'):
                common.load_bundle(path)

    def test_unknown_schema_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'b.json'
            path.write_text(json.dumps({'schema': 'something-else'}),
                            encoding='utf-8')
            with self.assertRaises(ValueError):
                common.load_bundle(path)

    def test_missing_catalog_field_rejected(self):
        doc = json.loads(json.dumps(self.g05))
        doc['catalog'][doc['train_ids'][0]].pop('cache_hash')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'b.json'
            path.write_text(json.dumps(doc), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'cache_hash'):
                common.load_bundle(path)


class ActionErrorMetricsTest(unittest.TestCase):
    """The plan's three aggregates are distinct quantities, all in mm."""

    def test_counterexample_from_the_plan(self):
        # per-lane coordinate errors [[1,3],[2,6]] mm
        prediction = np.zeros((1, 2, 2))
        expert = -np.asarray([[[1.0, 3.0], [2.0, 6.0]]]) / 1000.0
        metrics = common.action_error_metrics(prediction, expert)
        self.assertAlmostEqual(metrics['mae_coord_mm'], 3.0, places=6)
        self.assertAlmostEqual(metrics['l1_action_mm'], 6.0, places=6)
        self.assertAlmostEqual(metrics['l2_action_mm'],
                               round((np.sqrt(10.0) + np.sqrt(40.0)) / 2.0, 4),
                               places=6)

    def test_mask_excludes_lanes_and_counts_are_reported(self):
        prediction = np.zeros((2, 3, 2))
        expert = np.zeros((2, 3, 2))
        expert[0, 0] = [1.0, 1.0]          # mm: only this lane counts
        mask = np.zeros((2, 3))
        mask[0, 0] = 1.0
        metrics = common.action_error_metrics(prediction, expert / 1000.0, mask)
        self.assertEqual(metrics['masked_lanes'], 1.0)
        self.assertAlmostEqual(metrics['l1_action_mm'], 2.0, places=6)
        self.assertEqual(metrics['per_lane_count'][0], 1)
        self.assertEqual(metrics['per_lane_count'][1], 0)
        self.assertIsNone(metrics['per_lane_l1_mm'][1])

    def test_executed_slice_smaller_than_stored_lanes(self):
        prediction = np.zeros((1, 16, 2))
        expert = np.zeros((1, 16, 2))
        metrics = common.action_error_metrics(prediction, expert, executed=6)
        self.assertEqual(metrics['lanes'], 6)

    def test_shape_mismatch_refused(self):
        with self.assertRaises(ValueError):
            common.action_error_metrics(np.zeros((1, 6, 2)), np.zeros((1, 5, 2)))


class ReplanBoundaryTest(unittest.TestCase):
    """Plan §5.B: anchors 0,6,12,... with a full REAL six-step target."""

    def test_steps_13(self):
        self.assertEqual(common.replan_boundaries(13), [0, 6])

    def test_steps_6_single_window(self):
        self.assertEqual(common.replan_boundaries(6), [0])

    def test_steps_5_no_window(self):
        self.assertEqual(common.replan_boundaries(5), [])

    def test_steps_30(self):
        self.assertEqual(common.replan_boundaries(30), [0, 6, 12, 18, 24])

    def test_horizon_must_be_positive(self):
        with self.assertRaises(ValueError):
            common.replan_boundaries(30, horizon=0)


class ImageModeRoutingTest(unittest.TestCase):
    """Plan §6.4: image_mode must select the statistics the model consumes."""

    def _train_stats(self):
        return {
            'images': {'cam_top': {'mean': [0.1, 0.2, 0.3], 'std': [0.4, 0.5, 0.6]},
                       'cam_side': {'mean': [0.11, 0.21, 0.31], 'std': [0.41, 0.51, 0.61]}},
            'state': {'min': [0.0] * 5, 'max': [1.0] * 5},
            'action': {'min': [-0.1, -0.1], 'max': [0.1, 0.1]},
        }

    def test_imagenet_mode_stores_imagenet_constants(self):
        from research.skill_recovery.spatial_student import (IMAGENET_MEAN,
                                                            IMAGENET_STD,
                                                            StudentNormalization)
        document = StudentNormalization.from_train_statistics(
            self._train_stats(), image_mode='imagenet').to_dict()
        for camera in ('cam_top', 'cam_side'):
            self.assertEqual(document['stats']['images'][camera]['mean'],
                             list(IMAGENET_MEAN))
            self.assertEqual(document['stats']['images'][camera]['std'],
                             list(IMAGENET_STD))

    def test_train_mode_stores_train_estimates(self):
        from research.skill_recovery.spatial_student import StudentNormalization
        document = StudentNormalization.from_train_statistics(
            self._train_stats(), image_mode='train').to_dict()
        self.assertEqual(document['stats']['images']['cam_top']['mean'],
                         [0.1, 0.2, 0.3])

    def test_normalizer_consumes_stored_image_stats_verbatim(self):
        # old config documents carry their own stats; behavior must not change
        from research.skill_recovery.spatial_student import StudentNormalization
        document = {'schema': 'rbc-normalization-v1', 'image_mode': 'imagenet',
                    'eps': 1e-8, 'stats': self._train_stats()}
        import torch
        normalizer = StudentNormalization(document)
        x = torch.full((3, 1, 1), 0.5)
        expected = (x - torch.tensor([0.1, 0.2, 0.3]).view(3, 1, 1)) \
            / (torch.tensor([0.4, 0.5, 0.6]).view(3, 1, 1) + 1e-8)
        self.assertTrue(torch.allclose(
            normalizer.normalize_images('cam_top', x), expected))


class BNModeIsolationTest(unittest.TestCase):
    """F01 fix: hooks prove which statistic source every forward used, and a
    batch-statistic branch cannot poison the next branch's buffers."""

    def test_hooks_and_snapshot_isolation(self):
        import torch
        from research.skill_recovery.deployment_fit import BNModeHooks, _set_bn_only
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3),
                                    torch.nn.BatchNorm2d(2),
                                    torch.nn.Dropout(0.5))
        torch.manual_seed(0)
        x = torch.randn(4, 1, 8, 8)

        model.eval()
        hooks = BNModeHooks(model)
        with torch.inference_mode():
            eval_out = model(x).clone()
        eval_counts = hooks.take()

        _set_bn_only(model, True)   # dropout untouched, BN -> batch stats
        with torch.inference_mode():
            batch_out = model(x).clone()
        batch_counts = hooks.take()
        hooks.remove()

        self.assertEqual(eval_counts['bn_batch_observations'], 0)
        self.assertGreater(eval_counts['bn_eval_observations'], 0)
        self.assertEqual(batch_counts['bn_eval_observations'], 0)
        self.assertGreater(batch_counts['bn_batch_observations'], 0)
        self.assertFalse(torch.allclose(eval_out, batch_out),
                         'the two BN statistic sources produced identical '
                         'outputs - the comparison would be meaningless')

        # dropout stayed in eval through the batch branch (deterministic there)
        self.assertEqual(model[2].training, False)

    def test_snapshot_restore_returns_buffers(self):
        import torch
        from research.skill_recovery.deployment_fit import _set_bn_only
        model = torch.nn.Sequential(torch.nn.BatchNorm2d(2))
        model.eval()
        snapshot = {key: value.detach().clone()
                    for key, value in model.state_dict().items()}
        _set_bn_only(model, True)
        for _ in range(3):  # training-mode forwards mutate the running stats
            model(torch.randn(4, 2, 8, 8))
        drifted = model.state_dict()
        self.assertFalse(torch.allclose(drifted['0.running_mean'],
                                        snapshot['0.running_mean']))
        model.load_state_dict(snapshot)
        restored = model.state_dict()
        self.assertTrue(torch.allclose(restored['0.running_mean'],
                                       snapshot['0.running_mean']))
        self.assertTrue(torch.allclose(restored['0.running_var'],
                                       snapshot['0.running_var']))


class TerminalPseudoLabelTest(unittest.TestCase):
    """Plan §6.2: the bundle builder writes the TRUE executed count T."""

    @classmethod
    def setUpClass(cls):
        # the bundle builder writes ROOT-relative catalog paths by contract,
        # so the synthetic run must live under the repository root; .runtime
        # is the project's scratch area and is removed again below
        cls.tmp = ROOT / '.runtime' / 'tmp_pseudo_label_test'
        if cls.tmp.exists():
            shutil.rmtree(cls.tmp)
        cls.tmp.mkdir(parents=True)
        cls.teacher_run = cls.tmp / 'teacher_run'
        material = cls.teacher_run / 'material' / ('e' * 64)
        material.mkdir(parents=True)
        steps = 13
        observations = steps + 1                     # T + 1 frames
        action_rows = steps + 1                      # terminal duplicate row
        rng = np.random.default_rng(0)
        for name, array in (('cam_top', rng.integers(0, 255,
                              (observations, 8, 8, 3), dtype=np.uint8)),
                            ('cam_side', rng.integers(0, 255,
                              (observations, 8, 8, 3), dtype=np.uint8)),
                            ('joint_state', rng.random((observations, 5))
                             .astype(np.float32)),
                            ('action_xy', rng.random((action_rows, 2))
                             .astype(np.float32))):
            np.save(material / f'{name}.npy', array)
        np.savez_compressed(material / 'episode.npz',
                            action_xy=np.asarray(
                                np.load(material / 'action_xy.npy')))
        files = {f'{name}.npy': common.sha256_file(material / f'{name}.npy')
                 for name in ('cam_top', 'cam_side', 'joint_state', 'action_xy')}
        (material / 'cache.json').write_text(json.dumps(
            {'schema': 'student-cache-v1', 'source': 'x', 'files': files}),
            encoding='utf-8')
        (material / 'episode_meta.json').write_text(json.dumps(
            {'episode_id': 'e' * 64, 'cell': 'home', 'split': 'train',
             'seed': 1, 'frames': observations, 'action_frames': action_rows,
             'source': 'teacher_executed_trajectory', 'success': True}),
            encoding='utf-8')
        (cls.teacher_run / 'TEACHER_ROLLOUT_RECEIPT.json').write_text(json.dumps(
            {'schema': 'rbc-teacher-rollout-receipt-v1', 'qualified_rows': [
                {'episode_id': 'e' * 64, 'condition': 'home', 'reset_seed': 1,
                 'steps': steps, 'success': True, 'initial_success': False,
                 'valid': True}], 'qualified': 1}),
            encoding='utf-8')
        cls.base = cls.tmp / 'base_bundle.json'
        cls.base.write_text(json.dumps({
            'schema': 'g05-data-bundle-v1', 'catalog': {}, 'train_ids': [],
            'validation_ids': []}), encoding='utf-8')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_builder_records_true_action_count(self):
        from research.skill_recovery.teacher_rollouts import build_extended_bundle
        out = build_extended_bundle(self.teacher_run, base_bundle_path=self.base,
                                    out_path=self.tmp / 'EXTENDED_BUNDLE.json')
        bundle = common.load_bundle(out)
        entry = bundle['catalog']['e' * 64]
        self.assertEqual(entry['action_frames'], 13)   # true executed count
        self.assertEqual(entry['frames'], 14)          # T + 1 observations
        self.assertIn('terminal_action_handling', bundle['extension'])

    def test_window_pool_never_reaches_the_pseudo_label(self):
        from research.skill_recovery.teacher_rollouts import build_extended_bundle
        out = build_extended_bundle(self.teacher_run, base_bundle_path=self.base,
                                    out_path=self.tmp / 'EXTENDED_BUNDLE.json')
        bundle = common.load_bundle(out)
        pool = common.window_pool(bundle, ['e' * 64],
                                  include_first_frame_repeat=True)
        anchors = [anchor for _episode, anchor in pool]
        # window at anchor 11 needs real actions 11..12 (the last REAL lane);
        # anchor 12 would need action row 17 = beyond the true count
        self.assertEqual(max(anchors), 11)
        self.assertNotIn(12, anchors)


class TeacherOnlySplitTest(unittest.TestCase):
    """Plan §5.B: deterministic ~24/4 episode split of the real receipt."""

    @classmethod
    def setUpClass(cls):
        from research.skill_recovery.teacher_feature_bridge import DEFAULT_RECEIPT
        cls.receipt = json.loads(
            Path(DEFAULT_RECEIPT).read_text(encoding='utf-8-sig'))

    def test_deterministic_24_4_split(self):
        from research.skill_recovery.teacher_feature_bridge import teacher_only_split
        first = teacher_only_split(self.receipt, validation_count=4)
        again = teacher_only_split(self.receipt, validation_count=4)
        self.assertEqual(first, again)
        self.assertEqual(len(first['train']), 24)
        self.assertEqual(len(first['validation']), 4)
        ids = {row['episode_id'] for row in first['train']} | \
            {row['episode_id'] for row in first['validation']}
        self.assertEqual(len(ids), 28)

    def test_validation_conditions_are_covered(self):
        from research.skill_recovery.teacher_feature_bridge import teacher_only_split
        split = teacher_only_split(self.receipt, validation_count=4)
        conditions = {row['condition'] for row in split['validation']}
        self.assertGreaterEqual(len(conditions), 2)

    def test_split_steps_come_from_the_receipt(self):
        from research.skill_recovery.teacher_feature_bridge import teacher_only_split
        split = teacher_only_split(self.receipt, validation_count=4)
        for row in split['train'] + split['validation']:
            self.assertIsInstance(row['steps'], int)
            self.assertGreater(row['steps'], 0)


class ReplanWindowMaterialTest(unittest.TestCase):
    """The material view slices REAL executed actions only."""

    def test_window_observation_pads_anchor_zero(self):
        from research.skill_recovery.teacher_feature_bridge import window_observation
        arrays = {'cam_top': np.zeros((5, 4, 4, 3), dtype=np.uint8),
                  'cam_side': np.zeros((5, 4, 4, 3), dtype=np.uint8),
                  'joint_state': np.arange(25, dtype=np.float32).reshape(5, 5),
                  'action_xy': np.zeros((5, 2), dtype=np.float32)}
        frames = window_observation(arrays, 0)
        self.assertEqual(len(frames), 2)
        # anchor 0: the previous frame is the first-frame repeat
        self.assertTrue(np.array_equal(frames[0]['cam_top'], frames[1]['cam_top']))
        self.assertEqual(frames[1]['Rotation'], 0.0)  # both frames are frame 0

    def test_load_episode_arrays_refuses_inconsistent_material(self):
        import tempfile
        from research.skill_recovery.teacher_feature_bridge import \
            load_episode_arrays
        with tempfile.TemporaryDirectory() as tmp:
            # the loader derives the material folder from the receipt path
            receipt = Path(tmp) / 'TEACHER_ROLLOUT_RECEIPT.json'
            receipt.write_text('{}', encoding='utf-8')
            entry = {'episode_id': 'abc', 'steps': 6}
            # no material folder -> the mmap load itself fails loudly
            with self.assertRaises(OSError):
                load_episode_arrays(receipt, entry)


class FTEHeadTest(unittest.TestCase):
    def test_head_forward_shape_and_count(self):
        import torch
        from research.skill_recovery.teacher_feature_bridge import (
            build_head, HORIZON)
        config = {'head': {'hidden': 256}}
        head = build_head(971, config)
        out = head(torch.randn(3, 971))
        self.assertEqual(tuple(out.shape), (3, HORIZON, 2))
        self.assertGreater(head.parameter_count(), 0)
        self.assertLess(head.parameter_count(), 1_000_000,
                        'the bridge head stopped being small')

    def test_action_stats_roundtrip(self):
        from research.skill_recovery.teacher_feature_bridge import ActionStats
        stats = ActionStats({'action': {'min': [-0.2, -0.1],
                                        'max': [0.2, 0.1]}})
        actions = np.asarray([[0.1, -0.05], [-0.2, 0.1]], dtype=np.float32)
        restored = stats.unnormalize(stats.normalize(actions))
        self.assertTrue(np.allclose(restored, actions, atol=1e-6))

    def test_constant_baseline_metrics(self):
        from research.skill_recovery.teacher_feature_bridge import constant_baseline
        labels = np.asarray([[[0.001, 0.0], [0.002, 0.004]]], dtype=np.float64)
        metrics = constant_baseline(labels, labels)
        # the per-coordinate mean predictor leaves the spread as error
        self.assertGreater(metrics['mae_coord_mm'], 0.0)


class RelabelQuotaTest(unittest.TestCase):
    """F12/F13: quotas at collection time; label_valid is not recovery."""

    def test_quota_enforces_all_caps(self):
        from research.skill_recovery.relabel import QueryQuota
        quota = QueryQuota(per_episode=2, total=5, phase_per_episode=1,
                           phase_total=3)
        self.assertTrue(quota.admit('pre_contact'))
        quota.record('pre_contact')
        self.assertFalse(quota.admit('pre_contact'))   # phase-per-episode cap
        self.assertTrue(quota.admit('first_contact'))
        quota.record('first_contact')
        self.assertFalse(quota.admit('first_contact'))
        self.assertFalse(quota.admit('lost_contact'))  # per-episode cap (2)
        quota.reset_episode()
        self.assertTrue(quota.admit('pre_contact'))
        quota.record('pre_contact')
        quota.record('first_contact')
        quota.record('lost_contact')
        self.assertTrue(quota.total_count == 5)
        self.assertFalse(quota.admit('pre_contact'))   # total cap

    def test_phase_classification(self):
        from research.skill_recovery.relabel import classify_query_phase
        self.assertEqual(classify_query_phase(dxy_m=0.005, yaw_error_deg=20.0,
                                              contact_now=True,
                                              had_contact=True),
                         'near_target_angle_hold')
        self.assertEqual(classify_query_phase(dxy_m=0.05, yaw_error_deg=20.0,
                                              contact_now=True,
                                              had_contact=False),
                         'first_contact')
        self.assertEqual(classify_query_phase(dxy_m=0.05, yaw_error_deg=20.0,
                                              contact_now=True,
                                              had_contact=True),
                         'contact_maintained')
        self.assertEqual(classify_query_phase(dxy_m=0.05, yaw_error_deg=20.0,
                                              contact_now=False,
                                              had_contact=True),
                         'lost_contact')
        self.assertEqual(classify_query_phase(dxy_m=0.05, yaw_error_deg=20.0,
                                              contact_now=False,
                                              had_contact=False),
                         'pre_contact')

    def test_plan_ceilings_are_registered(self):
        from research.skill_recovery.relabel import PLAN_CEILINGS
        self.assertEqual(PLAN_CEILINGS['episodes'], 12)
        self.assertEqual(PLAN_CEILINGS['queries_per_episode'], 8)
        self.assertEqual(PLAN_CEILINGS['queries_total'], 96)


class PairedSummaryTest(unittest.TestCase):
    """F16: pairing by (condition, reset_seed), any model set, any order."""

    def _row(self, seed, success, condition='home'):
        return {'condition': condition, 'reset_seed': seed, 'valid': True,
                'success': success, 'stage': 'complete' if success else 'approach',
                'final_dxy': 0.004 if success else 0.08,
                'final_yaw_error_deg': 2.0 if success else 30.0}

    def test_pairs_match_by_key_not_position(self):
        from research.skill_recovery.rollout import summarize_paired
        rows = {'old_bc': [self._row(1, True), self._row(2, False)],
                'fte6': [self._row(2, True), self._row(1, False)]}
        summary = summarize_paired(rows)
        paired = summary['paired']['fte6']
        self.assertEqual(paired['n'], 2)
        self.assertEqual(paired['fte6_wins'], 1)
        self.assertEqual(paired['old_bc_wins'], 1)

    def test_early_break_does_not_shift_pairs(self):
        from research.skill_recovery.rollout import summarize_paired
        rows = {'old_bc': [self._row(1, True), self._row(2, False),
                           self._row(3, False)],
                'fte6': [self._row(1, False), self._row(2, False)]}
        paired = summarize_paired(rows)['paired']['fte6']
        self.assertEqual(paired['n'], 2)

    def test_invalid_rows_are_excluded(self):
        from research.skill_recovery.rollout import summarize_paired
        first = self._row(1, True)
        first['valid'] = False
        rows = {'old_bc': [first, self._row(2, False)],
                'fte6': [self._row(1, True), self._row(2, True)]}
        paired = summarize_paired(rows)['paired']['fte6']
        self.assertEqual(paired['n'], 1)


class ChainPlanTest(unittest.TestCase):
    """The chain's stage order and the plan's decision gates."""

    def _chain(self, tmp):
        from research.skill_recovery.fte_chain import Chain
        return Chain(Path(tmp) / 'chain', user_note='tests',
                     bridge_run=str(Path(tmp) / 'bridge'),
                     fit_run=str(Path(tmp) / 'fit'))

    def test_stage_order_and_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            chain = self._chain(tmp)
            names = [stage['name'] for stage in chain._plan()]
            self.assertEqual(names, ['deployment_fit', 'fte_split',
                                     'cache_features', 'train_pilot',
                                     'train_full', 'replay',
                                     'closed_loop_train', 'dev_eval'])
            gates = {stage['name']: bool(stage.get('gate'))
                     for stage in chain._plan()}
            self.assertEqual([name for name, gated in gates.items() if gated],
                             ['deployment_fit', 'train_pilot', 'replay', 'closed_loop_train'])

    def test_pilot_gate_reads_the_fit_screen(self):
        from research.skill_recovery import fte_chain
        with tempfile.TemporaryDirectory() as tmp:
            chain = self._chain(tmp)
            bridge = Path(tmp) / 'bridge'
            bridge.mkdir(parents=True)
            result = {'status': 'COMPLETE', 'fit_screen': {
                'coord_mae_mm': {'below': True, 'value': 1.5},
                'lane_l2_p95_mm': {'below': True, 'value': 4.0}}}
            (bridge / 'RESULT_FTE_PILOT.json').write_text(
                json.dumps(result), encoding='utf-8')
            verdict, _reason = fte_chain.gate_pilot_fit(chain)
            self.assertEqual(verdict, 'PASS')
            result['fit_screen']['coord_mae_mm']['below'] = False
            (bridge / 'RESULT_FTE_PILOT.json').write_text(
                json.dumps(result), encoding='utf-8')
            verdict, reason = fte_chain.gate_pilot_fit(chain)
            self.assertEqual(verdict, 'FAIL')
            self.assertEqual(reason, 'STOPPED_E1_UNDERFIT')

    def test_replay_gate_distinguishes_material_from_student(self):
        from research.skill_recovery import fte_chain
        with tempfile.TemporaryDirectory() as tmp:
            chain = self._chain(tmp)
            bridge = Path(tmp) / 'bridge'
            bridge.mkdir(parents=True)
            payload = {'replay_successes': 0, 'episodes': [{'a': 1}] * 4}
            (bridge / 'REPLAY_TRAIN_INITIAL_STATES.json').write_text(
                json.dumps(payload), encoding='utf-8')
            verdict, reason = fte_chain.gate_replay(chain)
            self.assertEqual((verdict, reason),
                             ('FAIL', 'STOPPED_MATERIAL_EXECUTABILITY'))
            payload['replay_successes'] = 2
            (bridge / 'REPLAY_TRAIN_INITIAL_STATES.json').write_text(
                json.dumps(payload), encoding='utf-8')
            verdict, _reason = fte_chain.gate_replay(chain)
            self.assertEqual(verdict, 'PASS')

    def test_stage_caps_come_from_the_plan_table(self):
        from research.skill_recovery.fte_chain import DEFAULT_STAGE_CAPS
        self.assertEqual(DEFAULT_STAGE_CAPS['deployment_fit'], 1.0)
        self.assertEqual(sum(DEFAULT_STAGE_CAPS.values()), 6.0)


class DeploymentFitWindowsTest(unittest.TestCase):
    """The fixed window sets are deterministic and stratified, not a prefix."""

    @classmethod
    def setUpClass(cls):
        cls.bundle = common.load_bundle(common.BUNDLE_PATH)

    def test_selection_is_deterministic_and_covering(self):
        from research.skill_recovery.deployment_fit import fixed_diagnosis_windows
        first = fixed_diagnosis_windows(self.bundle, train_limit=256,
                                        validation_limit=64)
        again = fixed_diagnosis_windows(self.bundle, train_limit=256,
                                        validation_limit=64)
        self.assertEqual(first['train'], again['train'])
        self.assertEqual(first['validation'], again['validation'])
        self.assertEqual(len(first['train']), 256)
        self.assertLessEqual(len(first['validation']), 64)
        episodes = {episode for episode, _anchor in first['train']}
        self.assertGreater(len(episodes), 10,
                           'coverage collapsed to a few episodes')
        # not the file-order prefix: a stratified selection differs from it
        pool = common.window_pool(self.bundle, self.bundle['train_ids'],
                                  include_first_frame_repeat=True)
        self.assertNotEqual(first['train'], list(pool)[:256])

    def test_validation_windows_use_validation_episodes_only(self):
        from research.skill_recovery.deployment_fit import fixed_diagnosis_windows
        selection = fixed_diagnosis_windows(self.bundle, train_limit=32,
                                            validation_limit=32)
        for episode, _anchor in selection['validation']:
            self.assertIn(episode, self.bundle['validation_ids'])


if __name__ == '__main__':
    unittest.main()
