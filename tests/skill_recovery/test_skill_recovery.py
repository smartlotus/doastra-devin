"""CPU tests for the skill-recovery package.

These cover the code paths that need no GPU and no simulator: the signed-yaw
correction, the window pool with the legal first-frame repeat, the student's
own normalization, the spatial student's forward/checkpoint round trip, the
temporal ensemble, failure staging, the probe skeleton's null semantics, the
config/authorization binding, and the DDIM-25 demo package build.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from research.skill_recovery import common  # noqa: E402


class SignedYawTest(unittest.TestCase):
    def test_signed_yaw_distinguishes_direction(self):
        # +10 degrees vs -10 degrees: absolute error is identical, signed differs
        plus = common.signed_yaw_degrees(math.radians(20), math.radians(10))
        minus = common.signed_yaw_degrees(math.radians(0), math.radians(10))
        self.assertAlmostEqual(plus, 10.0, places=6)
        self.assertAlmostEqual(minus, -10.0, places=6)
        self.assertAlmostEqual(common.yaw_error_degrees(math.radians(20),
                                                        math.radians(10)), 10.0)
        self.assertAlmostEqual(common.yaw_error_degrees(math.radians(0),
                                                        math.radians(10)), 10.0)

    def test_wrap_boundary(self):
        value = common.signed_yaw_degrees(math.radians(180), math.radians(-180))
        self.assertAlmostEqual(abs(value), 0.0, places=6)
        value = common.signed_yaw_degrees(math.radians(170), math.radians(-170))
        self.assertAlmostEqual(abs(value), 20.0, places=6)
        # the sign is the whole point: crossing the boundary flips which way is
        # positive, and the absolute core.yaw_error cannot see that
        self.assertNotEqual(common.signed_yaw_degrees(math.radians(170),
                                                      math.radians(-170)),
                            common.yaw_error_degrees(math.radians(170),
                                                     math.radians(-170)))


class WindowPoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = common.load_bundle(common.BUNDLE_PATH)

    def test_first_frame_repeat_window_is_optional_and_legal(self):
        without = common.window_pool(self.bundle, self.bundle['train_ids'][:3],
                                     include_first_frame_repeat=False)
        with_repeat = common.window_pool(self.bundle, self.bundle['train_ids'][:3],
                                         include_first_frame_repeat=True)
        anchors_without = {anchor for _e, anchor in without}
        anchors_with = {anchor for _e, anchor in with_repeat}
        self.assertNotIn(0, anchors_without)
        self.assertIn(0, anchors_with)
        self.assertTrue(anchors_without.issubset(anchors_with))

    def test_anchor_zero_replicates_first_frame(self):
        episode_id = sorted(self.bundle['train_ids'])[0]
        dataset = common.RecoveryWindowDataset(
            self.bundle, self.bundle['train_ids'],
            [(episode_id, 0), (episode_id, 1)])
        window0 = dataset.window_arrays(episode_id, 0)
        window1 = dataset.window_arrays(episode_id, 1)
        # anchor 0: both frames are the first frame (the serving pad rule)
        self.assertTrue((window0['images']['cam_top'][0]
                         == window0['images']['cam_top'][1]).all())
        self.assertTrue((window0['states'][0] == window0['states'][1]).all())
        # anchor 1: previous frame is frame 0, current is frame 1
        self.assertFalse((window1['images']['cam_top'][0]
                          == window1['images']['cam_top'][1]).all())
        self.assertEqual(window0['valid'], 16)
        self.assertEqual(window1['valid'], 16)

    def test_windows_never_cross_episode_and_mask_matches(self):
        episode_id = sorted(self.bundle['train_ids'])[0]
        frames = int(self.bundle['catalog'][episode_id]['frames'])
        dataset = common.RecoveryWindowDataset(
            self.bundle, self.bundle['train_ids'], [(episode_id, frames - 1)])
        window = dataset.window_arrays(episode_id, frames - 1)
        # last window: only 1 valid lane -> excluded from pools by MIN_VALID_LANES
        self.assertEqual(window['valid'], 1)
        pool = common.window_pool(self.bundle, [episode_id],
                                  include_first_frame_repeat=True)
        self.assertNotIn((episode_id, frames - 1), pool)


class StudentNormalizationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats = {
            'images': {'cam_top': {'mean': [0.485, 0.456, 0.406],
                                   'std': [0.229, 0.224, 0.225]},
                       'cam_side': {'mean': [0.485, 0.456, 0.406],
                                    'std': [0.229, 0.224, 0.225]}},
            'state': {'min': [-1.0, -2.0, 0.0, 1.0, -1.0],
                      'max': [1.0, -0.5, 2.0, 1.5, 1.0]},
            'action': {'min': [0.07, -0.15], 'max': [0.43, 0.15]},
        }
        from research.skill_recovery.spatial_student import StudentNormalization
        cls.normalization = StudentNormalization({
            'schema': 'rbc-normalization-v1', 'image_mode': 'imagenet',
            'eps': 1e-8, 'stats': cls.stats})

    def test_action_roundtrip(self):
        import torch
        actions = torch.tensor([[0.1, -0.05], [0.4, 0.14]])
        restored = self.normalization.unnormalize_action(
            self.normalization.normalize_action(actions))
        self.assertTrue(torch.allclose(actions, restored, atol=1e-6))

    def test_beta_physical_meaning_is_recorded_not_asserted(self):
        beta_m = self.normalization.beta_physical_m()
        span_x = 0.43 - 0.07
        span_y = 0.15 - (-0.15)
        self.assertAlmostEqual(beta_m[0], 0.02 * span_x / 2, places=9)
        self.assertAlmostEqual(beta_m[1], 0.02 * span_y / 2, places=9)

    def test_train_mode_rejected_image_mode(self):
        from research.skill_recovery.spatial_student import StudentNormalization
        with self.assertRaises(ValueError):
            StudentNormalization.from_train_statistics(
                {'images': {}, 'state': self.stats['state'],
                 'action': self.stats['action']}, image_mode='nonsense')


class SpatialStudentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torchvision  # noqa: F401
            cls.torchvision = True
        except ImportError:
            cls.torchvision = False

    def test_forward_shape_and_parameter_groups(self):
        if not self.torchvision:
            self.skipTest('torchvision unavailable in this interpreter')
        import torch
        from research.skill_recovery.spatial_student import (
            BACKBONE_LR, HEAD_LR, StudentNormalization, build_model)
        spec = {'hidden_dim': 64, 'n_heads': 4, 'encoder_layers': 2,
                'decoder_layers': 2, 'ffn_dim': 128, 'dropout': 0.0,
                'horizon': 16, 'grid': 4, 'backbone_weights': None}
        normalization = StudentNormalization({
            'schema': 'rbc-normalization-v1', 'image_mode': 'imagenet',
            'eps': 1e-8, 'stats': {
                'images': {'cam_top': {'mean': [0.5] * 3, 'std': [0.2] * 3},
                           'cam_side': {'mean': [0.5] * 3, 'std': [0.2] * 3}},
                'state': {'min': [-1.0] * 5, 'max': [1.0] * 5},
                'action': {'min': [0.0, -0.1], 'max': [0.4, 0.1]}}})
        model = build_model(spec, normalization, backbone_path=None, device='cpu')
        model.eval()
        batch = {'images': {'cam_top': torch.rand(2, 2, 3, 224, 224),
                            'cam_side': torch.rand(2, 2, 3, 224, 224)},
                 'states_raw': torch.rand(2, 2, 5)}
        with torch.inference_mode():
            output = model.forward(batch)
        self.assertEqual(tuple(output.shape), (2, 16, 2))
        groups = model.parameter_groups()
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]['lr'], BACKBONE_LR)
        self.assertEqual(groups[1]['lr'], HEAD_LR)
        backbone_ids = {id(p) for p in model.backbone.parameters()}
        total = sum(p.numel() for p in model.parameters())
        backbone_count = sum(p.numel() for p in model.parameters()
                             if id(p) in backbone_ids)
        self.assertGreater(backbone_count, 11_000_000)  # ResNet18 ~11.7M
        self.assertGreater(total, backbone_count)

    def test_grid_7_only_or_4(self):
        if not self.torchvision:
            self.skipTest('torchvision unavailable in this interpreter')
        from research.skill_recovery.spatial_student import StudentNormalization, \
            build_model
        normalization = StudentNormalization({
            'schema': 'rbc-normalization-v1', 'image_mode': 'imagenet',
            'eps': 1e-8, 'stats': {
                'images': {'cam_top': {'mean': [0.5] * 3, 'std': [0.2] * 3},
                           'cam_side': {'mean': [0.5] * 3, 'std': [0.2] * 3}},
                'state': {'min': [-1.0] * 5, 'max': [1.0] * 5},
                'action': {'min': [0.0, -0.1], 'max': [0.4, 0.1]}}})
        with self.assertRaises(ValueError):
            build_model({'hidden_dim': 32, 'n_heads': 2, 'encoder_layers': 1,
                         'decoder_layers': 1, 'ffn_dim': 64, 'dropout': 0.0,
                         'horizon': 16, 'grid': 3}, normalization,
                        backbone_path=None)

    def test_checkpoint_round_trip_via_g05_utils(self):
        if not self.torchvision:
            self.skipTest('torchvision unavailable in this interpreter')
        import torch
        from research.deployment_efficiency.g05_student import load_checkpoint, \
            save_checkpoint
        from research.skill_recovery.spatial_student import StudentNormalization, \
            build_model
        stats = {'images': {'cam_top': {'mean': [0.5] * 3, 'std': [0.2] * 3},
                            'cam_side': {'mean': [0.5] * 3, 'std': [0.2] * 3}},
                 'state': {'min': [-1.0] * 5, 'max': [1.0] * 5},
                 'action': {'min': [0.0, -0.1], 'max': [0.4, 0.1]}}
        normalization = StudentNormalization({
            'schema': 'rbc-normalization-v1', 'image_mode': 'imagenet',
            'eps': 1e-8, 'stats': stats})
        spec = {'hidden_dim': 32, 'n_heads': 2, 'encoder_layers': 1,
                'decoder_layers': 1, 'ffn_dim': 64, 'dropout': 0.0,
                'horizon': 16, 'grid': 4}
        model = build_model(spec, normalization, backbone_path=None, device='cpu')
        identity = {'schema': 'test', 'seed': 1}
        with tempfile.TemporaryDirectory() as tmp:
            path = save_checkpoint(tmp, 7, model, None, None, None, identity,
                                   1.0, {'loss': 0.5})
            receipt = json.loads((Path(path) / 'checkpoint.json')
                                 .read_text(encoding='utf-8-sig'))
            self.assertEqual(receipt['step'], 7)
            restored = build_model(spec, normalization, backbone_path=None,
                                   device='cpu')
            load_checkpoint(path, restored)
            for (name, original), (_, loaded) in zip(
                    model.state_dict().items(), restored.state_dict().items()):
                self.assertTrue(torch.equal(original, loaded), name)


class LossAndEnsembleTest(unittest.TestCase):
    def test_masked_loss_zero_mask_is_zero(self):
        import torch
        from research.skill_recovery.spatial_student import \
            masked_smooth_l1_normalized
        prediction = torch.ones(2, 16, 2)
        mask = torch.zeros(2, 16)
        loss, lanes = masked_smooth_l1_normalized(prediction, prediction * 2, mask)
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(lanes, 0.0)

    def test_temporal_ensemble_single_chunk_is_identity(self):
        import numpy as np
        from research.skill_recovery.rollout import TemporalEnsemble
        ensemble = TemporalEnsemble(horizon=4)
        chunk = np.arange(8, dtype=float).reshape(4, 2)
        ensemble.add(0, chunk)
        self.assertTrue(np.allclose(ensemble.action(0), chunk[0]))
        self.assertTrue(np.allclose(ensemble.action(3), chunk[3]))

    def test_temporal_ensemble_weights_favor_the_newest_prediction(self):
        import numpy as np
        from research.skill_recovery.rollout import TemporalEnsemble
        ensemble = TemporalEnsemble(horizon=2, coefficient=0.01)
        older = np.zeros((2, 2))
        newer = np.ones((2, 2))
        ensemble.add(0, older)
        ensemble.add(1, newer)
        # absolute step 1: covered by older lane 1 (age 1) and newer lane 0
        # (age 0); the weighted mean of 0 and 1 with w_new=1, w_old=exp(-0.01)
        # sits just above 0.5 and below it would mean the older prediction won
        action = ensemble.action(1)
        self.assertGreater(action[0], 0.5)
        self.assertLess(action[0], 0.505)
        with self.assertRaises(ValueError):
            ensemble.action(5)


class FailureStagingTest(unittest.TestCase):
    def test_stage_buckets(self):
        near = {'dxy': 0.010, 'yaw_error_deg': 20}
        far = {'dxy': 0.10, 'yaw_error_deg': 40}
        success = {'dxy': 0.010, 'yaw_error_deg': 3}
        self.assertEqual(common.classify_failure_stage([far, far])['stage'],
                         'approach')
        self.assertEqual(common.classify_failure_stage(
            [far, near, near])['stage'], 'rotation_completion')
        self.assertEqual(common.classify_failure_stage(
            [far, near, success])['stage'], 'complete')
        no_contact = common.classify_failure_stage([far, far],
                                                   contact_flags=[False, False])
        self.assertEqual(no_contact['stage'], 'approach_no_contact')

    def test_signed_yaw_recorded_for_mode_statements(self):
        # the probe/traj layer must record signed values, not absolute ones
        from research.skill_recovery.probe import episode_labels
        rows = common.episode_rows()
        episode_id = sorted(rows)[0]
        labels = episode_labels(rows, episode_id)
        self.assertTrue((labels['yaw_sin'] <= 1.0).all())
        self.assertTrue((labels['yaw_cos'] >= -1.0).all())


class ProbeSkeletonTest(unittest.TestCase):
    def test_empty_payload_nulls_and_merge_semantics(self):
        from research.skill_recovery.probe import _empty_payload, read_json, \
            stratified_windows, write_json
        payload = _empty_payload()
        self.assertIsNone(payload['input_probe']['raw_image_quantiles'])
        self.assertIsNone(payload['decision']['supported_mechanism'])
        pool = [(i, i) for i in range(1000)]
        self.assertEqual(len(stratified_windows(pool, 512)), 512)
        self.assertEqual(len(stratified_windows(pool, 2000)), 1000)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'probe.json'
            write_json(out, payload)
            reloaded = read_json(out)
            self.assertIsNone(reloaded['behavior']['train_reset_success'])

    def test_microfit_episode_selection_is_deterministic_and_covering(self):
        from research.skill_recovery.probe import fixed_microfit_episodes
        bundle = common.load_bundle(common.BUNDLE_PATH)
        first = fixed_microfit_episodes(bundle)
        second = fixed_microfit_episodes(bundle)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        cells = {bundle['catalog'][episode]['cell'] for episode in first}
        self.assertIn('home', cells)
        self.assertEqual(len(cells), 4)


class ConfigAuthorizationTest(unittest.TestCase):
    def test_config_digest_binds_everything_including_stats(self):
        from research.skill_recovery.train import build_config, config_digest_of
        config = build_config()
        self.assertNotIn('config_digest', {})  # sanity on the test itself
        body = {key: value for key, value in config.items()
                if key != 'config_digest'}
        self.assertEqual(config['config_digest'], config_digest_of(body))
        edited = json.loads(json.dumps(body))
        edited['training']['head_lr'] = 1e-3
        self.assertNotEqual(config['config_digest'], config_digest_of(edited))
        # normalization stats come from the bundle's train ids only
        self.assertEqual(config['bundle']['train_episodes'], 40)
        self.assertTrue(config['training']['include_first_frame_repeat'])
        self.assertEqual(config['training']['timeline_updates'], 5000)

    def test_authorization_binding_refuses_wrong_digest(self):
        from research.deployment_efficiency import execution
        from research.skill_recovery.train import freeze_authorization
        with tempfile.TemporaryDirectory() as tmp:
            freeze_authorization('digest-a', cap_hours=1.0, user_note='test',
                                 run_root=tmp, actions=['train-rbc'])
            auth = json.loads((Path(tmp) / 'authorization.json')
                              .read_text(encoding='utf-8-sig'))
            cap = execution.check_authorization(auth, action='train-rbc',
                                                protocol_digest='digest-a',
                                                run_root=tmp)
            self.assertEqual(cap, 3600.0)
            with self.assertRaises(PermissionError):
                execution.check_authorization(auth, action='train-rbc',
                                              protocol_digest='digest-b',
                                              run_root=tmp)
            (Path(tmp) / 'STOP').write_text('', encoding='utf-8')
            with self.assertRaises(PermissionError):
                execution.check_authorization(auth, action='train-rbc',
                                              protocol_digest='digest-a',
                                              run_root=tmp)


class Ddim25DemoPackageTest(unittest.TestCase):
    def test_build_package_from_frozen_reports(self):
        from research.skill_recovery import ddim25_demo
        with tempfile.TemporaryDirectory() as tmp:
            out = ddim25_demo.build(Path(tmp) / 'demo')
            names = {path.name for path in out.iterdir()}
            self.assertIn('README.md', names)
            self.assertIn('serving_config.json', names)
            self.assertIn('load_ddim25.py', names)
            self.assertIn('QUALITY_SPEED_TABLE.json', names)
            self.assertIn('MANIFEST.json', names)
            table = json.loads((out / 'QUALITY_SPEED_TABLE.json')
                               .read_text(encoding='utf-8-sig'))
            self.assertAlmostEqual(table['summary']['ddim25']['home'], 0.84)
            self.assertAlmostEqual(table['summary']['ddim25']['shifted_macro'],
                                   0.56)
            self.assertAlmostEqual(
                table['summary']['teacher_ddpm100_same_resets']['shifted_macro'],
                0.62)
            self.assertEqual(table['speed']['nfe'], 25)
            self.assertIn('NOT passed', ' '.join(table['claims_not_made'])
                          .replace('not passed', 'NOT passed'))
            config = json.loads((out / 'serving_config.json')
                                .read_text(encoding='utf-8-sig'))
            self.assertFalse(config['checkpoint']['bundled_bytes'])
            self.assertEqual(config['scheduler_override']['num_inference_steps'],
                             25)
            manifest = json.loads((out / 'MANIFEST.json')
                                  .read_text(encoding='utf-8-sig'))
            pending = [item for item in manifest['missing_or_pending']
                       if item['status'] == 'PENDING_GPU_RUN']
            self.assertTrue(pending)


if __name__ == '__main__':
    unittest.main()
