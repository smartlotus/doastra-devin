"""CPU tests for the G05R aligned distillation path.

Two things are pinned here:

* the aligned mixture loss, including the shape guard that makes the pre-repair
  lane-for-lane comparison impossible to express;
* the served-target cache derivation, including the refusals (tampered file,
  wrong slice, wrong row count) that keep a historical raw cache from being read
  as if it were already aligned.

No GPU, no teacher weights, no MuJoCo.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import g05_protocol as protocol_mod  # noqa: E402
from research.deployment_efficiency import g05_student as student_mod  # noqa: E402
from research.deployment_efficiency import g05_teacher_cache as cache_mod  # noqa: E402
from research.deployment_efficiency.g05_train import _served_teacher_targets  # noqa: E402

HORIZON = 16
EXECUTED = 6


def protocol_document():
    return {
        'protocol_id': 'test-double',
        'information_contract': {'n_obs_steps': 2, 'n_cameras': 2, 'state_dim': 5,
                                 'horizon': HORIZON, 'executed_chunk_length': EXECUTED},
    }


def batch_of(batch=3, seed=0, lane_offset=0.0, mask_lanes=HORIZON):
    generator = torch.Generator().manual_seed(seed)
    expert = torch.rand((batch, HORIZON, 2), generator=generator) + lane_offset
    mask = torch.zeros((batch, HORIZON))
    mask[:, :mask_lanes] = 1.0
    return expert, mask


class AlignedLossTests(unittest.TestCase):
    def setUp(self):
        self.expert, self.mask = batch_of()
        self.served = self.expert[:, :EXECUTED].clone()

    def test_perfect_prediction_gives_zero_total(self):
        total, parts = student_mod.distillation_loss_v2(
            self.expert, self.expert, self.served, self.mask,
            lambda_kd=1.0, executed_chunk_length=EXECUTED)
        self.assertAlmostEqual(float(total), 0.0, places=6)
        self.assertAlmostEqual(parts['loss_bc_full_horizon'], 0.0, places=6)
        self.assertAlmostEqual(parts['loss_kd_executed_lanes'], 0.0, places=6)
        self.assertEqual(parts['kd_lane_range'], [0, EXECUTED])

    def test_bc_covers_the_whole_horizon_and_kd_only_the_executed_lanes(self):
        prediction = self.expert.clone()
        prediction[:, EXECUTED:, :] += 5.0
        _total, parts = student_mod.distillation_loss_v2(
            prediction, self.expert, self.served, self.mask,
            lambda_kd=1.0, executed_chunk_length=EXECUTED)
        self.assertGreater(parts['loss_bc_full_horizon'], 0.0)
        self.assertAlmostEqual(parts['loss_kd_executed_lanes'], 0.0, places=6)

    def test_kd_does_not_see_lanes_beyond_the_executed_block(self):
        prediction = self.expert.clone()
        _t0, parts0 = student_mod.distillation_loss_v2(
            prediction, self.expert, self.served, self.mask,
            lambda_kd=1.0, executed_chunk_length=EXECUTED)
        prediction[:, EXECUTED:, :] += 3.0
        _t1, parts1 = student_mod.distillation_loss_v2(
            prediction, self.expert, self.served, self.mask,
            lambda_kd=1.0, executed_chunk_length=EXECUTED)
        self.assertAlmostEqual(parts0['loss_kd_executed_lanes'],
                               parts1['loss_kd_executed_lanes'], places=6)

    def test_lambda_zero_keeps_pure_bc(self):
        zero = self.expert.clone()
        zero[:, :EXECUTED] += 1.0
        total, parts = student_mod.distillation_loss_v2(
            zero, self.expert, self.served, self.mask,
            lambda_kd=0.0, executed_chunk_length=EXECUTED)
        self.assertAlmostEqual(float(total), parts['loss_bc_full_horizon'], places=6)
        self.assertGreater(parts['loss_kd_executed_lanes'], 0.0)

    def test_raw_full_horizon_teacher_is_refused(self):
        with self.assertRaises(ValueError):
            student_mod.distillation_loss_v2(self.expert, self.expert, self.expert,
                                             self.mask, lambda_kd=1.0,
                                             executed_chunk_length=EXECUTED)

    def test_short_teacher_block_is_refused(self):
        with self.assertRaises(ValueError):
            student_mod.distillation_loss_v2(self.expert, self.expert,
                                             self.served[:, :EXECUTED - 2], self.mask,
                                             lambda_kd=1.0,
                                             executed_chunk_length=EXECUTED)

    def test_missing_teacher_is_refused(self):
        with self.assertRaises(ValueError):
            student_mod.distillation_loss_v2(self.expert, self.expert, None, self.mask,
                                             lambda_kd=1.0,
                                             executed_chunk_length=EXECUTED)

    def test_padded_lanes_are_masked_out_of_both_terms(self):
        expert, mask = batch_of(mask_lanes=3)
        prediction = expert.clone()
        prediction[:, 3:, :] = 99.0
        served = expert[:, :EXECUTED].clone()
        _total, parts = student_mod.distillation_loss_v2(
            prediction, expert, served, mask, lambda_kd=1.0,
            executed_chunk_length=EXECUTED)
        self.assertAlmostEqual(parts['loss_bc_full_horizon'], 0.0, places=6)
        self.assertAlmostEqual(parts['loss_kd_executed_lanes'], 0.0, places=6)
        # 3 batches x 3 unmasked lanes x 2 coordinates stay in the KD denominator.
        self.assertAlmostEqual(parts['kd_unmasked_lanes'], 3 * 3 * 2, places=6)


def write_fake_full_cache(root, windows=5, horizon=HORIZON):
    """A minimal but receipt-correct raw cache, for derivation tests.

    It carries the ``windows`` rows as well as the ids: the served-target cache is
    required to carry the window pool forward, so a source manifest without
    ``(episode_id, anchor)`` rows is a legitimate refusal, not a fixture detail.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    generator = np.random.default_rng(0)
    targets = generator.normal(size=(windows, horizon, 2)).astype(np.float32)
    with open(root / 'TARGETS.npy', 'wb') as stream:
        np.save(stream, targets, allow_pickle=False)
    window_ids, rows = [], []
    for index in range(windows):
        window_id = hashlib.sha256(f'ep|{index}'.encode()).hexdigest()
        window_ids.append(window_id)
        rows.append({'episode_id': f'ep{index}', 'anchor': 1, 'window_id': window_id})
    (root / 'WINDOW_IDS.txt').write_text('\n'.join(window_ids) + '\n', encoding='utf-8')
    (root / 'MANIFEST.json').write_text(json.dumps(
        {'schema': 'g05-teacher-cache-manifest-v1', 'window_ids': window_ids,
         'windows': rows, 'targets_shape': list(targets.shape)}, indent=2), encoding='utf-8')
    digest = hashlib.sha256((root / 'TARGETS.npy').read_bytes()).hexdigest()
    (root / 'RECEIPT.json').write_text(json.dumps(
        {'schema': 'g05-teacher-cache-receipt-v1', 'complete': True,
         'window_count': windows, 'targets_sha256': digest}, indent=2), encoding='utf-8')
    return targets, window_ids


class ServedCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.source = Path(self.tmp.name) / 'source'
        self.targets, self.window_ids = write_fake_full_cache(self.source)
        self.out = Path(self.tmp.name) / 'served'
        self.protocol = protocol_document()

    def _write(self):
        return cache_mod.write_served_cache(self.source, self.protocol, 'a' * 64,
                                           out_root=self.out)

    def test_derivation_is_the_registered_slice(self):
        result = self._write()
        served = np.load(self.out / cache_mod.SERVED_TARGETS_FILE)
        self.assertEqual(served.shape, (len(self.window_ids), EXECUTED, 2))
        self.assertTrue(np.array_equal(served, self.targets[:, 1:1 + EXECUTED]))
        self.assertEqual(result['manifest']['slice'], [1, 7])
        self.assertEqual(result['manifest']['source_targets_sha256'],
                         hashlib.sha256((self.source / 'TARGETS.npy').read_bytes()).hexdigest())

    def test_read_back_matches_and_binds_the_window_order(self):
        self._write()
        loaded = cache_mod.read_served_cache(self.out, self.protocol,
                                             expected_window_ids=self.window_ids)
        self.assertTrue(np.array_equal(loaded['targets'], self.targets[:, 1:7]))
        with self.assertRaises(ValueError):
            cache_mod.read_served_cache(self.out, self.protocol,
                                        expected_window_ids=list(reversed(self.window_ids)))

    def test_tampered_targets_are_refused(self):
        self._write()
        path = self.out / cache_mod.SERVED_TARGETS_FILE
        with open(path, 'wb') as stream:
            np.save(stream, np.zeros((len(self.window_ids), EXECUTED, 2),
                                     dtype=np.float32), allow_pickle=False)
        with self.assertRaises(ValueError):
            cache_mod.read_served_cache(self.out, self.protocol)

    def test_a_raw_cache_without_served_targets_is_refused(self):
        with self.assertRaises(ValueError):
            cache_mod.read_served_cache(self.source, self.protocol)

    def test_historical_loader_labels_the_material_pre_repair(self):
        loaded = cache_mod.read_historical_cache(self.source)
        self.assertEqual(loaded['label'], 'PRE_REPAIR_CACHE')
        self.assertEqual(list(loaded['targets'].shape), list(self.targets.shape))

    def test_historical_loader_refuses_drifted_targets(self):
        path = self.source / 'TARGETS.npy'
        with open(path, 'wb') as stream:
            np.save(stream, np.ones_like(self.targets), allow_pickle=False)
        with self.assertRaises(ValueError):
            cache_mod.read_historical_cache(self.source)

    def test_served_targets_from_full_rejects_a_non_horizon_block(self):
        with self.assertRaises(ValueError):
            cache_mod.served_targets_from_full(self.protocol, np.zeros((2, 5, 2)))

    def test_window_count_report(self):
        result = self._write()
        self.assertEqual(result['receipt']['window_count'], len(self.window_ids))
        self.assertEqual(result['receipt']['executed_chunk_length'], EXECUTED)


class ServedBatchLoaderTests(unittest.TestCase):
    def test_stacks_by_window_id(self):
        cache = {'targets': np.arange(3 * EXECUTED * 2, dtype=np.float32).reshape(
            3, EXECUTED, 2)}
        window_ids = ['w0', 'w1', 'w2']
        tensor = _served_teacher_targets(cache, window_ids, ['w2', 'w0'], 'cpu')
        self.assertEqual(tuple(tensor.shape), (2, EXECUTED, 2))
        self.assertTrue(np.array_equal(tensor[0].numpy(), cache['targets'][2]))
        self.assertTrue(np.array_equal(tensor[1].numpy(), cache['targets'][0]))

    def test_unknown_window_is_refused(self):
        cache = {'targets': np.zeros((2, EXECUTED, 2), dtype=np.float32)}
        with self.assertRaises(ValueError):
            _served_teacher_targets(cache, ['w0', 'w1'], ['nope'], 'cpu')


class AlignedArmRegistrationTests(unittest.TestCase):
    """``train`` must refuse a half-registered aligned arm before touching disk."""

    def _protocol(self, arm_block):
        return {'protocol_id': 'test-double',
                'training': {'arms': {'BC_ONLY': {'loss': 'smooth_l1_masked_expert',
                                                  'alpha_expert': 1.0,
                                                  'alpha_teacher': 0.0},
                                      'DISTILLED': arm_block}},
                'information_contract': {'n_obs_steps': 2, 'horizon': HORIZON,
                                         'executed_chunk_length': EXECUTED}}

    def test_unregistered_arm_is_refused(self):
        from research.deployment_efficiency.g05_train import train
        protocol = self._protocol({'loss': 'smooth_l1_masked_expert',
                                   'alpha_expert': 1.0, 'alpha_teacher': 0.0})
        with self.assertRaises(ValueError):
            train(protocol, 'digest', arm='DISTILLED_V2', seed=1,
                  run_root=Path(tempfile.gettempdir()) / 'g05r-not-used',
                  budget=None)

    def test_aligned_arm_without_lambda_is_refused(self):
        from research.deployment_efficiency.g05_train import train
        protocol = self._protocol({'loss': protocol_mod.ALIGNED_KD_LOSS})
        with self.assertRaises(ValueError):
            train(protocol, 'digest', arm='DISTILLED', seed=1,
                  run_root=Path(tempfile.gettempdir()) / 'g05r-not-used',
                  budget=None)


if __name__ == '__main__':
    unittest.main()
