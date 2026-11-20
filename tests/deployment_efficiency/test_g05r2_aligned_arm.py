"""CPU tests for the G05R2 aligned-KD identity and its pilot gate.

Four things are pinned:

* the aligned loss can only be registered by the aligned identity, with a positive
  pre-registered weight and the executed lane range, and never with alpha keys
  (which would silently re-create the old mixture);
* the served-target cache is receipt-bound, carries its window pool, and a
  truncated one can never be read as training material;
* the pilot gate refuses a falling loss and reports exactly which of the four
  evidence items is missing;
* the two new metrics compute on real artifacts (a frozen checkpoint, the frozen
  bundle and a temporarily derived served cache) without a GPU.

No GPU, no teacher weights, no MuJoCo.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import g05_protocol as protocol_mod  # noqa: E402
from research.deployment_efficiency import g05_teacher_cache as cache_mod  # noqa: E402
from research.deployment_efficiency import g05r2_pilot as pilot_mod  # noqa: E402

FROZEN_ALIGNED = ROOT / 'reports/deployment_direction_20261004/G05R2_PROTOCOL.json'
LEGACY = ROOT / 'reports/deployment_direction_20261003/G05_PROTOCOL.json'
DISPATCH = ROOT / 'runs/g05r2_dispatch.py'
FROZEN_BC_CHECKPOINT = ROOT / 'runs/g05_bc_only_seed5101_65eab85e9e4a/checkpoints/step_005000'


def load_dispatch():
    spec = importlib.util.spec_from_file_location('g05r2_dispatch', DISPATCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AlignedIdentityRegistration(unittest.TestCase):
    def setUp(self):
        self.doc = protocol_mod.build_g05r2_protocol(created_utc='2026-10-05T00:00:00Z')

    def test_identity_and_single_factor(self):
        self.assertEqual(self.doc['protocol_id'], protocol_mod.ALIGNED_PROTOCOL_ID)
        self.assertEqual(self.doc['protocol_version'], protocol_mod.ALIGNED_PROTOCOL_VERSION)
        arm = self.doc['training']['arms']['DISTILLED']
        self.assertEqual(arm['loss'], protocol_mod.ALIGNED_KD_LOSS)
        self.assertEqual(arm['kd_lane_range'], [0, 6])
        self.assertGreater(arm['lambda_kd'], 0)
        self.assertIn('pre-registered', arm['lambda_rationale'])
        self.assertNotIn('alpha_teacher', arm)
        self.assertEqual(self.doc['training']['arms']['BC_ONLY']['loss'],
                         'smooth_l1_masked_expert')
        self.assertEqual(protocol_mod.serving_slice_teacher(self.doc), (1, 7))
        self.assertEqual(protocol_mod.serving_slice_student(self.doc), (0, 6))

    def test_served_cache_and_pilot_blocks(self):
        block = self.doc['served_cache']
        self.assertEqual(block['file'], 'SERVED_TARGETS.npy')
        self.assertEqual(block['shape'], protocol_mod.SERVED_TARGETS_SHAPE_RULE)
        self.assertEqual(block['slice_rule'], protocol_mod.SERVING_TEACHER_SLICE_RULE)
        self.assertTrue(block['must_be_receipt_bound'])
        self.assertEqual(block['source_cache'], protocol_mod.SERVED_CACHE_SOURCE)
        pilot = self.doc['pilot']
        self.assertEqual(pilot['updates'], 1000)
        self.assertEqual(pilot['pair'], ['BC_ONLY', 'DISTILLED'])
        self.assertTrue(pilot['loss_descent_is_not_clearance'])
        self.assertEqual(list(pilot['clearance_required_evidence']),
                         list(protocol_mod.PILOT_EVIDENCE_ITEMS))
        self.assertEqual(pilot['second_seed_unlock'],
                         'only_after_pilot_clearance_receipt')

    def test_served_equivalence_tolerance_is_pre_registered(self):
        equivalence = self.doc['serving_contract']['served_equivalence']
        self.assertEqual(equivalence['tolerance'],
                         protocol_mod.SERVED_EQUIVALENCE_TOLERANCE)
        self.assertEqual(equivalence['max_abs_diff_m'],
                         protocol_mod.SERVED_EQUIVALENCE_MAX_ABS_DIFF_M)
        self.assertEqual(equivalence['frozen_before'],
                         protocol_mod.SERVED_EQUIVALENCE_FROZEN_BEFORE)
        self.assertIn('may not be widened', equivalence['on_mismatch'])

    def test_a_relaxed_served_tolerance_is_rejected(self):
        for key, value in (('max_abs_diff_m', 0.01),
                           ('tolerance', 'near_enough'),
                           ('frozen_before', 'after seeing the number'),
                           ('on_mismatch', 'widen the tolerance')):
            broken = copy.deepcopy(self.doc)
            broken['serving_contract']['served_equivalence'][key] = value
            with self.assertRaises(ValueError):
                protocol_mod.validate_protocol(broken)

    def test_a_bare_lambda_without_a_rationale_is_rejected(self):
        broken = copy.deepcopy(self.doc)
        broken['training']['arms']['DISTILLED'].pop('lambda_rationale')
        with self.assertRaises(ValueError):
            protocol_mod.validate_protocol(broken)

    def test_negative_or_missing_lambda_is_rejected(self):
        for value in (0, -0.5, None):
            broken = copy.deepcopy(self.doc)
            broken['training']['arms']['DISTILLED']['lambda_kd'] = value
            with self.assertRaises(ValueError):
                protocol_mod.validate_protocol(broken)

    def test_wrong_lane_range_is_rejected(self):
        broken = copy.deepcopy(self.doc)
        broken['training']['arms']['DISTILLED']['kd_lane_range'] = [1, 7]
        with self.assertRaises(ValueError):
            protocol_mod.validate_protocol(broken)

    def test_alpha_keys_on_the_aligned_arm_are_rejected(self):
        broken = copy.deepcopy(self.doc)
        broken['training']['arms']['DISTILLED']['alpha_teacher'] = 0.5
        broken['training']['arms']['DISTILLED']['alpha_expert'] = 0.5
        with self.assertRaises(ValueError):
            protocol_mod.validate_protocol(broken)

    def test_only_the_aligned_identity_may_register_the_aligned_loss(self):
        if not LEGACY.is_file():
            self.skipTest('the frozen G05 protocol is not present')
        broken = protocol_mod.load_protocol(LEGACY)
        broken = copy.deepcopy(broken)
        broken['training']['arms']['DISTILLED'] = {
            'loss': protocol_mod.ALIGNED_KD_LOSS, 'lambda_kd': 0.5,
            'kd_lane_range': [0, 6], 'served_targets': 'SERVED_TARGETS.npy'}
        with self.assertRaises(ValueError):
            protocol_mod.validate_protocol(broken)

    def test_pilot_must_refuse_a_falling_loss(self):
        broken = copy.deepcopy(self.doc)
        broken['pilot']['loss_descent_is_not_clearance'] = False
        with self.assertRaises(ValueError):
            protocol_mod.validate_protocol(broken)
        broken = copy.deepcopy(self.doc)
        broken['pilot']['clearance_required_evidence'] = list(
            protocol_mod.PILOT_EVIDENCE_ITEMS)[:3]
        with self.assertRaises(ValueError):
            protocol_mod.validate_protocol(broken)
        broken = copy.deepcopy(self.doc)
        broken['pilot']['second_seed_unlock'] = 'whenever'
        with self.assertRaises(ValueError):
            protocol_mod.validate_protocol(broken)

    def test_served_cache_shape_drift_is_rejected(self):
        broken = copy.deepcopy(self.doc)
        broken['served_cache']['shape'] = '[N, 16, 2]'
        with self.assertRaises(ValueError):
            protocol_mod.validate_protocol(broken)

    def test_missing_blocks_are_rejected(self):
        for key in ('served_cache', 'pilot'):
            broken = copy.deepcopy(self.doc)
            broken.pop(key)
            with self.assertRaises(ValueError):
                protocol_mod.validate_protocol(broken)

    def test_frozen_aligned_protocol_agrees_with_the_code(self):
        if not FROZEN_ALIGNED.is_file():
            self.skipTest('G05R2_PROTOCOL.json has not been materialized yet')
        doc = protocol_mod.load_protocol(FROZEN_ALIGNED)
        self.assertEqual(doc['protocol_id'], protocol_mod.ALIGNED_PROTOCOL_ID)
        self.assertEqual(doc['serving_contract'], protocol_mod.build_g05r2_protocol(
            created_utc=doc['created_utc'])['serving_contract'])
        self.assertEqual(doc['pilot']['clearance_rule'], protocol_mod.PILOT_CLEARANCE_RULE)
        self.assertFalse(doc['budget']['execution_enabled'])
        self.assertFalse(doc['admission']['execution_enabled'])

    def test_record_shows_a_single_factor_diff(self):
        record_path = ROOT / ('reports/deployment_direction_20261004/rev_000/'
                              'ALIGNED_IDENTITY_RECORD.json')
        if not record_path.is_file():
            self.skipTest('the aligned identity record has not been materialized yet')
        record = json.loads(record_path.read_text(encoding='utf-8-sig'))
        self.assertEqual(record['single_factor']['changed'],
                         'training.arms.DISTILLED.loss')
        self.assertIn('training', record['top_level_diff_keys'])
        self.assertEqual(record['unexplained_diff_keys'], [],
                         'every difference from the repair identity must be registered')
        self.assertEqual(set(record['explained_diff_keys']),
                         set(record['top_level_diff_keys']))


def write_fake_full_cache(root, windows=6, horizon=16):
    """A receipt-correct raw cache so the derivation paths can be exercised."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    generator = np.random.default_rng(3)
    targets = generator.normal(size=(windows, horizon, 2)).astype(np.float32)
    with open(root / 'TARGETS.npy', 'wb') as stream:
        np.save(stream, targets, allow_pickle=False)
    window_ids, rows = [], []
    for index in range(windows):
        import hashlib
        window_id = hashlib.sha256(f'ep{index}|1'.encode()).hexdigest()
        window_ids.append(window_id)
        rows.append({'episode_id': f'ep{index}', 'anchor': 1, 'window_id': window_id})
    (root / 'WINDOW_IDS.txt').write_text('\n'.join(window_ids) + '\n', encoding='utf-8')
    (root / 'MANIFEST.json').write_text(json.dumps(
        {'schema': 'g05-teacher-cache-manifest-v1', 'window_ids': window_ids,
         'windows': rows, 'targets_shape': list(targets.shape)}, indent=2),
        encoding='utf-8')
    digest = cache_mod._sha256(root / 'TARGETS.npy')
    (root / 'RECEIPT.json').write_text(json.dumps(
        {'schema': 'g05-teacher-cache-receipt-v1', 'complete': True,
         'window_count': windows, 'targets_sha256': digest}, indent=2), encoding='utf-8')
    return targets, rows


class ServedCacheContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.source = self.base / 'source'
        self.targets, self.rows = write_fake_full_cache(self.source)
        self.doc = protocol_mod.build_g05r2_protocol(created_utc='2026-10-05T00:00:00Z')

    def test_carries_the_window_pool_forward(self):
        out = self.base / 'served'
        written = cache_mod.write_served_cache(self.source, self.doc, 'b' * 64,
                                              out_root=out)
        loaded = cache_mod.read_served_cache(out, self.doc)
        self.assertEqual(loaded['window_ids'], [row['window_id'] for row in self.rows])
        self.assertEqual(loaded['windows'], [(row['episode_id'], row['anchor'])
                                            for row in self.rows])
        self.assertTrue(written['manifest']['complete'])

    def test_truncated_cache_is_incomplete_and_refused(self):
        out = self.base / 'served_truncated'
        written = cache_mod.write_served_cache(self.source, self.doc, 'b' * 64,
                                              out_root=out, limit=2)
        self.assertFalse(written['manifest']['complete'])
        self.assertTrue(written['manifest']['truncated'])
        self.assertFalse(written['receipt']['complete'])
        with self.assertRaises(ValueError):
            cache_mod.read_served_cache(out, self.doc)

    def test_served_rows_are_the_registered_slice(self):
        out = self.base / 'served_slice'
        cache_mod.write_served_cache(self.source, self.doc, 'b' * 64, out_root=out)
        loaded = cache_mod.read_served_cache(out, self.doc)
        self.assertTrue(np.array_equal(loaded['targets'], self.targets[:, 1:7]))


class PilotCheckpointSelection(unittest.TestCase):
    def _write(self, payload):
        path = Path(self.tmp.name) / 'RESULT.json'
        path.write_text(json.dumps(payload), encoding='utf-8')
        return path

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)

    def test_partial_pilot_prefix_is_accepted(self):
        path = self._write({'status': 'PARTIAL', 'updates': 1000, 'target_updates': 5000,
                            'best': {'checkpoint': 'x'}})
        checkpoint, reason, summary = pilot_mod._checkpoint_from(path, minimum_updates=1000)
        self.assertEqual(checkpoint, 'x')
        self.assertIsNone(reason)
        self.assertEqual(summary['updates'], 1000)

    def test_a_short_run_is_refused(self):
        path = self._write({'status': 'PARTIAL', 'updates': 400,
                            'best': {'checkpoint': 'x'}})
        checkpoint, reason, _summary = pilot_mod._checkpoint_from(path,
                                                                 minimum_updates=1000)
        self.assertIsNone(checkpoint)
        self.assertIn('below the pilot minimum', reason)

    def test_a_paused_run_is_not_a_finished_run(self):
        path = self._write({'status': 'PAUSED', 'updates': 1000,
                            'best': {'checkpoint': 'x'}})
        checkpoint, reason, _summary = pilot_mod._checkpoint_from(path,
                                                                 minimum_updates=1000)
        self.assertIsNone(checkpoint)
        self.assertIn('paused', reason)

    def test_missing_result_is_reported(self):
        checkpoint, reason, summary = pilot_mod._checkpoint_from(
            Path(self.tmp.name) / 'nope.json', minimum_updates=1000)
        self.assertIsNone(checkpoint)
        self.assertIn('no RESULT.json', reason)
        self.assertIsNone(summary)


class ClosedLoopPrefixReceipt(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_absent_receipt_is_not_measured(self):
        item = pilot_mod.closed_loop_prefix(self.dir)
        self.assertEqual(item['status'], 'NOT_MEASURED')

    def test_wrong_schema_is_incomplete(self):
        (self.dir / 'CLOSED_LOOP_PREFIX.json').write_text(
            json.dumps({'schema': 'something-else', 'complete': True}), encoding='utf-8')
        item = pilot_mod.closed_loop_prefix(self.dir)
        self.assertEqual(item['status'], 'INCOMPLETE')
        self.assertIn('schema', item['reason'])


class FullRoundGate(unittest.TestCase):
    """The full round must not start on an edited or incomplete clearance."""

    def setUp(self):
        self.dispatch = load_dispatch()

    def test_edited_receipt_fails_its_own_digest(self):
        payload = {'schema': 'g05r2-pilot-clearance-v1', 'verdict': 'PILOT_CLEARANCE_EARNED',
                   'evidence': {}}
        self.assertFalse(self.dispatch.verify_receipt_hash(payload))
        from research.deployment_efficiency import execution
        payload['receipt_sha256'] = execution.sha256_text(execution.canonical(payload))
        self.assertTrue(self.dispatch.verify_receipt_hash(payload))
        payload['verdict'] = 'PILOT_CLEARANCE_INCOMPLETE'
        self.assertFalse(self.dispatch.verify_receipt_hash(payload),
                         'an edited receipt must fail the digest check')

    def test_build_plan_covers_the_registered_sequence(self):
        doc, digest = self.dispatch.load_protocol()
        steps, requirements, state_dir, _note = self.dispatch.build_plan('pilot', doc, digest)
        self.assertEqual([step[0] for step in steps],
                         ['admission', 'train_BC_ONLY', 'train_DISTILLED'])
        self.assertTrue(all('train-compact-student' in actions
                            for _path, actions, _label in requirements))
        steps, requirements, _state, _note = self.dispatch.build_plan('full', doc, digest)
        self.assertEqual(len(steps), 5)
        self.assertEqual(len(requirements), 4)


class RealArtifactMetricSmoke(unittest.TestCase):
    """The two new metrics must compute on the frozen artifacts, on a CPU."""

    @classmethod
    def setUpClass(cls):
        if not FROZEN_ALIGNED.is_file():
            raise unittest.SkipTest('G05R2_PROTOCOL.json has not been materialized yet')
        if not FROZEN_BC_CHECKPOINT.is_dir():
            raise unittest.SkipTest('the frozen BC_ONLY checkpoint is not present')
        cls.doc = protocol_mod.load_protocol(FROZEN_ALIGNED)
        cls.digest = protocol_mod.protocol_digest(cls.doc)
        cls.served_source = ROOT / protocol_mod.SERVED_CACHE_SOURCE

    def test_held_out_metric_is_finite_and_episode_isolated(self):
        metric = pilot_mod.held_out_metric(self.doc, str(FROZEN_BC_CHECKPOINT), limit=2,
                                           device='cpu')
        self.assertTrue(np.isfinite(metric['masked_smooth_l1']))
        self.assertGreater(metric['masked_smooth_l1'], 0.0)
        self.assertTrue(metric['episode_isolated'])
        self.assertEqual(len(metric['per_lane_mean_abs_error_m']), 16)

    def test_aligned_six_metric_uses_the_derived_cache(self):
        if not self.served_source.is_dir():
            self.skipTest('the raw teacher cache is not present on this machine')
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out = Path(tmp) / 'served'
            cache_mod.write_served_cache(self.served_source, self.doc, self.digest,
                                         out_root=out, limit=3)
            with self.assertRaises(ValueError):
                cache_mod.read_served_cache(out, self.doc)  # truncated is refused
            cache_mod.write_served_cache(self.served_source, self.doc, self.digest,
                                         out_root=out)
            metric = pilot_mod.aligned_six_metric(self.doc, self.digest,
                                                  str(FROZEN_BC_CHECKPOINT), limit=2,
                                                  device='cpu', served_root=out)
        self.assertTrue(np.isfinite(metric['mean_abs_error_m']))
        self.assertGreater(metric['mean_abs_error_m'], 0.0)
        self.assertEqual(metric['executed_chunk_length'], 6)


if __name__ == '__main__':
    unittest.main()
