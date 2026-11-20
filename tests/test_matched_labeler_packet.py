"""CPU-only packet integrity and teacher-queue boundary regression cases."""
from collections import deque
from pathlib import Path
import json
import random
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from research.matched_labeler.packet import encode, decode, fingerprint, dump, load
from research.matched_labeler import budget

ROOT = Path(__file__).resolve().parents[1]


class PacketTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / '.runtime/matched_labeler_cpu_fixtures'
        base.mkdir(exist_ok=True, parents=True)
        self.temp = tempfile.TemporaryDirectory(dir=base)
        self.path = Path(self.temp.name)

    def tearDown(self):
        self.assertIn((ROOT / '.runtime/matched_labeler_cpu_fixtures').resolve(), self.path.resolve().parents)
        self.temp.cleanup()

    def test_empty_and_partial_action_queue_restore_at_boundaries(self):
        for length in (0, 1, 5, 6):
            state = dict(action=deque([np.array([i, i+.5], np.float32) for i in range(length)], maxlen=6),
                         obs=deque([np.arange(5, dtype=np.float32)] * 2, maxlen=2),
                         query_count=7, raw16=np.zeros((16, 2), dtype=np.float32), cursor=6-length)
            node, arrays = encode(state)
            restored = decode(node, arrays)
            self.assertEqual(restored['action'].maxlen, 6)
            self.assertEqual(restored['obs'].maxlen, 2)
            for original, actual in zip(state['action'], restored['action']):
                np.testing.assert_array_equal(original, actual)
            if length:
                np.testing.assert_array_equal(state['action'].popleft(), restored['action'].popleft())
                self.assertEqual(len(restored['action']), length-1)
            else:
                self.assertFalse(restored['action'])

    def test_capture_tree_does_not_advance_python_or_numpy_rng(self):
        py = random.getstate()
        rng = np.random.default_rng(451)
        env = rng.bit_generator.state
        legacy = np.random.get_state()
        value = dict(python=py, numpy=legacy, env=env, native=b'\x00\x01native')
        tree, arrays = encode(value)
        restored = decode(tree, arrays)
        self.assertEqual(random.getstate(), py)
        self.assertEqual(rng.bit_generator.state, env)
        self.assertEqual(restored['python'], py)
        np.testing.assert_array_equal(restored['numpy'][1], legacy[1])

    def test_roundtrip_preserves_raw_binary_and_fingerprint(self):
        packet = dict(native=bytes(range(256)), mask=8191, state=np.array([76.026, 0., -0.], np.float64))
        before, arrays = encode(packet)
        result = dump(self.path / 'packet', packet)
        restored, envelope = load(self.path / 'packet')
        after, copied = encode(restored)
        self.assertEqual(result, fingerprint(before, arrays))
        self.assertEqual(result, fingerprint(after, copied))
        self.assertEqual(restored['native'], packet['native'])

    def test_state_and_queue_storage_are_independent_copies(self):
        action = np.array([.12, .03], dtype=np.float32)
        tree, arrays = encode(dict(queue=deque([action], maxlen=6)))
        frozen = fingerprint(tree, arrays)
        action[0] = .9
        restored = decode(tree, arrays)
        restored['queue'][0][1] = .8
        self.assertEqual(fingerprint(tree, arrays), frozen)

    def test_changed_queue_capacity_or_raw_array_is_detected(self):
        tree, arrays = encode(dict(queue=deque([np.array([1., 2.])], maxlen=6)))
        original = fingerprint(tree, arrays)
        tree['items']['queue']['maxlen'] = 5
        self.assertNotEqual(fingerprint(tree, arrays), original)
        tree['items']['queue']['maxlen'] = 6
        arrays['0'][0] += .01
        self.assertNotEqual(fingerprint(tree, arrays), original)

    def test_corrupted_archive_and_partial_packet_are_not_accepted(self):
        dump(self.path / 'packet', dict(native=b'evidence'))
        archive = self.path / 'packet.npz'
        archive.write_bytes(archive.read_bytes()+b'corruption')
        with self.assertRaisesRegex(ValueError, 'archive hash'):
            load(self.path / 'packet')
        (self.path / 'partial.npz').write_bytes(b'partial')
        with self.assertRaises(FileNotFoundError):
            load(self.path / 'partial')
        with self.assertRaises(FileExistsError):
            dump(self.path / 'partial', dict(value=1))

    def test_unsupported_objects_object_arrays_nonfinite_are_refused(self):
        for value in (object(), np.array([object()], dtype=object), float('nan')):
            with self.assertRaises((TypeError, ValueError)):
                encode(value)

    def test_qualification_precharges_and_deducts_parent_without_reset(self):
        contract = dict(digest='cpu-fixture', qualification_caps=budget.QUALIFICATION_CAPS,
                        parent_caps=budget.TOTAL_CAPS, qualification_wall_s=600,
                        output_cap_bytes=20*1024**2)
        with patch.object(budget, 'ROOT', self.path):
            ledger = budget.Budget(self.path/'run', contract)
            ledger.charge('live_controls', 12)
            with self.assertRaisesRegex(RuntimeError, 'call cap'):
                ledger.charge('live_controls')
        receipt = budget.read(self.path/'run/BUDGET.json')
        self.assertEqual(receipt['actual']['live_controls'], 12)
        self.assertEqual(receipt['parent_remaining']['live_controls'], 2080)

    def test_zero_training_and_exact_wall_caps_refuse_before_new_work(self):
        clock = [0.]
        contract = dict(digest='cpu-fixture', qualification_caps=budget.QUALIFICATION_CAPS,
                        parent_caps=budget.TOTAL_CAPS, qualification_wall_s=600,
                        output_cap_bytes=20*1024**2)
        with patch.object(budget, 'ROOT', self.path):
            ledger = budget.Budget(self.path/'run', contract, clock=lambda:clock[0])
            with self.assertRaisesRegex(RuntimeError, 'call cap'):
                ledger.charge('optimizer_updates')
            clock[0] = 600.
            with self.assertRaisesRegex(RuntimeError, 'wall cap'):
                ledger.charge('generations')
        self.assertEqual(ledger.actual['generations'], 0)

    def test_named_stop_does_not_become_a_completed_qualification(self):
        contract = dict(digest='cpu-fixture', qualification_caps=budget.QUALIFICATION_CAPS,
                        parent_caps=budget.TOTAL_CAPS, qualification_wall_s=600,
                        output_cap_bytes=20*1024**2)
        run = self.path/'run'
        run.mkdir()
        (run/'STOP').write_text('stop this fixture', encoding='utf8')
        with patch.object(budget, 'ROOT', self.path):
            ledger = budget.Budget(run, contract)
            with self.assertRaises(InterruptedError):
                ledger.charge('live_controls')
        self.assertEqual(ledger.actual['live_controls'], 0)

    def test_native_authority_is_checked_before_any_runtime_or_model_import(self):
        import sys
        from research.matched_labeler import worker
        with patch.object(worker, 'load_contract', return_value={'digest':'fixture'}), patch.object(worker, 'check_authority', side_effect=PermissionError('No scoped authority')):
            with self.assertRaises(PermissionError):
                worker.execute()
        self.assertNotIn('mujoco', sys.modules)
        self.assertNotIn('torch', sys.modules)

    def test_supervisor_does_not_spawn_without_scope(self):
        from research.matched_labeler import cli,worker
        with patch.object(cli,'load_contract',return_value={'digest':'fixture'}),patch.object(worker,'check_authority',side_effect=PermissionError('No scope')),patch.object(cli.subprocess,'Popen') as popen:
            with self.assertRaises(PermissionError):cli.supervise()
            popen.assert_not_called()


if __name__ == '__main__':
    unittest.main()
