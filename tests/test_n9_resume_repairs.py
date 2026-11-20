"""Regression checks for accidental key pauses, CPU coexistence and fast validation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import n9_resume_support as support
import n9_monitor as monitor
import n9_operations as ops
import n9_spatial_eval as n9


class ResumeRepairTests(unittest.TestCase):
    def test_extended_keys_cannot_pause_or_close(self):
        for sequence in [('\xe0', 'P'), ('\x00', 'P'), ('\xe0', 'Q')]:
            keys = iter(sequence)
            self.assertIsNone(monitor.read_control_key(lambda: next(keys)))
        for key in 'pPrRfFsS':
            self.assertIsNone(monitor.read_control_key(lambda: key))
        self.assertEqual(monitor.read_control_key(lambda: 'Q'), 'q')

    def test_real_cpu_python_with_train_in_command_does_not_block(self):
        child = subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(20)', 'train_spatial_eval'])
        try:
            with patch.object(ops.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, stdout='')):
                ops.check_gpu_idle()
            self.assertIsNone(child.poll())
        finally:
            child.terminate()
            child.wait(timeout=5)

    def test_actual_gpu_owner_still_refused(self):
        with patch.object(ops.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, stdout='99999\n')):
            with self.assertRaisesRegex(RuntimeError, 'GPU workers'):
                ops.check_gpu_idle()

    def test_cached_validation_invalidates_on_change_and_full_audit_bypasses(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp, patch.object(support, 'ROOT', Path(tmp)):
            path = Path(tmp) / 'evidence'; path.write_text('one')
            calls = []
            def verify():
                calls.append(1)
                return {'value': path.read_text()}
            self.assertEqual(support.verified('fixture', [path], verify), {'value': 'one'})
            support.verified('fixture', [path], verify)
            self.assertEqual(len(calls), 1)
            path.write_text('two')
            self.assertEqual(support.verified('fixture', [path], verify), {'value': 'two'})
            with patch.dict(os.environ, {'N9_FULL_VERIFY': '1'}):
                support.verified('fixture', [path], verify)
            self.assertEqual(len(calls), 3)

    def test_failed_verification_never_cached(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp, patch.object(support, 'ROOT', Path(tmp)):
            path = Path(tmp) / 'evidence'; path.write_text('bad')
            for _ in range(2):
                with self.assertRaises(ValueError):
                    support.verified('bad', [path], lambda: (_ for _ in ()).throw(ValueError('corrupt')))
            self.assertFalse((Path(tmp) / '.runtime/n9_verified_cache').exists())

    def test_named_foreign_stop_does_not_pause_n9_and_is_preserved(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp:
            path = Path(tmp) / 'STOP'
            for stage, expected in [('n10', False), ('n9', True), ('all', True), (None, True)]:
                path.write_text(json.dumps({'stage': stage}))
                self.assertEqual(support.stop_requested(tmp), expected)
                self.assertTrue(path.exists())

    def test_completed_gate_is_not_reverified_when_unchanged(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp:
            run = Path(tmp); folder = run / 'cell'; folder.mkdir()
            jobs = [{'key': 'a'}]
            for name, value in [('jobs.json', jobs), ('manifest.json', {}), ('batches.json', []),
                                ('gate.json', {'cell': 'cell', 'observed': 1, 'verdict': 'PASS', 'jobs_hash': n9.digest(jobs)})]:
                (folder / name).write_text(json.dumps(value))
            with patch.object(n9, 'verify_records', return_value={'verdict': 'PASS'}) as check:
                n9.completed_gate(run, {'id': 'cell'})
                n9.completed_gate(run, {'id': 'cell'})
                self.assertEqual(check.call_count, 1)
                (folder / 'episodes').mkdir()
                (folder / 'episodes/extra.json').write_text('{}')
                check.return_value = {'verdict': 'FAIL'}
                with self.assertRaises(n9.Blocked):
                    n9.completed_gate(run, {'id': 'cell'})


if __name__ == '__main__':
    unittest.main()
