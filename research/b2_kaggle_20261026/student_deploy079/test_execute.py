"""Harmless subprocess fixtures only; no package/model/provider calls."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('execute079', Path(__file__).with_name('execute.py'))
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
BASE = e.ROOT/'reports/b2_kaggle_20261026/student_deploy079'


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=BASE)
        self.root = Path(self.tmp.name)
        self.mounts = self.root/'mounts.json'
        self.mounts.write_text('{}')

    def tearDown(self):
        self.tmp.cleanup()

    def receipt(self):
        return dict(issuer='Root', authorized=True, scope_sha256=e.SCOPE_SHA, device='cuda',
            worker_seconds=300, max_chunks=114, retries=0, single_writer_confirmed=True,
            quota_confirmed=True, issued_epoch=1, expires_epoch=100, setup_seconds=30,
            setup_min_free_bytes=1024**3, work_root=str(self.root), mounts_sha256=e.sha(self.mounts),
            execution_wrapper_sha256=e.sha(e.__file__),
            source_binding_sha256=e.sha(Path(e.__file__).with_name('SOURCE_BINDING.json')))

    def run_fixture(self, code, seconds=5):
        return e.run_owned([sys.executable, '-B', '-c', code], self.root, self.root,
                           'fixture', time.monotonic()+seconds, self.root/'STOP')

    def test_actual_source_binding(self):
        self.assertGreater(len(e.validate_sources()), 5)

    def test_missing_or_self_issued_receipt_refused(self):
        for change in ({'authorized': False}, {'issuer': 'student_deploy079'}, {'scope_sha256': 'bad'},
                       {'quota_confirmed': False}, {'worker_seconds': 301}, {'retries': 1},
                       {'setup_seconds': float('nan')}, {'expires_epoch': 3}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                e.validate_receipt(dict(self.receipt(), **change), self.root, self.mounts, now=10)

    def test_admission_identity(self):
        e.validate_receipt(self.receipt(), self.root, self.mounts, now=10)
        self.mounts.write_text('{"changed":true}')
        with self.assertRaises(ValueError):
            e.validate_receipt(self.receipt() | {'mounts_sha256': 'old'}, self.root, self.mounts, now=10)

    def test_refusal_before_subprocess(self):
        receipt = self.root/'resource.json'
        receipt.write_text('{}')
        with patch.object(e.subprocess, 'Popen') as popen, self.assertRaises(ValueError):
            e.execute(receipt, self.mounts, self.root/'work', Path('/kaggle/input/env'), Path('/usr/bin/python3.13'))
        popen.assert_not_called()
        self.assertFalse((self.root/'work').exists())

    def test_child_exit_propagates(self):
        self.assertEqual(self.run_fixture('raise SystemExit(7)'), 7)
        self.assertEqual(e.read(self.root/'fixture_EXIT.json')['returncode'], 7)

    def test_timeout_records_failure(self):
        start = time.monotonic()
        self.assertEqual(self.run_fixture('import time;time.sleep(30)', .3), 124)
        self.assertLess(time.monotonic()-start, 12)
        self.assertEqual(e.read(self.root/'fixture_EXIT.json')['reason'], 'TIMEOUT')

    def test_stop_refuses_launch(self):
        (self.root/'STOP').touch()
        with patch.object(e.subprocess, 'Popen') as popen, self.assertRaises(ValueError):
            self.run_fixture('raise SystemExit(0)')
        popen.assert_not_called()

    def test_zero_supervisor_exit_cannot_hide_failed_child(self):
        self.assertEqual(self.run_fixture('raise SystemExit(0)'), 0)
        e.write(self.root/'SUPERVISOR.json', dict(scope_sha256=e.SCOPE_SHA, reason='EXITED', returncode=9))
        self.assertEqual(e.forward_status(self.root, 0), 9)

    def test_supervisor_timeout_propagates(self):
        e.write(self.root/'SUPERVISOR.json', dict(scope_sha256=e.SCOPE_SHA, reason='TIMEOUT', returncode=-9))
        self.assertEqual(e.forward_status(self.root, 0), 124)

    def test_missing_completion_is_failure(self):
        e.write(self.root/'SUPERVISOR.json', dict(scope_sha256=e.SCOPE_SHA, reason='EXITED', returncode=0))
        with self.assertRaises(FileNotFoundError):
            e.forward_status(self.root, 0)

    @unittest.skipUnless(os.name == 'posix', 'Actual Linux process-group tree test requires Linux')
    def test_grandchild_killed_on_timeout(self):
        marker = self.root/'escaped.txt'
        child = 'import time,pathlib;time.sleep(1.5);pathlib.Path('+repr(str(marker))+').touch()'
        code = 'import subprocess,sys,time;subprocess.Popen([sys.executable,"-c",'+repr(child)+']);time.sleep(30)'
        self.assertEqual(self.run_fixture(code, .4), 124)
        time.sleep(1.6)
        self.assertFalse(marker.exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
