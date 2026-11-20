"""Harmless subprocess fixtures only; no package/model/provider calls."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

spec = importlib.util.spec_from_file_location('execute079', Path(__file__).with_name('execute.py'))
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
BASE = e.ROOT/'reports/b2_kaggle_20261029/execution085'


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
            quota_confirmed=True, execution_mode="setup_then_forward", lifecycle_control_verified=True,
            lifecycle_evidence_sha256="fixture", setup_allocation_authorized=True, conditional_forward_authorized=True,
            installed_peak_bytes=1, retained_floor_bytes=1024**3,
            provider_task_identity="fixture", release_owner="Root",
            output_retrieval_plan="fixture", issued_epoch=1, expires_epoch=100, setup_seconds=30,
            setup_min_free_bytes=1024**3 + 49787617 + 1, work_root=str(self.root), mounts_sha256=e.sha(self.mounts),
            execution_wrapper_sha256=e.sha(e.__file__),
            source_binding_sha256=e.sha(Path(e.__file__).with_name('SOURCE_BINDING.json')))

    def run_fixture(self, code, seconds=5, floor=0):
        return e.run_owned([sys.executable, '-B', '-c', code], self.root, self.root,
                           'fixture', time.monotonic()+seconds, self.root/'STOP', floor)

    def test_actual_source_binding(self):
        self.assertGreater(len(e.validate_sources()), 5)

    def test_missing_or_self_issued_receipt_refused(self):
        for change in ({'lifecycle_control_verified': False}, {'conditional_forward_authorized': False}, {'installed_peak_bytes': 3*1024**3}, {'release_owner': 'worker'}, {'authorized': False}, {'issuer': 'student_deploy079'}, {'scope_sha256': 'bad'},
                       {'quota_confirmed': False}, {'worker_seconds': 301}, {'retries': 1},
                       {'setup_seconds': float('nan')}, {'expires_epoch': 3},
                       {'retained_floor_bytes': None}, {'retained_floor_bytes': 1024**3 - 1},
                       {'setup_min_free_bytes': 1024**3 + 49787617}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                e.validate_receipt(dict(self.receipt(), **change), self.root, self.mounts, now=10)

    def test_admission_identity(self):
        e.validate_receipt(self.receipt(), self.root, self.mounts, now=10)
        self.mounts.write_text('{"changed":true}')
        with self.assertRaises(ValueError):
            e.validate_receipt(self.receipt() | {'mounts_sha256': 'old'}, self.root, self.mounts, now=10)

    def test_setup_allocation_does_not_need_prior_live_runtime_receipt(self):
        receipt = self.receipt() | dict(execution_mode='setup_only', conditional_forward_authorized=False)
        self.assertNotIn('live_runtime_receipt', receipt)
        e.validate_receipt(receipt, self.root, self.mounts, now=10)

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

    def test_persistence_keeps_evidence_excludes_assets(self):
        (self.root/'runtime').mkdir()
        (self.root/'runtime'/'READY.json').write_text('{}')
        (self.root/'runtime'/'large.whl').write_bytes(b'asset')
        (self.root/'runtime'/'venv').mkdir()
        (self.root/'runtime'/'venv'/'secret.json').write_text('{}')
        (self.root/'forward066').mkdir()
        (self.root/'forward066'/'PREDICTIONS.json').write_text('{}')
        archive = e.persist_evidence(self.root)
        with e.tarfile.open(archive) as stream:
            names = stream.getnames()
        self.assertIn('runtime/READY.json', names)
        self.assertIn('forward066/PREDICTIONS.json', names)
        self.assertNotIn('runtime/large.whl', names)
        self.assertNotIn('runtime/venv/secret.json', names)
        self.assertEqual(e.read(self.root.parent/(self.root.name+'-evidence.json'))['sha256'], e.sha(archive))
        with self.assertRaises(FileExistsError):
            e.persist_evidence(self.root)
        archive.unlink()
        (self.root.parent/(self.root.name+'-evidence.json')).unlink()

    def test_retained_floor_differs_from_pre_install_reserve(self):
        receipt = self.receipt()
        floor = e.setup_floor(receipt)
        self.assertEqual(floor, 1024**3)
        self.assertLess(floor, receipt['setup_min_free_bytes'])
        self.assertEqual(receipt['setup_min_free_bytes'],
                         receipt['installed_peak_bytes'] + receipt['retained_floor_bytes']
                         + e.SOURCE_COPY_BYTES)

    def test_post_install_headroom_consumption_is_not_disk_floor(self):
        # A correctly admitted VM starts with setup_min_free_bytes; the install then
        # consumes installed_peak_bytes, leaving only the retained floor. The old
        # wiring enforced setup_min_free_bytes as the live floor and killed this state.
        receipt = self.receipt()
        floor = e.setup_floor(receipt)
        post_install_free = (receipt['setup_min_free_bytes']
                             - receipt['installed_peak_bytes'] - e.SOURCE_COPY_BYTES)
        self.assertGreaterEqual(post_install_free, floor)
        self.assertLess(post_install_free, receipt['setup_min_free_bytes'])
        with patch.object(e.shutil, 'disk_usage', return_value=SimpleNamespace(free=post_install_free)):
            self.assertEqual(self.run_fixture('import time;time.sleep(.5)', 5, floor), 0)
        self.assertEqual(e.read(self.root/'fixture_EXIT.json')['reason'], 'EXITED')

    def test_retained_floor_still_enforced_below_threshold(self):
        floor = e.setup_floor(self.receipt())
        with patch.object(e.shutil, 'disk_usage', return_value=SimpleNamespace(free=floor-1)):
            self.assertEqual(self.run_fixture('import time;time.sleep(2)', 5, floor), 125)
        self.assertEqual(e.read(self.root/'fixture_EXIT.json')['reason'], 'DISK_FLOOR')

    def test_bootstrap_identity_is_observed_not_named(self):
        command = e.bootstrap_probe_command(sys.executable)
        self.assertIn('sys.implementation.name=="cpython"', command[3])
        self.assertIn('os.path.realpath(sys.executable)', command[3])
        if sys.version_info[:2] != (3, 13) or importlib.util.find_spec('pip') is None:
            with self.assertRaises(ValueError):
                e.verify_bootstrap_python(sys.executable)
        else:
            self.assertEqual(e.verify_bootstrap_python(sys.executable)['implementation'], 'cpython')
        with self.assertRaises(ValueError):
            e.verify_bootstrap_python(self.root/'python3.13')

    def test_template_does_not_assert_unverified_interpreter(self):
        template = e.read(Path(e.__file__).with_name('ROOT_RECEIPT_TEMPLATE.json'))
        self.assertIsNone(template['bootstrap_python'])
        self.assertIsNone(template['retained_floor_bytes'])
        self.assertIn('verified', template['bootstrap_python_requirement'])
        self.assertEqual(template['execution_wrapper_sha256'], e.sha(e.__file__))

    def test_package_manifest_matches_zip_exactly(self):
        package = e.read(BASE/'PACKAGE.json')
        with zipfile.ZipFile(BASE/'EXECUTION085.zip') as archive:
            names = archive.namelist()
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(sorted(names), sorted(package['members']))
            for name, row in package['members'].items():
                raw = archive.read(name)
                self.assertEqual(len(raw), row['bytes'])
                self.assertEqual(hashlib.sha256(raw).hexdigest(), row['sha256'])
        self.assertEqual(e.sha(BASE/'EXECUTION085.zip'), package['zip_sha256'])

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
