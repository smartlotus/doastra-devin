"""Real Linux CPU processes only; no model, native world or provider calls."""
import json
import importlib.util
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from .job_supervisor import owned_run, terminal_archive, finalize_closed

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/mx_suffix010_continuation_20261027/supervisor001'
EVIDENCE = OUT / ('linux_cpu_' + str(time.time_ns()))


@unittest.skipUnless(sys.platform == 'linux', 'Real Linux /proc and subreaper required')
class LinuxTests(unittest.TestCase):
    def setUp(self):
        OUT.mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=OUT)
        self.run = Path(self.tmp.name)
        self.env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1')

    def tearDown(self):
        EVIDENCE.mkdir(exist_ok=True)
        shutil.copytree(self.run, EVIDENCE / self._testMethodName)
        self.tmp.cleanup()

    def run_child(self, code, **kw):
        result = owned_run([sys.executable, '-B', '-c', code], self.run / 'control',
            cwd=ROOT, env=self.env, stop=self.run / 'STOP', science_seconds=kw.get('seconds', 5),
            stop_grace=kw.get('grace', 1), close_grace=.3)
        self.assertTrue(result['group_closed'])
        self.assertEqual(json.loads((self.run / 'control/GROUP_CLOSED.json').read_text())['live_group_members'], [])
        return result

    def test_normal_exit_and_unrelated_process_survives(self):
        other = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(10)'])
        try:
            result = self.run_child('print("cpu fixture")')
            self.assertEqual(result['executed']['returncode'], 0)
            self.assertFalse(result['stopped'])
            self.assertIsNone(other.poll())
        finally:
            other.terminate(); other.wait(timeout=5)

    def test_stop_cooperatively_closes_and_preserves_evidence(self):
        code = ('from pathlib import Path;import time;'
                f'p=Path({str(self.run)!r});'
                '\nwhile not (p/"STOP").exists(): time.sleep(.02)'
                '\n(p/"SAVED.json").write_text("{\\"saved\\":true}")')
        timer = threading.Timer(.3, lambda: (self.run / 'STOP').write_text('fixture request'))
        timer.start()
        try: result = self.run_child(code)
        finally: timer.join()
        self.assertTrue(result['stopped'])
        self.assertEqual(result['executed']['returncode'], 0)
        self.assertTrue((self.run / 'SAVED.json').exists())
        self.assertFalse(result['forced'])

    def test_descendant_new_session_closed(self):
        code = ('import subprocess,sys;'
                'subprocess.Popen([sys.executable,"-c","import time;time.sleep(30)"],start_new_session=True)')
        result = self.run_child(code)
        self.assertTrue(result['orphaned_descendants'])

    def test_deadline_cooperative_stop(self):
        code = ('from pathlib import Path;import time;'
                f'p=Path({str(self.run / "STOP")!r});'
                '\nwhile not p.exists(): time.sleep(.01)')
        result = self.run_child(code, seconds=1.2, grace=.4)
        self.assertTrue(result['timed_out'])
        self.assertTrue(result['stopped'])
        self.assertEqual(result['executed']['returncode'], 0)

    def test_preexisting_stop_no_child(self):
        (self.run / 'STOP').write_text('existing request')
        with self.assertRaises(RuntimeError): self.run_child('raise AssertionError("must not execute")')
        self.assertFalse((self.run / 'control/COMMAND.json').exists())

    def test_uncooperative_child_is_exactly_closed(self):
        result = self.run_child('import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(30)',
                                seconds=1.4, grace=.4)
        self.assertTrue(result['forced'])
        self.assertTrue(result['timed_out'])

    def test_nonfinite_bounds_refused_before_dispatch(self):
        with self.assertRaises(ValueError): self.run_child('pass', seconds=float('inf'))
        self.assertFalse((self.run / 'control').exists())

    def test_initial_owner_failure_uses_actual_identity_and_closes(self):
        from research.mx_kaggle_20261025 import bounded
        original = bounded.identity
        calls = 0
        def fail_first(pid):
            nonlocal calls
            calls += 1
            if calls == 1: raise OSError('fixture initial identity read failure')
            return original(pid)
        with patch.object(bounded, 'identity', side_effect=fail_first):
            result = self.run_child('import time;time.sleep(30)')
        self.assertEqual(result['error_type'], 'OSError')
        self.assertTrue((self.run / 'control/OWNER_FALLBACK.json').exists())
        self.assertTrue(result['group_closed'])

    def test_relay_exception_still_archives_closed_failure(self):
        work = self.run / 'work'; work.mkdir()
        out = self.run / 'publication'; out.mkdir()
        evidence = work / 'EVIDENCE.txt'
        code = f'from pathlib import Path;import time;Path({str(evidence)!r}).write_text("retained actual child output");time.sleep(30)'
        def failed_relay(path):
            if evidence.exists(): raise OSError('fixture relay error after actual output')
        closure = owned_run([sys.executable, '-B', '-c', code], work / 'control', cwd=ROOT,
            env=self.env, stop=work / 'STOP', science_seconds=5, stop_grace=1, close_grace=.3,
            relay=failed_relay)
        self.assertTrue(closure['group_closed'])
        self.assertEqual(closure['error_type'], 'OSError')
        cfg = {'run_root': str(work), 'publication_root': str(out)}
        final = {'status': 'INCOMPLETE', 'terminal_provider_commit': False,
                 'execution_status': 'FAILED_OR_INCOMPLETE', 'error_type': 'OSError', 'child_exit': closure}
        # Use actual original finite-IO bound; mock only the outbound provider.
        original_io = ROOT / '.runtime/mx_suffix010_source_preflight001/source/mx_io_common.py'
        spec = importlib.util.spec_from_file_location('mx_io_common', original_io)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        with patch.dict(sys.modules, {'mx_io_common': module}), patch(
                'research.mx_suffix010_continuation_20261027.job_supervisor.publish_terminal',
                return_value={'fixture_only': True}) as publisher:
            finalize_closed(cfg, {'storage': {'min_free_bytes': 0}}, time.monotonic() + 20, final)
        publisher.assert_called_once()
        self.assertEqual(final['execution_status'], 'FAILED_OR_INCOMPLETE')
        self.assertTrue(final['status'].startswith('FAILED_CLOSED_ARCHIVE_PERSISTED'))
        import tarfile
        with tarfile.open(out / 'FULL_RUN.tar') as archive:
            self.assertEqual(archive.extractfile('run/EVIDENCE.txt').read(), b'retained actual child output')
            self.assertIn('run/control/GROUP_CLOSED.json', archive.getnames())
            self.assertIn('run/EXECUTION_DISPOSITION.json', archive.getnames())

    def test_unknown_closure_forbids_snapshot_and_publication(self):
        work = self.run / 'work'; work.mkdir()
        out = self.run / 'publication'; out.mkdir()
        final = {'status': 'INCOMPLETE', 'terminal_provider_commit': False,
                 'execution_status': 'FAILED_OR_INCOMPLETE'}
        with patch('research.mx_suffix010_continuation_20261027.job_supervisor.publish_terminal') as publisher:
            finalize_closed({'run_root': str(work), 'publication_root': str(out)},
                            {'storage': {'min_free_bytes': 0}}, time.monotonic() + 20, final)
        publisher.assert_not_called()
        self.assertEqual(final['status'], 'UNKNOWN_CLOSURE_NO_SNAPSHOT')
        self.assertFalse((out / 'FULL_RUN.tar').exists())

    def test_terminal_archive_includes_owned_closeout_and_raw_evidence(self):
        self.run_child('print("cpu fixture")')
        work = self.run / 'public'
        work.mkdir()
        shutil.copytree(self.run / 'control', work / 'control')
        (work / 'NATIVE_BUDGET.json').write_text('{"pending":true}')
        (work / 'STOP').write_text('preserve')
        archive = self.run / 'closed.tar'
        result = terminal_archive(work, archive, 0)
        self.assertGreaterEqual(result['members'], 8)


if __name__ == '__main__': unittest.main()
