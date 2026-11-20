"""Harmless fixtures: never fetch or install the reviewed payload."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from research.pi0_modelscope_env_20261028 import setup_chain as s


class SetupTests(unittest.TestCase):
    def environment(self, root):
        stack = contextlib.ExitStack()
        stack.enter_context(patch.object(s.sys, 'platform', 'linux'))
        stack.enter_context(patch.object(s.sys, 'version_info', (3, 12, 0)))
        stack.enter_context(patch.object(s, 'plan', return_value={'install': [], 'local_wheels': []}))
        stack.enter_context(patch.object(s.shutil, 'disk_usage', return_value=type('Disk', (), {'free': 10**15})()))
        evdev = root/'evdev.whl'; evdev.write_bytes(b'fixture')
        return stack, evdev

    def test_order_is_cache_binary_source_with_final_check_delegated_to_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); stack, evdev = self.environment(root)
            with stack, patch.object(s, 'stage') as stage:
                result = s.execute('report', evdev, 'repos', root/'new')
            commands = [call.args[0] for call in stage.call_args_list]
            self.assertEqual([c[c.index('--phase')+1] for c in commands], ['cache', 'binary', 'source'])
            self.assertTrue(all('--execute' in c for c in commands))
            self.assertTrue((root/'new/SETUP.json').exists())
            self.assertIn('NOT_HIP_QUALIFIED', result['status'])

    def test_failure_stops_downstream_and_preserves_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); stack, evdev = self.environment(root)
            with stack, patch.object(s, 'stage', side_effect=[None, RuntimeError('binary failed')]) as stage:
                with self.assertRaises(RuntimeError):
                    s.execute('report', evdev, 'repos', root/'new')
            self.assertEqual(stage.call_count, 2)
            self.assertTrue((root/'new/FAILED.json').exists())
            self.assertFalse((root/'new/SETUP.json').exists())
            self.assertEqual((root/'new/wheelhouse'/s.EVDEV_NAME).read_bytes(), b'fixture')

    def test_existing_attempt_rejected_before_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); stack, evdev = self.environment(root)
            with stack, patch.object(s, 'plan') as plan:
                with self.assertRaises(FileExistsError):
                    s.execute('report', evdev, 'repos', root)
                plan.assert_not_called()

    def test_stop_before_start_has_no_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); stack, evdev = self.environment(root)
            stop = root/'STOP'; stop.touch()
            with stack, self.assertRaises(InterruptedError):
                s.execute('report', evdev, 'repos', root/'new', stop_paths=[stop])
            self.assertFalse((root/'new').exists())

    def test_stop_at_stage_boundary_prevents_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); stack, evdev = self.environment(root)
            stop = root/'STOP'
            with stack, patch.object(s, 'stage', side_effect=lambda *a: stop.touch()) as stage:
                with self.assertRaises(InterruptedError):
                    s.execute('report', evdev, 'repos', root/'new', stop_paths=[stop])
            self.assertEqual(stage.call_count, 1)
            self.assertTrue((root/'new/FAILED.json').exists())

    def test_total_budget_cannot_restart_for_each_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); stack, evdev = self.environment(root)
            with stack, patch.object(s.time, 'monotonic', side_effect=[0, 2, 11, 11]), patch.object(s, 'stage') as stage:
                with self.assertRaises(TimeoutError):
                    s.execute('report', evdev, 'repos', root/'new', max_seconds=10)
            self.assertEqual(stage.call_count, 1)
            self.assertEqual(stage.call_args.args[2], 8)

    def test_report_identity_checked_before_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp)/'report'; report.write_text('{}')
            with patch.object(s.subprocess, 'check_output') as git, self.assertRaises(ValueError):
                s.plan(report, 'wheel', 'repos')
            git.assert_not_called()

    def test_fixed_evdev_checked_before_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); report = root/'report'; report.write_text('{}')
            wheel = root/s.EVDEV_NAME; wheel.write_bytes(b'wrong')
            with patch.object(s.binary, '_sha256', return_value=s.REPORT_SHA), patch.object(s.binary, 'reviewed_rows', return_value=[{}]*100), patch.object(s.subprocess, 'check_output') as git:
                with self.assertRaises(ValueError): s.plan(report, wheel, 'repos')
            git.assert_not_called()

    def test_source_head_mismatch_prevents_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); report = root/'report'; report.write_text('{}')
            wheel = root/s.EVDEV_NAME; wheel.write_bytes(b'0'*114542)
            with patch.object(s.binary, '_sha256', side_effect=[s.REPORT_SHA, s.EVDEV_SHA]), patch.object(s.binary, 'reviewed_rows', return_value=[{}]*100), patch.object(s.shutil, 'which', return_value='git'), patch.object(s.subprocess, 'check_output', return_value='wrong'):
                with self.assertRaisesRegex(ValueError, 'source HEAD'):
                    s.plan(report, wheel, 'repos')

    def test_default_cli_only_plans_portable_assets(self):
        with patch.object(sys, 'argv', ['setup_chain', '--assets', '/bundle/setup_assets']), patch.object(s, 'plan', return_value={'local_wheels': [{}]}) as plan, patch.object(s, 'execute') as execute, contextlib.redirect_stdout(io.StringIO()):
            s.main()
        execute.assert_not_called()
        self.assertEqual(plan.call_args.args[0], Path('/bundle/setup_assets/remote_wheels.json'))

    def test_internal_phase_requires_explicit_execute(self):
        with patch.object(sys, 'argv', ['setup_chain', '--phase', 'binary']), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            s.main()

    def test_binary_phase_defers_only_pip_check(self):
        with patch.object(sys, 'platform', 'linux'), patch.object(sys, 'version_info', (3, 12, 0)), patch.object(sys, 'argv', ['setup_chain', '--execute', '--phase', 'binary', '--attempt', '/new']), patch.object(s.binary, 'install') as install:
            s.main()
        self.assertEqual(install.call_args.kwargs, {'final_check': False, 'runner': s.child_run})

    def test_stage_actual_timeout_retains_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp)/'timeout.log'
            with self.assertRaises(subprocess.TimeoutExpired):
                s.stage([sys.executable, '-B', '-c', 'import time; time.sleep(5)'], log, 0.15)
            self.assertTrue(log.exists())

    def test_nonfinite_setup_budgets_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); stack, evdev = self.environment(root)
            with stack:
                for value in (float('nan'), float('inf'), -1, 0):
                    with self.subTest(value=value), self.assertRaises(ValueError):
                        s.execute('report', evdev, 'repos', root/'new', max_seconds=value)
            self.assertFalse((root/'new').exists())

    @unittest.skipUnless(sys.platform == 'linux', 'Linux process-group proof required')
    def test_stage_timeout_kills_grandchild_in_owned_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); pidfile = root/'child.pid'
            code = "import subprocess,sys,time,pathlib; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)"
            with self.assertRaises(subprocess.TimeoutExpired):
                s.stage([sys.executable, '-B', '-c', code, pidfile], root/'log', 1)
            pid = int(pidfile.read_text())
            # An orphan may be a zombie awaiting init reaping; it cannot work.
            deadline = time.monotonic()+3
            while time.monotonic() < deadline:
                status = Path('/proc')/str(pid)/'stat'
                if not status.exists() or status.read_text().split()[2] == 'Z':
                    break
                time.sleep(.05)
            else:
                self.fail('Owned grandchild still running after timeout')


if __name__ == '__main__':
    unittest.main()
