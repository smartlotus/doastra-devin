import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from .bounded import run, members, identity, signal_descendants
import signal


@unittest.skipUnless(sys.platform=='linux','Actual Linux process groups required')
class BoundedTests(unittest.TestCase):
    def execute(self, root, code, seconds=5, grace=.3):
        return run([sys.executable,'-c',code],root/'command',cwd=root,
                   env=dict(os.environ),seconds=seconds,grace=grace,stop=root/'STOP')

    def assert_closed(self, root):
        receipt=json.loads((root/'command/GROUP_CLOSED.json').read_bytes())
        self.assertEqual(receipt['live_group_members'],[])
        self.assertEqual(members(receipt['owner']['pid']),[])

    def test_real_normal_child_and_duplicate_refusal(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            result=self.execute(root,'print("MX preparation fixture")')
            self.assertEqual(result['status'],'PREPARATION_EXITED')
            self.assertEqual(result['returncode'],0);self.assert_closed(root)
            with self.assertRaises(FileExistsError):self.execute(root,'raise Exception("replay")')

    def test_nonzero_exit_cannot_admit(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);result=self.execute(root,'raise SystemExit(7)')
            self.assertEqual(result['returncode'],7)
            self.assertEqual(result['status'],'PREPARATION_FAILED_OR_STOPPED');self.assert_closed(root)

    def test_stop_before_dispatch_creates_no_process_or_operation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'STOP').touch()
            with self.assertRaisesRegex(RuntimeError,'STOP'):self.execute(root,'print("bad")')
            self.assertFalse((root/'command').exists())

    def test_live_stop_closes_group_but_leaves_unrelated_process_alive(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            unrelated=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'])
            def request():
                deadline=time.monotonic()+5
                while not (root/'ready').exists() and time.monotonic()<deadline:time.sleep(.02)
                (root/'STOP').touch()
            t=threading.Thread(target=request);t.start()
            try:
                result=self.execute(root,"from pathlib import Path;import time;Path('ready').touch();time.sleep(20)",seconds=8)
                self.assertTrue(result['stopped']);self.assert_closed(root)
                self.assertIsNone(unrelated.poll())
            finally:
                t.join();unrelated.terminate();unrelated.wait(timeout=3)

    def test_timeout_kills_term_resistant_descendant(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            resistant="import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(20)"
            code="import subprocess,sys,time;subprocess.Popen([sys.executable,'-c',"+repr(resistant)+"]);time.sleep(20)"
            result=self.execute(root,code,seconds=.5)
            self.assertTrue(result['timed_out']);self.assertTrue(result['forced']);self.assert_closed(root)

    def test_orphan_after_success_is_closed_and_not_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            code="import subprocess,sys;subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'])"
            result=self.execute(root,code)
            self.assertEqual(result['returncode'],0)
            self.assertTrue(result['orphaned_descendants'])
            self.assertEqual(result['status'],'PREPARATION_FAILED_OR_STOPPED');self.assert_closed(root)

    def test_orphan_in_new_group_or_new_session_is_still_owned(self):
        for option in ('process_group=0','start_new_session=True'):
            with self.subTest(option=option),tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                code="import subprocess,sys;subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'],"+option+")"
                result=self.execute(root,code)
                self.assertTrue(result['orphaned_descendants'])
                self.assertEqual(result['status'],'PREPARATION_FAILED_OR_STOPPED');self.assert_closed(root)

    def test_anchor_deadline_closes_work_after_controller_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);project=Path(__file__).resolve().parents[2]
            code="from research.mx_kaggle_20261025.bounded import run;import os,sys;from pathlib import Path;p=Path(sys.argv[1]);run([sys.executable,'-c','import time;time.sleep(30)'],p/'command',cwd=p,env=dict(os.environ),seconds=2,grace=.2,stop=p/'STOP')"
            parent=subprocess.Popen([sys.executable,'-B','-c',code,str(root)],cwd=project,
                env=dict(os.environ,PYTHONPATH=str(project)),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            owner=None
            try:
                until=time.monotonic()+5
                while not (root/'command/ANCHOR_READY.json').exists() and time.monotonic()<until:time.sleep(.02)
                owner=json.loads((root/'command/OWNER.json').read_bytes())
                parent.kill();parent.wait(timeout=3)
                until=time.monotonic()+10
                while members(owner['pid']) and time.monotonic()<until:time.sleep(.05)
                self.assertEqual(members(owner['pid']),[])
                self.assertTrue((root/'command/ANCHOR_DEADLINE.json').exists())
            finally:
                if parent.poll() is None:parent.kill();parent.wait(timeout=3)
                if owner and identity(owner['pid'])==owner:
                    signal_descendants(owner,signal.SIGKILL);os.kill(owner['pid'],signal.SIGKILL)


if __name__=='__main__':unittest.main()
