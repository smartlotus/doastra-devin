"""Actual Linux process tests; local temporary files only, no provider calls."""
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time
import unittest
from .entry import bounded

BASE=Path(__file__).resolve().parents[3]/'reports/project_status_20261028/act_cloud026'


@unittest.skipUnless(sys.platform=='linux','Real Linux session/process tests')
class LinuxTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory(dir=BASE);self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def child(self):
        return [sys.executable,'-B','-c',"import os, pathlib, time; pathlib.Path('PID').write_text(str(os.getpid())); time.sleep(30)"]
    def assert_exited(self):
        pid=int((self.root/'PID').read_text())
        with self.assertRaises(ProcessLookupError):os.kill(pid,0)
    def test_real_timeout(self):
        started=time.monotonic()
        with self.assertRaises(TimeoutError):bounded(self.child(),self.root,dict(os.environ),started+.4,self.root/'STOP',self.root/'log')
        self.assertLess(time.monotonic()-started,5);self.assert_exited()
    def test_real_stop(self):
        started=time.monotonic();timer=threading.Timer(.3,lambda:(self.root/'STOP').touch());timer.start()
        try:
            with self.assertRaises(TimeoutError):bounded(self.child(),self.root,dict(os.environ),started+20,self.root/'STOP',self.root/'log')
        finally:timer.join()
        self.assertLess(time.monotonic()-started,5);self.assert_exited()


if __name__=='__main__':unittest.main()
