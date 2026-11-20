"""Real sleep-only subprocesses; no models, credentials or provider."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from .owned import supervise,descendants

@unittest.skipUnless(sys.platform=='linux','Linux process ownership test')
class OwnedTests(unittest.TestCase):
    def test_nested_new_sessions_deadline(self):
        with tempfile.TemporaryDirectory() as d:
            stop=Path(d)/'STOP'
            grandchild="import time;time.sleep(60)"
            child="import subprocess,sys,time;subprocess.Popen([sys.executable,'-c',"+repr(grandchild)+"],start_new_session=True);time.sleep(60)"
            with self.assertRaisesRegex(RuntimeError,'DEADLINE'):
                supervise([sys.executable,'-c',child],stop,.4,grace=.1)
            self.assertTrue(stop.exists());self.assertEqual(descendants(),{})
    def test_parent_failure_orphans_are_closed(self):
        with tempfile.TemporaryDirectory() as d:
            child="import subprocess,sys;subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True);sys.exit(2)"
            with self.assertRaisesRegex(RuntimeError,'CHILD_FAILURE'):
                supervise([sys.executable,'-c',child],Path(d)/'STOP',2,grace=.1)
            self.assertEqual(descendants(),{})
    def test_success(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(supervise([sys.executable,'-c','pass'],Path(d)/'STOP',2,grace=.1),0)
    def test_soft_deadline_allows_closeout(self):
        with tempfile.TemporaryDirectory() as d:
            stop=Path(d)/'STOP';closed=Path(d)/'CLOSED'
            code="import time;from pathlib import Path\ns=Path("+repr(str(stop))+");c=Path("+repr(str(closed))+")\nwhile not s.exists():time.sleep(.01)\ntime.sleep(.05);c.write_text('drained')"
            with self.assertRaisesRegex(RuntimeError,'DEADLINE'):
                supervise([sys.executable,'-c',code],stop,.5,grace=.2)
            self.assertEqual(closed.read_text(),'drained');self.assertEqual(descendants(),{})

if __name__=='__main__':unittest.main()
