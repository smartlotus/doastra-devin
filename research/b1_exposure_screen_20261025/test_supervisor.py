import os
from pathlib import Path
import sys
import tempfile
import unittest
from .supervisor import supervise,archive_closed


class SupervisorTests(unittest.TestCase):
    def test_actual_child_exit_and_archive_readback(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run'
            r=supervise([sys.executable,'-c','print("fixture child")'],root,cwd=d,env=os.environ.copy(),seconds=10)
            self.assertEqual(r['returncode'],0)
            archive=archive_closed(root,Path(d)/'results.tar')
            self.assertIn('CHILD.log',archive['members'])
            self.assertFalse(archive['provider_persistence_verified'])
            with self.assertRaises(FileExistsError):supervise([],root,cwd=d,env={},seconds=1)
    def test_timeout_does_not_relaunch(self):
        with tempfile.TemporaryDirectory() as d:
            r=supervise([sys.executable,'-c','import time;time.sleep(60)'],Path(d)/'run',cwd=d,
                        env=os.environ.copy(),seconds=.1,grace=1)
            self.assertTrue(r['timed_out']);self.assertFalse(r['automatic_replay'])


if __name__=='__main__':unittest.main()
