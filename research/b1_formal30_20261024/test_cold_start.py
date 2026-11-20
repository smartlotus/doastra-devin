from pathlib import Path
import sys
import tempfile
import unittest
import subprocess
import time
from unittest.mock import Mock
from .cold_start import command
from research.pusht_formal_act_20261024.portable_unit.manifest import read

ROOT=Path(__file__).resolve().parents[2]


class ColdCommandTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name);self.boundary=Mock(operation_seconds=10)

    def test_real_child_gets_fixed_environment_and_closed_exit(self):
        code='import os;assert os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8";assert os.environ["HF_HUB_OFFLINE"]=="1"'
        command(self.base,'probe',[sys.executable,'-B','-c',code],self.boundary)
        proof=read(self.base/'cold_children/probe/EXIT.json')
        self.assertEqual(proof['exit_code'],0);self.assertTrue(proof['stdout_closed'])
        self.assertEqual(proof['child'],read(self.base/'cold_children/probe/OWNER.json'))
        with self.assertRaises(FileExistsError):command(self.base,'probe',[sys.executable,'-c','pass'],self.boundary)

    def test_failed_installer_is_not_success_or_replayed(self):
        with self.assertRaises(RuntimeError):command(self.base,'failure',[sys.executable,'-c','raise SystemExit(7)'],self.boundary)
        self.assertEqual(read(self.base/'cold_children/failure/EXIT.json')['exit_code'],7)

    def test_expired_operation_never_fabricates_exit_or_release(self):
        self.boundary.operation_seconds=.05
        with self.assertRaises(subprocess.TimeoutExpired) as raised:
            command(self.base,'timeout',[sys.executable,'-c','import time;time.sleep(.4)'],self.boundary)
        folder=self.base/'cold_children/timeout'
        self.assertTrue((self.base/'STOP').exists());self.assertFalse((folder/'EXIT.json').exists())
        self.assertFalse(read(folder/'UNRESOLVED_CHILD.json')['release_eligible'])
        # This fixture exits naturally; production must reconcile its original
        # exact child rather than retrying or assuming the VM can be released.
        raised.exception.cold_child.wait(timeout=5)

    def test_stop_boundary_prevents_actual_dispatch(self):
        self.boundary.ensure.side_effect=RuntimeError('STOP')
        with self.assertRaisesRegex(RuntimeError,'STOP'):
            command(self.base,'stopped',[sys.executable,'-c','pass'],self.boundary)
        self.assertFalse((self.base/'cold_children/stopped/OWNER.json').exists())
