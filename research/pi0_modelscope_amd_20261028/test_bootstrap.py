import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock,patch

spec=importlib.util.spec_from_file_location('bootstrap',Path(__file__).with_name('bootstrap.py'))
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)

class BootstrapTests(unittest.TestCase):
    def test_network_failure_does_not_run_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);config=root/'network.json'
            config.write_text(json.dumps([dict(name='x',url='https://example.test/x',kind='artifact',expected_size=100)]))
            argv=['bootstrap','--bundle-root',str(root),'--run',str(root/'run'),'--network-config',str(config)]
            disk = type('Disk', (), {'free': 10**15})()
            with patch.object(b.sys,'argv',argv),patch.object(b.sys,'platform','linux'),patch.object(b.shutil,'disk_usage',return_value=disk),patch.object(b,'_run',return_value={'returncode':2}) as command:
                self.assertEqual(b.main(),2)
                self.assertEqual(command.call_count,1)
            state=json.loads((root/'run/BOOTSTRAP.json').read_text())
            self.assertEqual(state['status'],'BLOCKED_BEFORE_PREFLIGHT')
            with patch.object(b.sys,'argv',argv),patch.object(b.sys,'platform','linux'),patch.object(b,'_run') as command:
                with self.assertRaises(FileExistsError):b.main()
                command.assert_not_called()
    def test_linux_outer_timeout_kills_its_group(self):
        process=MagicMock(pid=42,returncode=-9)
        process.wait.side_effect=[subprocess.TimeoutExpired('probe',1),-9]
        with tempfile.TemporaryDirectory() as tmp,patch.object(b.subprocess,'Popen',return_value=process),patch.object(b.sys,'platform','linux'),patch.object(b.os,'killpg',create=True) as kill,patch.object(b.signal,'SIGKILL',9,create=True):
            result=b._run(['probe'],Path(tmp),Path(tmp)/'log',1)
            self.assertTrue(result['timeout']);kill.assert_called_once_with(42,9)
    def test_nonlinux_rejected_before_run_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            argv=['bootstrap','--run',str(root/'run'),'--network-config',str(root/'missing.json')]
            with patch.object(b.sys,'argv',argv),patch.object(b.sys,'platform','win32'):
                with self.assertRaises(RuntimeError):b.main()
            self.assertFalse((root/'run').exists())

if __name__=='__main__':unittest.main()
