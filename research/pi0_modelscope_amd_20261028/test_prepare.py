import tempfile
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import prepare
from tensor_probe import require_hip


class Isolation(unittest.TestCase):
    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            with self.assertRaises(FileExistsError):
                prepare.fresh_run(tmp)

    def test_floor(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            with patch.object(prepare.shutil, 'disk_usage', return_value=type('D', (), {'free': 0})()):
                with self.assertRaises(OSError):
                    prepare.fresh_run(Path(tmp)/'run')

    def test_timeout_and_exclusive_logs(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            disk = type('Disk', (), {'free': 10**15})()
            with patch.object(prepare.shutil, 'disk_usage', return_value=disk):
                receipt = prepare.command([sys.executable, '-c', 'import time;time.sleep(10)'], tmp, 'child', .1)
            self.assertTrue(receipt['timeout'])
            self.assertNotEqual(receipt['returncode'], 0)
            with self.assertRaises(FileExistsError):
                prepare.command([sys.executable, '-c', 'pass'], tmp, 'child', 1)

    def test_gpu_rejection_without_import(self):
        for system, hip, available, count in [('Windows', '7', True, 1), ('Linux', None, True, 1), ('Linux', '7', False, 0)]:
            with self.assertRaises(RuntimeError):
                require_hip(system, hip, available, count)
        require_hip('Linux', '7', True, 1)


if __name__ == '__main__':
    unittest.main()
