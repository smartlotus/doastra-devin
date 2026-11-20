"""Actual Linux CPU deadlines and original supervised closure; no provider."""
import importlib.util
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest

from .deadline import until
from ..native_matrix001.process_tree import supervise


@unittest.skipUnless(sys.platform == 'linux', 'Actual Linux signal/procfs required')
class LinuxTests(unittest.TestCase):
    def test_alarm_and_original_nested_io_keep_strict_deadline(self):
        root = Path(__file__).resolve().parents[4]
        source = root / 'reports/branch1_fresh_final5_20261023/runtime/io_common.py'
        spec = importlib.util.spec_from_file_location('qualification_original_io', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        began = time.monotonic()
        with self.assertRaises(TimeoutError):
            with until(time.time() + .1):
                with module.bounded(10):
                    time.sleep(2)
        self.assertLess(time.monotonic() - began, 1)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)

    def test_original_noop_child_really_closes(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix='.linux-') as temp:
            base = Path(temp)
            code = supervise([sys.executable, '-B', '-c', 'pass'], base, 3,
                cwd=Path.cwd(), environment=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
                stop_files=[base / 'STOP'], grace_seconds=.3)
            from ..job_prepare004.entry_block import require_closed, read
            require_closed(base)
            end = read(base / 'supervised/EXIT.json')
            self.assertEqual(code, 0)
            self.assertTrue(end['owned_descendants_empty'])
            self.assertTrue(end['stdout_closed'])


if __name__ == '__main__':
    unittest.main()
