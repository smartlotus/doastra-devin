"""A user pause blocks the existing admissions and respects foreign STOP owners."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / 'research/ab_a_next'))
import continuation_control as control
import operate_cloud_audit as cpu
import operate_native_qualification as native
import operate_native_qualification_003 as native003


class ContinuationControlTests(unittest.TestCase):
    def test_pause_blocks_existing_cpu_and_native_admissions_until_explicit_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scope = root / 'reports/ab_a_next'
            with patch.object(control, 'SCOPE', scope):
                first = control.pause()
                original = (scope / 'STOP').read_bytes()
                self.assertEqual(first['status'], 'PAUSED')
                self.assertEqual(control.pause()['paused_utc'], first['paused_utc'])
                self.assertEqual((scope / 'STOP').read_bytes(), original)
                for module in (cpu, native, native003):
                    with self.subTest(module=module.__name__), patch.object(module, 'TASK', root), \
                            patch.object(module, 'PROJECT', root / 'project'), patch.object(module, 'FOLDER', root / 'run'):
                        with self.assertRaisesRegex(RuntimeError, 'STOP'):
                            module.guard()
                self.assertEqual(control.resume()['status'], 'CONTINUATION_OPEN')
                self.assertFalse((scope / 'STOP').exists())
                self.assertEqual(control.resume()['status'], 'CONTINUATION_OPEN')

    def test_foreign_stop_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            scope = Path(temporary)
            marker = scope / 'STOP'
            marker.write_bytes(b'existing user control\n')
            with patch.object(control, 'SCOPE', scope):
                self.assertEqual(control.pause()['status'], 'PAUSED')
                with self.assertRaises(ValueError):
                    control.resume()
            self.assertEqual(marker.read_bytes(), b'existing user control\n')


if __name__ == '__main__':
    unittest.main()
