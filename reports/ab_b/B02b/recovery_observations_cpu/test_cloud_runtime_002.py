"""Bind unchanged parent fixtures to the002 cleanup runtime; no native work."""
from hashlib import sha256
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
original = HERE/'test_cloud_runtime.py'
text = original.read_text(encoding='utf-8')
before = "HERE/'cloud_runtime.py'"
assert text.count(before) == 1
text = text.replace(before, "HERE/'cloud_runtime_002.py'")
before = '        def worker(*args, **kwargs):\n'
after = before+'''            if 'shutil.rmtree' in repr(args):
                return None
'''
assert text.count(before) == 1
text = text.replace(before, after)
namespace = dict(__name__='runtime002_fixture', __file__=str(original))
exec(compile(text, 'original-parent-fixtures-bound-to002', 'exec'), namespace)


class CleanupRuntimeTests(namespace['CloudRuntimeTests']):
    def test_cleanup_is_separate_finalization_and_keeps_native_proofs(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir=HERE.parents[4], prefix='runtime002-cleanup-test-') as folder:
            result, work, _ = self.fixture(Path(folder))
            self.assertEqual(result['status'], 'COMPLETE')
            self.assertEqual(result['runtime_cleanup']['status'], 'REMOVED')
            self.assertTrue(result['runtime_cleanup']['disposable_runtime_only'])
            self.assertTrue((work/'RECOVERED_TEACHER_OBSERVATIONS/RECOVERY_RESULT.json').is_file())
            self.assertEqual(result['counts'], {'controls': 5})


if __name__ == '__main__':
    unittest.main(verbosity=2)
