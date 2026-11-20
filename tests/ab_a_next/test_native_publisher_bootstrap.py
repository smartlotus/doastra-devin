"""Isolated Python omits script cwd;explicit reviewed-path bootstrap restores it."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from research.ab_a_next.native_publisher_bootstrap import repaired_workflow


class PublisherBootstrapTests(unittest.TestCase):
    def test_isolated_cloud_worker_import_is_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'owned_dependency.py').write_text('VALUE=23\n')
            (root/'cloud_worker.py').write_text('import owned_dependency\nassert owned_dependency.VALUE==23\nprint("OWNED_IMPORT_PASS")\n')
            old=subprocess.run([sys.executable,'-I','-B','cloud_worker.py'],cwd=root,capture_output=True)
            self.assertNotEqual(old.returncode,0);self.assertIn(b'ModuleNotFoundError',old.stderr)
            code="import runpy,sys; from pathlib import Path; sys.path.insert(0,str(Path.cwd().resolve())); runpy.run_path('cloud_worker.py',run_name='__main__')"
            new=subprocess.run([sys.executable,'-I','-B','-c',code],cwd=root,capture_output=True)
            self.assertEqual(new.returncode,0,new.stderr.decode());self.assertEqual(new.stdout.strip(),b'OWNED_IMPORT_PASS')

    def test_workflow_changes_only_the_original_run_command(self):
        old=b'sparse-checkout: |\n  cloud_worker.py\nrun: python3 -I -B cloud_worker.py\n'
        new=repaired_workflow(old);self.assertIn(b'sparse-checkout: |\n  cloud_worker.py',new)
        self.assertIn(b'sys.path.insert(0,str(Path.cwd().resolve()))',new)
        with self.assertRaises(ValueError):repaired_workflow(old+old)


if __name__=='__main__':unittest.main()
