import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import worker

class CloudTests(unittest.TestCase):
    def test_default_config_refuses_execution(self):
        c=json.loads((worker.BUNDLE/'CONFIG.template.json').read_text())
        with self.assertRaises(ValueError):worker.config_shape(c)

    def test_complete_binding_shape_and_missing_library(self):
        c=dict(cpu_only=True,execute=True,python_root='/kaggle/input/root',environment_tar='/kaggle/input/archive',output='/kaggle/working/test',external_library_paths={k:'/kaggle/input/'+Path(k).name for k in worker.ASSETS['libraries'] if not k.startswith('/content/')})
        worker.config_shape(c)
        c['external_library_paths'].pop(next(iter(c['external_library_paths'])))
        with self.assertRaises(ValueError):worker.config_shape(c)

    def test_actual_byte_mismatch_fails(self):
        with tempfile.TemporaryDirectory(dir=worker.BUNDLE) as tmp:
            p=Path(tmp)/'asset';p.write_bytes(b'old')
            row=dict(bytes=3,sha256=hashlib.sha256(b'old').hexdigest())
            worker.verify(p,row);p.write_bytes(b'new')
            with self.assertRaises(ValueError):worker.verify(p,row)

    def test_no_local_mount_or_capacity_relaxation(self):
        with self.assertRaises(ValueError):worker.mounted('/tmp/not-kaggle')
        self.assertEqual(worker.restore.THRESHOLD,5406093137)
        self.assertLess(worker.SETUP_SECONDS+worker.RESTORE_SECONDS,worker.TOTAL_SECONDS)

if __name__=='__main__':unittest.main()
