import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from preflight import verify_archive, sha

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('original_hardware', ROOT/'research/pi0_min_train_20261021/hardware_preflight.py')
hardware = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hardware)


class Checks(unittest.TestCase):
    def test_reject_t4_even_with_enough_aggregate_memory(self):
        manifest=json.loads((ROOT/'plans/pi0_min_train_20261021/HARDWARE_ADMISSION_PREFLIGHT_001.json').read_text())
        obs=dict(os='Linux',python='3.13',gpu_model='T4',gpu_memory_bytes=80*1024**3,
                 bf16=False,free_bytes=100*1024**3,ram_available_bytes=100*1024**3,
                 exclusive_conflict=False,fresh_access=True,exact_ticket=True)
        result=hardware.evaluate_observation(manifest,obs)
        self.assertFalse(result['admitted'])
        self.assertEqual({c['name'] for c in result['checks'] if c['status']=='FAIL'}, {'gpu:model','gpu:bf16'})

    def test_missing_observation_is_not_admission(self):
        self.assertFalse(hardware.evaluate_observation({},None)['admitted'])

    def test_duplicate_archive_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'reports/pi0_kaggle_20261026') as directory:
            path=Path(directory)/'fixture.tar'
            with tarfile.open(path,'w') as archive:
                for _ in range(2):
                    info=tarfile.TarInfo('one.py'); info.size=1
                    archive.addfile(info,io.BytesIO(b'x'))
            receipt=dict(bytes=path.stat().st_size,sha256=sha(path),members={'one.py':hashlib.sha256(b'x').hexdigest()})
            with self.assertRaisesRegex(ValueError,'duplicate'):
                verify_archive(path,receipt)

    def test_wrong_member_hash_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'reports/pi0_kaggle_20261026') as directory:
            path=Path(directory)/'fixture.tar'
            with tarfile.open(path,'w') as archive:
                info=tarfile.TarInfo('one.py'); info.size=1
                archive.addfile(info,io.BytesIO(b'x'))
            receipt=dict(bytes=path.stat().st_size,sha256=sha(path),members={'one.py':'0'*64})
            with self.assertRaisesRegex(ValueError,'member mismatch'):
                verify_archive(path,receipt)


if __name__=='__main__': unittest.main()
