"""The actually installed lock controls dependency selection,not wheel presence."""
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

from research.ab_a_next import frozen_rng_cpu as audit


def wheel(version):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        z.writestr('gymnasium-'+version+'.dist-info/METADATA','Name: gymnasium\nVersion: '+version+'\n')
        z.writestr('gymnasium/core.py','CORE-'+version);z.writestr('gymnasium/utils/seeding.py','SEED-'+version)
    return stream.getvalue()


class FrozenRngTests(unittest.TestCase):
    def test_unused_overlay_wheel_does_not_override_training_lock(self):
        original=wheel('1.0');overlay={'gymnasium-2.0.whl':wheel('2.0')}
        body,version,_,origin=audit.choose_wheel('gymnasium',original,b'gymnasium==1.0\n',overlay,b'other==1.0\n')
        self.assertEqual((body,version,origin),(original,'1.0','training'))

    def test_overlay_lock_requires_matching_verified_wheel(self):
        original=wheel('1.0');overlay={'gymnasium-2.0.whl':wheel('2.0')}
        _,version,_,origin=audit.choose_wheel('gymnasium',original,b'gymnasium==1.0\n',overlay,b'gymnasium==2.0 \\\n --hash=sha256:test\n')
        self.assertEqual((version,origin),('2.0','native_override'))
        with self.assertRaises(ValueError):audit.choose_wheel('gymnasium',original,b'gymnasium==1.0\n',overlay,b'gymnasium==3.0\n')
        with self.assertRaises(ValueError):audit.lock_version(b'numpy==1.0\nnumpy==2.0\n','numpy')

    def test_wheel_extraction_rejects_escape_and_symlink(self):
        for name,mode in (('../escape',0),('numpy/link',0o120777)):
            stream=io.BytesIO()
            with zipfile.ZipFile(stream,'w') as z:
                entry=zipfile.ZipInfo(name);entry.external_attr=mode<<16;z.writestr(entry,'data')
            with tempfile.TemporaryDirectory() as temp:
                with self.assertRaises(ValueError):audit.unpack_numpy(stream.getvalue(),Path(temp))
                self.assertEqual(list(Path(temp).iterdir()),[])


if __name__=='__main__':unittest.main()
