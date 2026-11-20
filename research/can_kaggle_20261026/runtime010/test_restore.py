import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
import restore

class RestoreTests(unittest.TestCase):
    def test_original_capacity_boundary(self):
        self.assertEqual(restore.THRESHOLD,5406093137)
        self.assertFalse(restore.capacity(restore.THRESHOLD-1)['admitted'])
        self.assertTrue(restore.capacity(restore.THRESHOLD)['admitted'])

    def test_map_preserves_exact_identity_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory(dir=restore.BASE) as tmp:
            p=Path(tmp)/'library';p.write_bytes(b'exact')
            expected={'original':{'bytes':5,'sha256':hashlib.sha256(b'exact').hexdigest()}}
            row=dict(original_path='original',mapped_path=str(p),**expected['original'])
            self.assertEqual(restore.validate_map({'files':[row]},expected),{'original':str(p)})
            with self.assertRaises(ValueError):restore.validate_map({'files':[row,row]},expected)
            p.write_bytes(b'other')
            with self.assertRaises(ValueError):restore.validate_map({'files':[row]},expected)

    def test_archive_traversal_rejected(self):
        data=io.BytesIO()
        with tarfile.open(fileobj=data,mode='w') as tar:
            member=tarfile.TarInfo('../escape');member.size=1;tar.addfile(member,io.BytesIO(b'x'))
        data.seek(0)
        with tempfile.TemporaryDirectory(dir=restore.BASE) as tmp,tarfile.open(fileobj=data) as tar:
            with self.assertRaises(ValueError):restore.extract(tar,Path(tmp),lambda:None)

    def test_capacity_failure_prevents_first_payload_write(self):
        data=io.BytesIO()
        with tarfile.open(fileobj=data,mode='w') as tar:
            member=tarfile.TarInfo('payload');member.size=1;tar.addfile(member,io.BytesIO(b'x'))
        data.seek(0)
        def reject():raise OSError('capacity')
        with tempfile.TemporaryDirectory(dir=restore.BASE) as tmp,tarfile.open(fileobj=data) as tar:
            with self.assertRaises(OSError):restore.extract(tar,Path(tmp),reject)
            self.assertFalse((Path(tmp)/'payload').exists())

if __name__=='__main__':unittest.main()
