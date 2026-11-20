import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from .selection import restore, file_sha


class SelectionTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime')
        self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        self.raw=b'{"fixture":"exact original bytes, no regeneration"}\n'
        self.name='data/SELECTION_24_96.json'
        self.manifest=self.root/'manifest.json'
        self.manifest.write_text(json.dumps(dict(data=dict(selection_asset=self.name),assets=[
            dict(relative_path=self.name,size_bytes=len(self.raw),sha256=hashlib.sha256(self.raw).hexdigest())])))
    def archive(self,duplicate=False):
        p=self.root/'data.tar'
        with tarfile.open(p,'w') as tf:
            for _ in range(2 if duplicate else 1):
                m=tarfile.TarInfo(self.name);m.size=len(self.raw);tf.addfile(m,io.BytesIO(self.raw))
        return p,dict(bytes=p.stat().st_size,sha256=file_sha(p))
    def test_exact_bytes_and_no_overwrite(self):
        p,ref=self.archive();out=self.root/'out.json'
        restore(p,self.manifest,out,ref);self.assertEqual(out.read_bytes(),self.raw)
        with self.assertRaises(FileExistsError):restore(p,self.manifest,out,ref)
    def test_duplicate_member_rejected(self):
        p,ref=self.archive(True)
        with self.assertRaises(ValueError):restore(p,self.manifest,self.root/'out.json',ref)
        self.assertFalse((self.root/'out.json').exists())
    def test_wrong_archive_rejected(self):
        p,ref=self.archive();ref['sha256']='0'*64
        with self.assertRaises(ValueError):restore(p,self.manifest,self.root/'out.json',ref)
