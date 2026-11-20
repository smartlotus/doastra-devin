import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from scripts.maintenance.b1_archive_cache import restore
from scripts.maintenance.verified_hardlink_dedup import ROOT,sha

class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.archive=self.root/'RESULTS.tar';self.out=self.root/'isolated'
        raw=self.root/'raw';raw.write_bytes(b'full optimizer rng and sampler state fixture'*200)
        with tarfile.open(self.archive,'w') as tar:tar.add(raw,arcname='result/state.pt')
        self.plan=dict(archive_sha256=sha(self.archive),archive_bytes=self.archive.stat().st_size,
                       member='result/state.pt',sha256=sha(raw),bytes=raw.stat().st_size,
                       paths=['export/state.pt','packet/state.pt','readback/state.pt','readback/download/state.pt'])
    def test_all_aliases_and_reentry(self):
        first=restore(self.root,self.archive,self.plan,self.out)
        second=restore(self.root,self.archive,self.plan,self.out)
        self.assertEqual(first['identity']['inode'],second['identity']['inode'])
        self.assertEqual(second['identity']['links'],4)
    def test_interrupted_publication_resumes(self):
        def fail(path):raise RuntimeError('injected after first link')
        with self.assertRaises(RuntimeError):restore(self.root,self.archive,self.plan,self.out,after_link=fail)
        value=restore(self.root,self.archive,self.plan,self.out)
        self.assertEqual(value['identity']['links'],4)
    def test_partial_extract_is_retained_and_refused(self):
        self.out.mkdir();(self.out/'INTENT.json').write_text(json.dumps(self.plan))
        (self.out/'member.partial').write_bytes(b'incomplete')
        with self.assertRaises(ValueError):restore(self.root,self.archive,self.plan,self.out)
        self.assertEqual((self.out/'member.partial').read_bytes(),b'incomplete')
        self.assertFalse((self.out/'export/state.pt').exists())
    def test_wrong_archive_and_wrong_generation(self):
        restore(self.root,self.archive,self.plan,self.out)
        wrong=dict(self.plan,bytes=self.plan['bytes']+1)
        with self.assertRaises(ValueError):restore(self.root,self.archive,wrong,self.out)
        self.archive.write_bytes(b'corrupt')
        with self.assertRaises(ValueError):restore(self.root,self.archive,self.plan,self.out)
    def test_unsafe_alias_and_collision(self):
        with self.assertRaises(ValueError):restore(self.root,self.archive,dict(self.plan,paths=['../escape']),self.out)
        p=self.out/'export/state.pt';p.parent.mkdir(parents=True);p.write_bytes(b'unowned')
        with self.assertRaises(ValueError):restore(self.root,self.archive,self.plan,self.out)
        self.assertEqual(p.read_bytes(),b'unowned')
    def test_duplicate_tar_member_refused(self):
        with tarfile.open(self.archive,'a') as tar:
            member=tarfile.TarInfo('result/state.pt');member.size=self.plan['bytes']
            tar.addfile(member,io.BytesIO(b'x'*member.size))
        self.plan.update(archive_sha256=sha(self.archive),archive_bytes=self.archive.stat().st_size)
        with self.assertRaises(ValueError):restore(self.root,self.archive,self.plan,self.out)
        self.assertFalse((self.out/'export/state.pt').exists())
    def test_member_hash_refused_before_publication(self):
        self.plan['sha256']='0'*64
        with self.assertRaises(ValueError):restore(self.root,self.archive,self.plan,self.out)
        self.assertTrue((self.out/'member.partial').exists())
        self.assertFalse((self.out/'export/state.pt').exists())

if __name__=='__main__':unittest.main()
