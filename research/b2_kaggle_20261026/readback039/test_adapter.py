import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from research.b2_kaggle_20261026.readback039 import adapter as a


def stalled(pipe, operation, payload):
    time.sleep(30)


class Recovery(unittest.TestCase):
    def fixture(self, root):
        base = root/'base'; (base/'upload/readback').mkdir(parents=True)
        files = {f'file{i}': dict(bytes=3, sha256=hashlib.sha256(b'abc').hexdigest()) for i in range(34)}
        value = dict(dataset_ref=a.REF, files=files)
        a.write(base/'STAGING.json', value)
        a.write(base/'upload/INTENT.json', dict(ref=a.REF.rsplit('/', 1)[0]))
        d = base/'upload/readback/00'; d.mkdir(); (d/'file0').write_bytes(b'abc')
        return base, value

    def test_resume_skips_verified_and_publishes_original_schema(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); base,v=self.fixture(root); calls=[]
            def provider(op, payload, timeout):
                calls.append((op,payload))
                if op=='metadata': return dict(private=True,version=1)
                if op=='index': return {n:r['bytes'] for n,r in v['files'].items()}
                name,dest=payload; (Path(dest)/name).write_bytes(b'abc')
            with patch.object(a,'OUT',root):
                receipt=a.continue_readback(root/'attempt',base=base,check=lambda _:v,provider=provider,floor=0)
            self.assertEqual(len([c for c in calls if c[0]=='download']),33)
            self.assertEqual(a.read(base/'upload/READBACK.json'),receipt)
            self.assertEqual(set(receipt),{'status','ref','files','staging_sha256'})
            self.assertEqual((base/'upload/readback/00/file0').read_bytes(),b'abc')

    def test_failure_retains_old_and_no_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); base,v=self.fixture(root)
            def provider(op,payload,timeout):
                if op=='metadata': return dict(private=True,version=1)
                if op=='index': return {n:r['bytes'] for n,r in v['files'].items()}
                raise TimeoutError()
            with patch.object(a,'OUT',root), self.assertRaises(TimeoutError):
                a.continue_readback(root/'attempt',base=base,check=lambda _:v,provider=provider,floor=0)
            self.assertFalse((base/'upload/READBACK.json').exists())
            self.assertTrue((root/'attempt/ERROR.json').exists())
            self.assertEqual((base/'upload/readback/00/file0').read_bytes(),b'abc')

    def test_wrong_index_fails_before_download(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); base,v=self.fixture(root)
            def provider(op,payload,timeout):
                return dict(private=True,version=1) if op=='metadata' else {}
            with patch.object(a,'OUT',root), self.assertRaises(ValueError):
                a.continue_readback(root/'attempt',base=base,check=lambda _:v,provider=provider,floor=0)
            self.assertFalse((base/'upload/READBACK.json').exists())

    def test_process_deadline_real_local_child(self):
        started=time.monotonic()
        with self.assertRaises(TimeoutError): a.bounded('test',None,0.2,target=stalled)
        self.assertLess(time.monotonic()-started,10)

    def test_bad_hash_and_wrong_zip_rejected(self):
        import zipfile
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); row=dict(bytes=3,sha256=hashlib.sha256(b'abc').hexdigest())
            (p/'f').write_bytes(b'xyz'); self.assertFalse(a.valid(p/'f',row))
            with zipfile.ZipFile(p/'z.zip','w') as z:z.writestr('../escape',b'abc')
            with self.assertRaises(ValueError): a.extract(p,'z',row)

    def test_correct_zip_with_bad_bare_candidate_preserves_both(self):
        import zipfile
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); row=dict(bytes=3,sha256=hashlib.sha256(b'abc').hexdigest())
            (p/'f').write_bytes(b'x')
            with zipfile.ZipFile(p/'f.zip','w') as z:z.writestr('f',b'abc')
            envelope=(p/'f.zip').read_bytes()
            result=a.extract(p,'f',row)
            self.assertEqual(result,p/'extracted/f')
            self.assertTrue(a.valid(result,row))
            self.assertEqual((p/'f').read_bytes(),b'x')
            self.assertEqual((p/'f.zip').read_bytes(),envelope)

    def test_equal_bad_partial_cannot_be_timestamp_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'f').write_bytes(b'xyz')
            class SDK:
                def download_needed(self,*args,**kwargs): return False
                def dataset_download_file(self,ref,name,**kwargs):
                    self.kwargs=kwargs
                    if kwargs['force'] or self.download_needed(None,str(p/name)):
                        # Equal length is not resumable: SDK takes full response.
                        (p/name).write_bytes(b'abc')
            sdk=SDK()
            a.download(sdk,'f',str(p))
            self.assertEqual((p/'f').read_bytes(),b'abc')
            self.assertFalse(sdk.kwargs['force'])
            self.assertFalse(sdk.download_needed(None,None))

    def test_equal_corrupt_old_partial_not_copied(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); base,v=self.fixture(root)
            old=base/'upload/readback/01'; old.mkdir()
            (old/'file1').write_bytes(b'bad')
            (old/'file1.kaggle-partial').write_bytes(b'opaque fixture')
            def provider(op,payload,timeout):
                if op=='metadata': return dict(private=True,version=1)
                if op=='index': return {n:r['bytes'] for n,r in v['files'].items()}
                name,dest=payload
                if name=='file1': self.assertFalse((Path(dest)/name).exists())
                (Path(dest)/name).write_bytes(b'abc')
            with patch.object(a,'OUT',root):
                a.continue_readback(root/'attempt',base=base,check=lambda _:v,provider=provider,floor=0)
            self.assertEqual((old/'file1').read_bytes(),b'bad')
            self.assertEqual((old/'file1.kaggle-partial').read_bytes(),b'opaque fixture')


if __name__=='__main__': unittest.main()
