"""Private-file publication fixtures only; never loads a live Colab session."""
from pathlib import Path
import json
import tempfile
import time
import unittest

from extensions.can_r2.publish_construction_access import publish,REMOTE

ROOT=Path(__file__).resolve().parents[2]


class ConstructionAccessTests(unittest.TestCase):
    def source(self,folder):
        p=Path(folder)/'access.json';p.write_text(json.dumps(dict(access_token='fixture-not-real',expires_at_epoch=time.time()+3600,scopes=['https://www.googleapis.com/auth/drive.readonly','https://www.googleapis.com/auth/drive.file'])))
        return p

    def test_exact_endpoint_hash_readback_and_atomic_slot_before_admission(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            p=self.source(folder);files={}
            class Contents:
                def upload(self,local,remote):files[remote]=Path(local).read_bytes()
                def _request(self,method,path,params=None):return dict(format='text',content=files[path].decode())
            def atomic(code):
                self.assertIn('os.replace(p,q)',code)
                self.assertNotIn('fixture-not-real',code)
                files[REMOTE]=files.pop(REMOTE+'.candidate')
            result=publish(Contents(),atomic,p,'fixture-endpoint',time.time()+1800)
            self.assertEqual(result['endpoint'],'fixture-endpoint');self.assertTrue(result['verified_readback']);self.assertTrue(result['atomic_publication'])
            self.assertNotIn('fixture-not-real',json.dumps(result))

    def test_corrupted_candidate_never_publishes(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            p=self.source(folder)
            class Contents:
                def upload(self,*args):pass
                def _request(self,*args,**kwargs):return dict(format='text',content='corrupt')
            def never(code):raise AssertionError('Never publish an unverified candidate')
            with self.assertRaisesRegex(ValueError,'Candidate'):publish(Contents(),never,p,'fixture-endpoint',time.time()+1800)

    def test_refresh_secret_never_reaches_uploader(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            p=self.source(folder);value=json.loads(p.read_text());value['refresh_token']='must-stay-local';p.write_text(json.dumps(value))
            class Contents:
                def upload(self,*args):raise AssertionError('No master credentials may be uploaded')
            with self.assertRaisesRegex(ValueError,'Master'):publish(Contents(),lambda x:None,p,'fixture-endpoint',time.time()+1800)


if __name__=='__main__':unittest.main(verbosity=2)
