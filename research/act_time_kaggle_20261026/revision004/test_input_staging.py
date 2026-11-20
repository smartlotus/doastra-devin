"""Isolated synthetic-token tests; never authenticate or call a provider."""
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid
import zipfile

from research.act_time_kaggle_20261026.revision004 import input_staging as s
from research.act_time_20261021.formal_access import SCOPES


class FakeAPI:
    MAX_UPLOAD_RESUME_ATTEMPTS = 10
    def __init__(self): self.calls=0; self.downloads=0; self.raw=b''; self.zipped=False; self.fail=False
    def with_retry(self, func, **kwargs): return func
    def dataset_list_with_response(self, **kwargs): return SimpleNamespace(datasets=[],next_page_token=None)
    def dataset_create_new(self, folder, **kwargs):
        self.calls+=1
        assert self.MAX_UPLOAD_RESUME_ATTEMPTS==1
        assert kwargs==dict(public=False,quiet=True,convert_to_csv=False,dir_mode='skip')
        assert len(list(Path(folder).iterdir()))==2
        if self.fail: raise RuntimeError('SYNTHETIC_SECRET_NEVER_PRINT')
    def dataset_download_file(self, ref, name, path, **kwargs):
        self.downloads+=1
        if self.zipped:
            with zipfile.ZipFile(Path(path)/(name+'.zip'),'w') as z: z.writestr(name,self.raw)
        else: (Path(path)/name).write_bytes(self.raw)


class StagingTests(unittest.TestCase):
    def setUp(self):
        self.root=s.host.ROOT/'reports/act_time_kaggle_20261026/revision004/offline_staging'/uuid.uuid4().hex
        self.root.mkdir(parents=True)
        self.addCleanup(patch.stopall)
        patch.object(s,'STATE',self.root/'state').start()
        patch.object(s,'protect',return_value=dict(verified=True)).start()
        self.api=FakeAPI()
        self.grant=self.root/'original'/'access.json'; self.grant.parent.mkdir()
        self.grant.write_text(json.dumps(dict(access_token='SYNTHETIC_ONLY',expires_at_epoch=time.time()+3600,scopes=sorted(SCOPES))))
    def create(self,kind='private'):
        return s.create_once(self.api,kind,self.root/(kind+'stage'),self.root/(kind+'read'),self.root/(kind+'temp'),self.grant)
    def read(self,kind='private'):
        intent=s.read(s.STATE/kind/'INTENT.json')
        self.api.raw=(Path(intent['staging'])/'upload'/s.TARGETS[kind][1]).read_bytes()
        with patch.object(s,'metadata',return_value=dict(private=True,version=1)), patch.object(s,'indexed_files',return_value={s.TARGETS[kind][1]:len(self.api.raw)}):
            return s.readback(self.api,kind)
    def test_original_packet_check(self):
        self.assertEqual(s.host.check(s.host.BASE)['source_sha256'],s.SOURCE_SHA)
    def test_one_create_global_claim_even_different_folders(self):
        self.create()
        with self.assertRaises(FileExistsError):
            s.create_once(self.api,'private',self.root/'otherstage',self.root/'otherread',self.root/'othertemp',self.grant)
        self.assertEqual(self.api.calls,1)
    def test_ambiguous_create_never_replayed(self):
        self.api.fail=True
        with self.assertRaises(RuntimeError): self.create()
        with self.assertRaises(FileExistsError): self.create()
        self.assertNotIn('SYNTHETIC_SECRET', (s.STATE/'private'/'UNKNOWN.json').read_text())
        self.assertEqual(self.api.calls,1)
        self.assertEqual(self.api.MAX_UPLOAD_RESUME_ATTEMPTS,10)
    def test_master_and_expired_rejected_before_provider(self):
        self.grant.write_text(json.dumps(dict(refresh_token='MASTER_SYNTHETIC')))
        with self.assertRaises(ValueError): self.create()
        self.assertEqual(self.api.calls,0)
        self.grant.write_text(json.dumps(dict(access_token='SYNTHETIC',expires_at_epoch=time.time()+10,scopes=sorted(SCOPES))))
        with self.assertRaises(ValueError): self.create()
    def test_exact_upload_members(self):
        self.create(); folder=self.root/'privatestage/upload'
        (folder/'extra').write_text('not allowed')
        with self.assertRaises(ValueError): s.validate_upload(folder,'private',s.file_sha(self.grant))
    def test_pending_index_no_download(self):
        self.create()
        with patch.object(s,'metadata',return_value=dict(private=True,version=1)),patch.object(s,'indexed_files',return_value={}):
            self.assertEqual(s.readback(self.api,'private')['status'],'INDEX_PENDING_NO_RESTAGE')
        self.assertEqual(self.api.downloads,0); self.assertEqual(self.api.calls,1)
    def test_both_actual_fixture_readbacks_admission(self):
        self.create('source'); self.read('source')
        self.create(); self.api.zipped=True
        result=self.read()
        receipt=s.read(result['admission'])
        self.assertEqual(receipt['schema'],'acttime.cpu004.private-input-readback.v1')
        self.assertEqual(set(receipt['datasets']),set(v[0] for v in s.TARGETS.values()))
        self.assertNotIn('SYNTHETIC_ONLY',json.dumps(receipt))
    def test_corrupt_bytes_and_public_rejected(self):
        self.create()
        n=self.grant.stat().st_size; self.api.raw=b'x'*n
        with patch.object(s,'metadata',return_value=dict(private=True,version=1)),patch.object(s,'indexed_files',return_value={'access.json':n}):
            with self.assertRaises(ValueError): s.readback(self.api,'private')
        with patch.object(s,'metadata',return_value=dict(private=False,version=1)):
            with self.assertRaises(ValueError): s.readback(self.api,'private')
    def test_overlapping_locations_rejected(self):
        with self.assertRaises(ValueError): s.create_once(self.api,'private',self.root/'a',self.root/'a/b',self.root/'c',self.grant)
        self.assertEqual(self.api.calls,0)


if __name__=='__main__': unittest.main()
