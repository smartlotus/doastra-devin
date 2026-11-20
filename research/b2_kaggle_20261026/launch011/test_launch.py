"""Small synthetic SDK callbacks only; no credentials or actual publication."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import prepare
import root_actions

class Tests(unittest.TestCase):
    def fixture(self):
        p=Path(tempfile.mkdtemp(prefix='synthetic_',dir=prepare.OUT));(p/'SYNTHETIC_ONLY').write_text('No provider or credentials')
        (p/'input').mkdir();(p/'input/f.txt').write_text('fake');(p/'notebook.ipynb').write_text('{}')
        prepare.save(p/'input/dataset-metadata.json',dict(id='lotus30/synthetic',isPrivate=True))
        v=dict(staged=True,bootstrap_bound=True,dataset_ref='lotus30/synthetic/1',notebook_ref='lotus30/synthetic',
            files={'f.txt':{'bytes':4,'sha256':prepare.sha(p/'input/f.txt')}},metadata_sha256=prepare.sha(p/'input/dataset-metadata.json'),notebook_sha256=prepare.sha(p/'notebook.ipynb'))
        prepare.save(p/'STAGING.json',v);return p,v
    def test_real_draft_is_unadmitted_and_all_18_libraries_bound(self):
        p=prepare.OUT/'draft001';v=prepare.read(p/'STAGING.json');i=prepare.read(p/'INTENT.json');m=prepare.read(p/'MOUNTS.json')
        self.assertEqual(len(i['launch_config']['libraries']),18);self.assertIsNone(m['bootstrap_sha256'])
        self.assertEqual(i['nonce'],'4403c1e5e3ef42578eac2295ffc5ea02')
        self.assertEqual(v['logical_bytes'],252389256)
        with self.assertRaises(ValueError):root_actions.check(p)
    def test_original_create_once_adapter_no_replay(self):
        p,v=self.fixture();calls=[];e=root_actions.engine(p)
        api=SimpleNamespace(dataset_list_with_response=lambda **kw:SimpleNamespace(datasets=[],next_page_token=None),
            with_retry=lambda f,*a,**kw:f(),dataset_create_new=lambda *a,**kw:(calls.append((a,kw)) or SimpleNamespace(to_dict=lambda:{'synthetic':True})))
        result=e.create_once(api);self.assertEqual(result['status'],'CREATE_RETURNED_REQUIRES_READBACK')
        self.assertEqual(len(calls),1);self.assertFalse(calls[0][1]['public'])
        with self.assertRaises(FileExistsError):e.create_once(api)
    def test_original_capacity_guard_precedes_download(self):
        from unittest.mock import patch
        p,v=self.fixture();(p/'upload').mkdir();prepare.save(p/'upload/INTENT.json',dict(ref='lotus30/synthetic'))
        e=root_actions.engine(p);e.metadata=lambda *a:dict(private=True,version=1);e.indexed_files=lambda *a:{'f.txt':4}
        with patch.object(e.shutil,'disk_usage',return_value=SimpleNamespace(free=0)):
            with self.assertRaises(OSError):e.input_readback(object())
        self.assertFalse((p/'upload/readback').exists())
    def test_original_readback_success_schema_compatible(self):
        from unittest.mock import patch
        p,v=self.fixture();(p/'upload').mkdir();prepare.save(p/'upload/INTENT.json',dict(ref='lotus30/synthetic'))
        e=root_actions.engine(p);e.metadata=lambda *a:dict(private=True,version=1);e.indexed_files=lambda *a:{'f.txt':4}
        calls=[]
        def download(ref,name,**kw):
            calls.append((ref,name));(Path(kw['path'])/name).write_bytes(b'fake')
        api=SimpleNamespace(dataset_download_file=download)
        with patch.object(e.shutil,'disk_usage',return_value=SimpleNamespace(free=8*1024**3)):
            result=e.input_readback(api)
        self.assertEqual(calls,[('lotus30/synthetic/1','f.txt')])
        self.assertEqual(result['files'],v['files'])
        self.assertEqual(result['status'],'PRIVATE_VERSION1_FULL_BYTES_VERIFIED')
        self.assertEqual(result['staging_sha256'],prepare.sha(p/'STAGING.json'))
        self.assertEqual(result,prepare.read(p/'upload/READBACK.json'))

if __name__=='__main__':unittest.main(verbosity=2)
