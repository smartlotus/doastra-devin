import json,shutil,tempfile,time,unittest
from unittest.mock import patch
from pathlib import Path
from . import launch as m

class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.root=m.ROOT/'reports/act_eval_suffix_kaggle_20261026/prospective_mainline002_launch/fixtures';self.root.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=self.root);self.base=Path(self.tmp.name)/'packet'
        m.prepare(self.base,'lotus30/fixture-mainline-only')
        self.ignore_patch=patch.object(m,'require_private_ignores',return_value=None);self.ignore_patch.start()
        self.addCleanup(self.ignore_patch.stop)
    def tearDown(self):self.tmp.cleanup()
    def grant(self):
        p=Path(self.tmp.name)/'fake_grant.json';m.save(p,dict(access_token='FIXTURE_ONLY_NOT_A_CREDENTIAL',expires_at_epoch=time.time()+3500,scopes=['fixture']))
        m.stage_grant(self.base,p)
    def test_unallocated_and_unverified_cannot_freeze(self):
        self.assertIs(m.read(self.base/'PLAN.json')['provider_verified'],False)
        q=Path(self.tmp.name)/'chosen.json';m.save(q,dict(provider_verified=False,chosen_cap_seconds=14400))
        with self.assertRaises(ValueError):m.freeze(self.base,q)
    def test_no_master_and_no_second_grant(self):
        p=Path(self.tmp.name)/'fake_master.json';m.save(p,dict(access_token='FIXTURE',refresh_token='NOT_REAL',expires_at_epoch=time.time()+3500,scopes=[]))
        with self.assertRaises(ValueError):m.stage_grant(self.base,p)
        self.grant()
        self.assertEqual({x.name for x in m.grant_folder(self.base).iterdir()},{'access.json','dataset-metadata.json'})
        self.assertTrue(list((self.base/'grant').glob('acl_*.txt')))
        with self.assertRaises(FileExistsError):m.stage_grant(self.base,p)
    def test_publish_intent_is_not_replayed(self):
        class Api:
            count=0
            def with_retry(self,*a,**kw):raise AssertionError('unused stub')
            def dataset_create_new(self,*a,**kw):
                self.count+=1;raise TimeoutError('fixture lost response')
        api=Api()
        with self.assertRaises(TimeoutError):m.publish_one(self.base,'input',api)
        self.assertEqual(m.publish_one(self.base,'input',api)['status'],'EXISTING_INTENT_RECONCILE_ONLY');self.assertEqual(api.count,1)
    def test_sdk_request_private_gpu_exact_budget_and_no_grant_body(self):
        self.grant()
        for role in ('input','grant'):
            op=self.base/(role+'_publish');(op/'readback').mkdir(parents=True)
            folder=m.grant_folder(self.base) if role=='grant' else self.base/role
            files={p.name:m.file_row(p) for p in folder.iterdir() if p.name!='dataset-metadata.json'}
            for name in files:
                import os
                os.link(folder/name,op/'readback'/name)
            m.save(op/'READBACK.json',dict(status='PRIVATE_VERSION1_FULL_BYTES_VERIFIED',ref=m.role_ref(self.base,role)+'/1',files=files))
        q=Path(self.tmp.name)/'fake_quota.json';m.save(q,dict(status='ACT_MAINLINE002_TIME_QUOTA_VERIFIED_ADMISSION_PENDING',provider_verified=False,
            time_quota_verified=True,provider_admission='PROVIDER_ADMISSION_PENDING',chosen_cap_seconds=14400,
            quota_seconds=dict(total_time_allowed=108000,time_used=12000,time_reserved=0),observed_epoch=time.time(),fixture=True))
        m.freeze(self.base,q);req=m.request(self.base);raw=req.to_dict()
        self.assertTrue(req.is_private);self.assertTrue(req.enable_gpu);self.assertTrue(req.enable_internet)
        self.assertFalse(req.enable_tpu);self.assertEqual(req.session_timeout_seconds,14400);self.assertEqual(req.machine_shape,'NvidiaTeslaT4')
        self.assertEqual(len(req.dataset_data_sources),4);self.assertNotIn('FIXTURE_ONLY_NOT_A_CREDENTIAL',req.text)
        notebook=json.loads(req.text)
        self.assertEqual(notebook['metadata']['kernelspec']['name'],'python3');self.assertEqual(notebook['metadata']['language_info']['name'],'python')
        self.assertTrue(all(c['id'] for c in notebook['cells']))
        try:import nbformat
        except ImportError:pass
        else:nbformat.validate(nbformat.from_dict(notebook))
        for c in json.loads(req.text)['cells']:compile(''.join(c['source']),'notebook','exec')
        with self.assertRaises(FileExistsError):m.freeze(self.base,q)
    def test_time_quota_does_not_invent_slot(self):
        from types import SimpleNamespace
        from datetime import timedelta
        from contextlib import contextmanager
        class Api:
            @contextmanager
            def build_kaggle_client(self):
                q=SimpleNamespace(time_used=timedelta(seconds=12000),time_reserved=timedelta(),total_time_allowed=timedelta(seconds=108000))
                yield SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(get_accelerator_quota_statistics=lambda:SimpleNamespace(gpu_quota=q))))
        result=m.quota(Api(),Path(self.tmp.name)/'quota.json')
        self.assertIs(result['provider_verified'],False);self.assertIs(result['allocated'],False)
        self.assertEqual(result['provider_admission'],'PROVIDER_ADMISSION_PENDING')
        self.assertEqual(result['concurrent_slot'],'UNKNOWN_PROVIDER_DECIDES')
    def test_tar_bin_preserves_original_bytes_and_new_identity(self):
        p=m.read(self.base/'PLAN.json');draft=m.read(self.base/'PAYLOAD_DRAFT.json')
        self.assertEqual(m.sha(self.base/'input/SOURCE_PACKET.tar.bin'),m.old.PACKET_SHA)
        self.assertFalse((self.base/'input/SOURCE_PACKET.tar').exists())
        self.assertEqual(draft['input_ref'],'lotus30/fixture-mainline-only-input004/1')
        self.assertEqual(set(p['input_files']),{'SOURCE_PACKET.tar.bin','bootstrap.py'})

if __name__=='__main__':unittest.main()
