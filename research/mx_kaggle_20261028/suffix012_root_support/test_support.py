"""Offline owner/source/one-save checks. No real SDK, credentials or network."""
from contextlib import nullcontext
import hashlib
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import support as s

OUT=s.ROOT/'reports/project_status_20261028/mx_suffix012_root_support'


class Request:
    def to_dict(self):return vars(self)


class Api:
    def __init__(self,ref,*,error=False):
        self.ref=ref;self.saves=[];self.error=error
    def kernels_list_with_response(self,**kwargs):
        return SimpleNamespace(kernels=[],next_page_token=None)
    def build_kaggle_client(self):
        return nullcontext(SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=self)))
    def save_kernel(self,request):
        self.saves.append(request)
        if self.error:raise TimeoutError('fake ambiguous send')
        return SimpleNamespace(to_dict=lambda:dict(kernelId=123,versionNumber=1,ref=self.ref))


class Tests(unittest.TestCase):
    def setUp(self):
        OUT.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=OUT);self.root=Path(self.temp.name)
        self.sdk=patch.object(s,'sdk_types',return_value=(Request,SimpleNamespace(SAVE_AND_RUN_ALL='SAVE_AND_RUN_ALL')))
        self.sdk.start()
    def tearDown(self):self.sdk.stop();self.temp.cleanup()
    def fixture(self):
        owner=s.prepare_owner(self.root/'owner','lotus30/mx-suffix012-fixture')
        cfg=s.read(owner/'SETTINGS.json');now=time.time()
        cfg.update(endpoint=cfg['kernel_ref']+'@'+cfg['nonce'],bootstrap_sha256='c'*64,
                   bootstrap_path='/kaggle/input/datasets/lotus30/mx-slot-fixture/access.json',
                   source_input_receipt=dict(ref='lotus30/mx-code-fixture',version=1,private=True,
                       full_byte_readback_verified=True,files={'vm_runner.py':dict(sha256='d'*64,bytes=1)}),
                   private_input_receipt=dict(ref='lotus30/mx-slot-fixture',version=1,private=True,
                       full_byte_readback_verified=True,expires_at_epoch=now+3600,
                       files={'access.json':dict(sha256='c'*64,bytes=1)}),
                   quota_receipt=dict(kernel_ref=cfg['kernel_ref'],time_quota_verified=True,
                                      observed_epoch=now,available_gpu_seconds=9001),
                   dispatch_deadline_epoch=now+60,not_after_epoch=now+9000)
        cfg['job_profile']['storage']=dict(max_output_bytes=10<<30,min_free_bytes=2<<30,checkpoint_reserve_bytes=1<<30)
        cfg.update(s.build.catalog()[0])
        cfg['dataset_refs']=s.build.catalog()[1]+['lotus30/mx-code-fixture/1','lotus30/mx-slot-fixture/1']
        base=self.root/'frozen';base.mkdir();s.write(base/'CONFIG.json',cfg)
        # CRLF source must survive request construction byte for byte on Windows.
        (base/'notebook.ipynb').write_bytes(b'{\r\n "cells": []\r\n}\r\n')
        s.write(base/'FROZEN.json',dict(config_sha256=s.sha(base/'CONFIG.json'),
            notebook_sha256=s.sha(base/'notebook.ipynb'),kernel_ref=cfg['kernel_ref'],automatic_replay=False))
        return base,owner,cfg
    def replace_cfg(self,base,cfg):
        (base/'CONFIG.json').unlink();s.write(base/'CONFIG.json',cfg)
        f=s.read(base/'FROZEN.json');f['config_sha256']=s.sha(base/'CONFIG.json')
        (base/'FROZEN.json').unlink();s.write(base/'FROZEN.json',f)
    def fake_submission(self,base,cfg,*,error=False):
        api=Api(cfg['kernel_ref'],error=error)
        with patch('research.b1_remaining_kaggle_20261025.dataset_transport.metadata',return_value=dict(private=True,version=1)),\
             patch('research.b1_remaining_kaggle_20261025.reference_dispatch.single_save_transport',side_effect=lambda _:nullcontext()):
            s.submit(base,api)
        return api

    def test_owner_registration_counts_compatible_and_no_grant_created(self):
        from research.mx_formal_archive_20261024 import access_producer as producer
        owner=s.prepare_owner(self.root/'owner','lotus30/mx-suffix012-fixture')
        p=s.read(owner/'PREPARED.json');r=s.read(owner/'REGISTRATION.json');h=s.read(owner/'HOST_TEMPLATE.json')
        self.assertTrue(producer.validate_registration(r)['ready'])
        self.assertEqual((0,18,500,6),(p['scientific_updates'],p['scientific_episodes'],p['inherited_updates'],p['inherited_episodes']))
        self.assertEqual(dict(success=4,failure=2),p['inherited_episode_outcomes'])
        self.assertIsNone(p['actual009_elapsed_s']);self.assertEqual(5287.942817069,p['inherited_elapsed_upper_s'])
        self.assertEqual(s.sha(owner/'HOST_TEMPLATE.json'),p['host_template_sha256'])
        self.assertEqual(s.sha(owner/'REGISTRATION.json'),p['registration_sha256'])
        self.assertFalse(Path(h['host_private']).exists());self.assertFalse(Path(h['guard_active_path']).exists())
        self.assertIn('/mx/suffix012/',p['logical_base'])
        with self.assertRaises(FileExistsError):s.prepare_owner(owner,p['kernel_ref'])

    def test_exact_sdk_request_and_crlf_bytes(self):
        base,owner,cfg=self.fixture();request,_,f=s.build_request(base)
        self.assertEqual(9000,request.session_timeout_seconds);self.assertEqual('NvidiaTeslaT4',request.machine_shape)
        self.assertEqual(cfg['kernel_ref'],request.slug);self.assertEqual(cfg['kernel_ref'].split('/')[1],request.new_title)
        self.assertEqual(cfg['dataset_refs'],request.dataset_data_sources)
        self.assertEqual(f['notebook_sha256'],hashlib.sha256(request.text.encode('utf8')).hexdigest())
        self.assertFalse((base/'lifecycle').exists())

    def test_original_acl_route_accepts_new_owner_and_rejects_old_outside_root(self):
        from research.act_time_mix_20261021.formal_v1 import private_acl
        owner=s.prepare_owner(self.root/'owner','lotus30/mx-suffix012-fixture')
        host=s.read(owner/'HOST_TEMPLATE.json')
        class RouteAccepted(Exception):pass
        # Run exact's real lexical root check; stop at its first metadata read.
        # No private directory, subprocess, ACL or credential operation occurs.
        with patch.object(Path,'lstat',side_effect=RouteAccepted),\
             patch.object(private_acl.subprocess,'run') as process:
            for path in (Path(host['host_private']).parent,Path(host['guard_active_path']).parent):
                with self.assertRaises(RouteAccepted):private_acl.exact(path,create=True)
            with self.assertRaises(ValueError):
                private_acl.exact(s.ROOT/'.runtime/mx_suffix012_20261028/private/old-fixture',create=True)
            process.assert_not_called()

    def test_stale_quota_deadline_dataset_drift_and_source_drift_rejected(self):
        base,owner,cfg=self.fixture();original=s.read(base/'CONFIG.json')
        for key in ('stale','deadline','dataset'):
            cfg=s.read(base/'CONFIG.json')
            cfg['quota_receipt']['observed_epoch']=time.time()-301 if key=='stale' else time.time()
            cfg['dispatch_deadline_epoch']=time.time()-1 if key=='deadline' else time.time()+60
            cfg['dataset_refs']=list(original['dataset_refs'])
            if key=='dataset':cfg['dataset_refs'][0]='lotus30/foreign/1'
            self.replace_cfg(base,cfg)
            with self.assertRaises((ValueError,TimeoutError)):s.build_request(base)
        self.replace_cfg(base,original);(base/'notebook.ipynb').write_bytes(b'changed')
        with self.assertRaises(ValueError):s.build_request(base)

    def test_inventory_existing_none_and_repeated_cursor_rejected(self):
        api=Api('lotus30/mx-suffix012-fixture');ref=api.ref
        for rows,cursor in (([SimpleNamespace(ref='/code/'+ref)],None),([], 'repeat')):
            with patch.object(api,'kernels_list_with_response',return_value=SimpleNamespace(kernels=rows,next_page_token=cursor)):
                with self.assertRaises(ValueError):s.target_absent(api,ref)
        with patch.object(api,'kernels_list_with_response',return_value=None):
            with self.assertRaises(ValueError):s.target_absent(api,ref)

    def test_one_save_original_lifecycle_and_observer_binding(self):
        base,owner,cfg=self.fixture();api=self.fake_submission(base,cfg)
        self.assertEqual(1,len(api.saves));self.assertTrue((base/'lifecycle/SAVE_ATTEMPT.json').is_file())
        self.assertEqual('SUBMITTED_UNVERIFIED',s.read(base/'lifecycle/STATE.json')['status'])
        self.assertEqual(9000,s.read(base/'lifecycle/INTENT.json')['budget_seconds'])
        with self.assertRaises(FileExistsError):s.submit(base,api)
        self.assertEqual(1,len(api.saves))
        argv=s.observer_argv(base,owner,self.root/'observer','sdk-python','host-python')
        self.assertEqual(['host-python','-B','-m','research.mx_kaggle_20261026.private_exchange001.launch005.observer'],argv[:4])
        self.assertFalse((owner/'OBSERVER_CLAIM.json').exists())
        (base/'notebook.ipynb').write_bytes(b'drift')
        with self.assertRaises(ValueError):s.observer_argv(base,owner,self.root/'observer','sdk-python')

    def test_ambiguous_save_preserves_unknown_and_no_retry(self):
        base,owner,cfg=self.fixture();api=Api(cfg['kernel_ref'],error=True)
        with patch('research.b1_remaining_kaggle_20261025.dataset_transport.metadata',return_value=dict(private=True,version=1)),\
             patch('research.b1_remaining_kaggle_20261025.reference_dispatch.single_save_transport',side_effect=lambda _:nullcontext()):
            with self.assertRaises(TimeoutError):s.submit(base,api)
        self.assertEqual(1,len(api.saves))
        self.assertEqual('UNKNOWN_RECONCILE_NO_RETRY',s.read(base/'lifecycle/SAVE_ERROR.json')['status'])
        with self.assertRaises(FileExistsError):s.submit(base,api)
        self.assertEqual(1,len(api.saves))

    def test_dataset_mismatch_blocks_send_and_foreign_saved_ref_is_preserved(self):
        base,owner,cfg=self.fixture();api=Api('lotus30/foreign-canonical-fixture')
        with patch('research.b1_remaining_kaggle_20261025.dataset_transport.metadata',return_value=dict(private=False,version=1)):
            with self.assertRaises(ValueError):s.submit(base,api)
        self.assertFalse((base/'lifecycle').exists());self.assertEqual([],api.saves)
        with patch('research.b1_remaining_kaggle_20261025.dataset_transport.metadata',return_value=dict(private=True,version=1)),\
             patch('research.b1_remaining_kaggle_20261025.reference_dispatch.single_save_transport',side_effect=lambda _:nullcontext()):
            with self.assertRaisesRegex(ValueError,'foreign canonical'):s.submit(base,api)
        self.assertEqual(1,len(api.saves));self.assertEqual(api.ref,s.read(base/'lifecycle/SAVE_RESPONSE.json')['ref'])
        with self.assertRaises(FileExistsError):s.submit(base,api)


if __name__=='__main__':unittest.main()
