"""Explicit offline fixtures; no provider, real token, restore or native experiment."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch
from . import root_actions as root
from . import vm_runner
from .supervisor import supervise
REPORT=root.ROOT/'reports/can_kaggle_20261026/dispatch032'

class Tests(unittest.TestCase):
    def setUp(self):
        self.d=REPORT/('fixture_'+uuid.uuid4().hex);self.d.mkdir()
    def prepare(self):
        now=time.time();c=root.read(root.OLD/'packet/CONTRACT_CANDIDATE.json')
        c.update(endpoint='FIXTURE_ONLY_NOT_PROVIDER',restore_deadline_epoch=now+200,stop_new_native_epoch=now+810,sync_deadline_epoch=now+850,release_trigger_epoch=now+870,hard_deadline_epoch=now+900)
        grant=dict(job=c['job'],endpoint=c['endpoint'],max_allocations=1,native_seconds_cap=605,expires_at_epoch=now+900)
        root.save(self.d/'grant.json',grant);c['resource_grant_sha256']=root.sha(self.d/'grant.json');root.save(self.d/'contract.json',c)
        root.save(self.d/'token.json',dict(access_token='OFFLINE_FIXTURE_NOT_VALID',expires_at_epoch=now+1000,scopes=['https://www.googleapis.com/auth/drive.readonly','https://www.googleapis.com/auth/drive.file']))
        args=dict(kernel_ref='lotus30/offline-fixture032',input_ref='lotus30/offline-fixture-input032',contract_path=self.d/'contract.json',grant_path=self.d/'grant.json',restore_config_path=root.ROOT/'reports/can_kaggle_20261026/cloud026/RESTORE_CONFIG.template.json',token_file=self.d/'token.json',token_expires_at_epoch=now+1000,exit_deadline_epoch=now+830,total_seconds=910)
        root.prepare(self.d/'stage',**args)
        return self.d/'stage'
    def test_prepare_real_packet_and_mount_byte_refusal(self):
        d=self.prepare();s=root.check(d);m,c=vm_runner.validate(d/'input',s['bundle_sha256'])
        self.assertEqual(m['native_seconds_cap'],605)
        self.assertTrue((d/"input/source026.tar").is_file())
    def test_corrupt_mount(self):
        d=self.prepare();s=root.check(d)
        (d/'input/owner027_adapter.py').write_text('broken')
        with self.assertRaises(ValueError):vm_runner.validate(d/'input',s['bundle_sha256'])
    def test_actual_clean_entry_refuses_non_mount(self):
        d=self.prepare();s=root.check(d)
        p=subprocess.run([sys.executable,'-I','-B',str(d/'input/vm_runner.py'),str(d/'input'),s['bundle_sha256']],capture_output=True,text=True)
        self.assertEqual(p.returncode,1);self.assertIn('DISPATCH032_FAILED_NO_REPLAY',p.stdout)
        self.assertNotIn('OFFLINE_FIXTURE_NOT_VALID',p.stdout+p.stderr)
    def test_request_real_sdk(self):
        d=self.prepare();req=root.request(d)
        self.assertTrue(req.enable_internet);self.assertEqual(req.session_timeout_seconds,910)
        self.assertEqual(req.dataset_data_sources[1:],root.DATA)
        self.assertNotIn('versionNumber',req.text)
    def test_metadata_drift(self):
        d=self.prepare();p=d/'input/dataset-metadata.json';m=root.read(p);m['isPrivate']=False;p.write_text(json.dumps(m))
        with self.assertRaises(ValueError):root.check(d)
    def test_single_transport_enforces_one_actual_send(self):
        calls=[]
        def send(req,**kw):calls.append(kw);return SimpleNamespace(status_code=200)
        session=SimpleNamespace(adapters={'https':SimpleNamespace(max_retries=SimpleNamespace(total=0))},send=send)
        http=SimpleNamespace(_session=session,_verbose=False,_get_request_url=lambda *args:'https://fixture.invalid/save')
        client=SimpleNamespace(http_client=lambda:http)
        with root.single_save_transport(client):
            session.send(SimpleNamespace(method='POST',url='https://fixture.invalid/save'))
            with self.assertRaises(ValueError):session.send(SimpleNamespace(method='POST',url='https://fixture.invalid/save'))
        self.assertEqual(calls,[dict(allow_redirects=False,timeout=(15,90))])
        session.adapters['https'].max_retries.total=1
        with self.assertRaises(ValueError):
            with root.single_save_transport(client):pass
    def test_invalid_save_is_retained_and_never_replayed(self):
        d=self.prepare();s=root.check(d)
        root.save(d/'READBACK.json',dict(status='PRIVATE_VERSION1_FULL_BYTES_VERIFIED',ref=s['input_ref']+'/1',files=s['files'],staging_sha256=root.sha(d/'STAGING.json')))
        calls=[];raw=dict(ref=s['kernel_ref'],kernelId=123,versionNumber=7,invalidDatasetSources=['fixture-invalid'])
        class Client:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(save_kernel=lambda req:(calls.append(req) or SimpleNamespace(to_dict=lambda:raw))))
        api=SimpleNamespace(build_kaggle_client=lambda:Client())
        import contextlib
        with patch.object(root,'metadata',return_value=dict(private=True,version=1)),patch.object(root,'absent'),patch.object(root,'single_save_transport',side_effect=lambda c:contextlib.nullcontext()):
            with self.assertRaises(ValueError):root.submit_once(api,d)
            with self.assertRaises(FileExistsError):root.submit_once(api,d)
        self.assertEqual(len(calls),1)
        self.assertEqual(root.read(d/'lifecycle/ACTUAL_SAVE_RESPONSE.json'),raw)
        self.assertFalse((d/'lifecycle/SUBMISSION.json').exists())
    def test_valid_save_binds_actual_version_seven(self):
        d=self.prepare();s=root.check(d)
        root.save(d/'READBACK.json',dict(status='PRIVATE_VERSION1_FULL_BYTES_VERIFIED',ref=s['input_ref']+'/1',files=s['files'],staging_sha256=root.sha(d/'STAGING.json')))
        raw=dict(ref=s['kernel_ref'],kernelId=123,versionNumber=7)
        class Client:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(save_kernel=lambda req:SimpleNamespace(to_dict=lambda:raw)))
        import contextlib
        with patch.object(root,'metadata',return_value=dict(private=True,version=1)),patch.object(root,'absent'),patch.object(root,'single_save_transport',side_effect=lambda c:contextlib.nullcontext()):
            result=root.submit_once(SimpleNamespace(build_kaggle_client=lambda:Client()),d)
        self.assertEqual(result['submission_version'],'7')
        self.assertEqual(result['original_submission'],raw)
    def test_readback_actual_interface_fixture(self):
        d=self.prepare();s=root.check(d)
        class Fixture:
            def dataset_download_file(self,ref,name,*,path,**kwargs):
                root.shutil.copyfile(d/'input'/name,Path(path)/name)
        with patch.object(root,'metadata',return_value=dict(private=True,version=1)),patch.object(root,'indexed_files',return_value={k:v['bytes'] for k,v in s['files'].items()}):
            result=root.readback(Fixture(),d)
        self.assertEqual(result['files'],s['files'])
        with self.assertRaises(FileExistsError):
            with patch.object(root,'metadata',return_value=dict(private=True,version=1)),patch.object(root,'indexed_files',return_value={k:v['bytes'] for k,v in s['files'].items()}):root.readback(Fixture(),d)
    def supervisor_fixture(self,code,seconds=20):
        worker=self.d/'worker.py';worker.write_text(code)
        controller=root.OLD/'packet/source/research/can_kaggle_20261026/controller021/owned_controller.py'
        script=self.d/'launch.py';output=self.d/'out'
        script.write_text('import sys,time,json\nfrom pathlib import Path\nsys.path.insert(0,'+repr(str(root.ROOT))+')\nfrom research.can_kaggle_20261026.dispatch032.supervisor import supervise\nr=supervise('+repr([sys.executable,'-I','-B',str(worker)])+',time.time()+'+repr(seconds)+','+repr(str(output))+','+repr(str(controller))+','+repr(root.sha(controller))+')\nPath('+repr(str(self.d/'RESULT.json'))+').write_text(json.dumps(r))\n')
        p=subprocess.run([sys.executable,'-I','-B',str(script)],capture_output=True,text=True,timeout=seconds+3)
        self.assertEqual(p.returncode,0,p.stderr)
        return root.read(self.d/'RESULT.json')
    def test_normal_clean_supervised_entry(self):
        r=self.supervisor_fixture('import threading,os\nassert threading.active_count()==1\nprint("clean actual child")\n')
        self.assertTrue(r['owned_exit_confirmed']);self.assertEqual(r['returncode'],0)
    def test_nested_setsid_timeout(self):
        r=self.supervisor_fixture('import subprocess,sys,time\np=subprocess.Popen([sys.executable,"-c","import time;time.sleep(60)"],start_new_session=True)\ntime.sleep(60)\n',11)
        self.assertTrue(r['owned_exit_confirmed']);self.assertGreaterEqual(len(r['observed_processes']),2)
    def test_scoped_stop(self):
        r=self.supervisor_fixture('from pathlib import Path\nimport time\nPath("STOP").write_text("FIXTURE")\ntime.sleep(60)\n')
        self.assertEqual(r['reason'],'STOP_REQUESTED');self.assertTrue(r['owned_exit_confirmed'])

if __name__=='__main__':unittest.main()
