"""Offline lifecycle checks; no SDK authentication, grant reads or native calls."""
import hashlib
import contextlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from . import root as r

REPORT=r.ROOT/'reports/project_status_20261028/act_contact_control053'

class Checks(unittest.TestCase):
    def setUp(self):
        REPORT.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=REPORT)
        self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name)

    def test_actual_script_help_without_authentication(self):
        x=subprocess.run([sys.executable,'-B',r.__file__,'--help'],cwd=self.base,capture_output=True,text=True,timeout=20)
        self.assertEqual(x.returncode,0,x.stderr);self.assertIn('source-readback',x.stdout)

    def test_cpu_request_and_output_contract(self):
        a=dict(ref=r.ACCESS+'/1',bytes=1,sha256='0'*64,expires_at_epoch=time.time()+2000)
        req=r.build.request({},a)
        self.assertIs(req['enable_gpu'],False);self.assertIs(req['enable_tpu'],False)
        self.assertEqual(req['session_timeout_seconds'],1200);self.assertNotIn('machine_shape',req)
        self.assertEqual(req['slug'],r.REF);self.assertIn(r.INPUT+'/1',req['dataset_data_sources'])

    def test_render_exact_binding_bytes_and_tamper_rejection(self):
        source=self.base/'source';source.mkdir();base=self.base/'state';base.mkdir()
        binding=r.read(r.SOURCE/'BINDING.json')
        r.save(source/'BINDING.json',binding);(source/'source052.bin').write_bytes(b'isolated dummy archive')
        a=dict(ref=r.ACCESS+'/1',bytes=1,sha256='0'*64,expires_at_epoch=time.time()+2000)
        r.save(base/'PLAN.json',dict(source_sha256=r.ARCHIVE_SHA,science_plan_sha256=r.PLAN_SHA,source_binding_sha256=r.sha(source/'BINDING.json')))
        with patch.object(r,'BASE',base),patch.object(r,'SOURCE',source),patch.object(r,'boundary'),patch.object(r,'access_binding',return_value=a):
            r.render();record=r.check(require_live=True)
            raw=(base/'rendered/input/BINDING.json').read_bytes()
            code=''.join(r.read(base/'rendered/act019_cloud026.ipynb')['cells'][0]['source'])
            self.assertIn(repr(hashlib.sha256(raw).hexdigest()),code)
            with self.assertRaises(FileExistsError):r.render()
            (base/'rendered/input/source052.bin').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'STAGING_BYTES'):r.check()

    def test_existing_submission_rejects_before_sdk(self):
        (self.base/'submission').mkdir()
        with patch.object(r,'BASE',self.base),patch.object(r,'fields',side_effect=AssertionError('must not reach request')):
            with self.assertRaises(FileExistsError):r.submit(None)

    def test_terminal_does_not_claim_cpu_session_release(self):
        s=dict(kernelId=123,versionNumber=1,ref=r.REF)
        source=dict(metadata=dict(id=123,currentVersionNumber=1,ref=r.REF,isPrivate=True))
        result=r.classify_release(s,source,dict(status='complete',gpuQuota={'timeReserved':'0s'}))
        self.assertTrue(result['kernel_terminal_verified']);self.assertFalse(result['release_verified']);self.assertFalse(result['cpu_session_release_verified'])
        source['metadata']['id']=124
        with self.assertRaises(ValueError):r.classify_release(s,source,dict(status='complete'))

    def test_ambiguous_save_claim_is_durable_and_cannot_repeat(self):
        record=dict(files={'source052.bin':dict(bytes=1,sha256='0'*64)},notebook_sha256='1'*64)
        (self.base/'source-publication').mkdir();r.save(self.base/'PLAN.json',{})
        r.save(self.base/'source-publication/READBACK.json',dict(ref=r.INPUT+'/1',files=record['files'],full_byte_readback_verified=True,private=True))
        calls=[]
        def fail(request):calls.append(request);raise ConnectionError('dummy sensitive text must not persist')
        api=SimpleNamespace(build_kaggle_client=lambda:contextlib.nullcontext(SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(save_kernel=fail)))))
        with patch.object(r,'BASE',self.base),patch.object(r,'fields',return_value=dict(dataset_data_sources=[])),patch.object(r,'check',return_value=record),patch.object(r,'boundary'),patch.object(r,'configured',return_value=SimpleNamespace(bootstrap=lambda:SimpleNamespace(quiet=contextlib.nullcontext))),patch('research.can_kaggle_20261026.dispatch032.provider_compat.absent'),patch('research.can_kaggle_20261026.dispatch032.provider_compat.single_save_transport',return_value=contextlib.nullcontext()),patch('research.b1_objective017_deployment.request.sdk_request',side_effect=lambda f:f):
            with self.assertRaises(ConnectionError):r.submit(api)
            with self.assertRaises(FileExistsError):r.submit(api)
        self.assertEqual(len(calls),1)
        raw=(self.base/'submission/UNKNOWN.json').read_text()
        self.assertIn('UNKNOWN_RECONCILE_ONLY',raw);self.assertNotIn('sensitive',raw)

    def test_observer_adapts_original_deadline_without_mutation(self):
        (self.base/'submission').mkdir();(self.base/'rendered').mkdir()
        r.save(self.base/'PLAN.json',{});r.save(self.base/'rendered/act019_cloud026.ipynb',dict(cells=[]))
        r.save(self.base/'submission/ACTUAL_SAVE_RESPONSE.json',dict(kernelId=123,versionNumber=1,ref=r.REF))
        r.save(self.base/'submission/INTENT.json',dict(plan_sha256=r.sha(self.base/'PLAN.json'),notebook_sha256=r.sha(self.base/'rendered/act019_cloud026.ipynb')))
        with patch.object(r,'BASE',self.base):m=r.observer()
        self.assertIn(1200,m.observe.__code__.co_consts);self.assertNotIn(2400,m.observe.__code__.co_consts)
        self.assertIn('^contact052/',m.OUTPUT_CODE);self.assertNotIn('act019_results026',m.OUTPUT_CODE)
        from research.b1_objective017_deployment import observe as old
        self.assertIn(2400,old.observe.__code__.co_consts)

if __name__=='__main__':unittest.main()
