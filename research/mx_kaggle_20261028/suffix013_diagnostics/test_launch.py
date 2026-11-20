"""Offline and tiny CPU subprocess checks; no provider/model/native execution."""
import copy
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from . import build as b, vm_runner as v

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/project_status_20261028/mx_suffix013_diagnostics'


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=OUT);self.base=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def profile(self,code):
        cfg=b.read(b.HERE/'ROOT_PROFILE_TEMPLATE.json')
        cfg.update(kernel_ref='lotus30/mx-suffix012-fixture',nonce='a'*32,
                   home='/tmp/mx-suffix012-fixture-'+('a'*32),logical_base='/mx/suffix012/'+('a'*32),
                   host_template_sha256='b'*64,bootstrap_sha256='c'*64,
                   bootstrap_path='/kaggle/input/datasets/lotus30/mx-slot-fixture/access.json')
        cfg['job_profile']['storage']=dict(max_output_bytes=10<<30,min_free_bytes=2<<30,checkpoint_reserve_bytes=1<<30)
        source_files={p.name:dict(sha256=b.sha(p),bytes=p.stat().st_size) for p in code.iterdir()
                      if p.is_file() and p.name!='dataset-metadata.json'}
        cfg['source_input_receipt']=dict(private=True,version=1,full_byte_readback_verified=True,
             ref='lotus30/mx-code-fixture',files=source_files,fixture_only=True)
        cfg['private_input_receipt']=dict(private=True,version=1,full_byte_readback_verified=True,
             ref='lotus30/mx-slot-fixture',expires_at_epoch=time.time()+3600,
             files={'access.json':dict(sha256='c'*64,bytes=450)},fixture_only=True)
        cfg['quota_receipt']=dict(kernel_ref=cfg['kernel_ref'],time_quota_verified=True,
             observed_epoch=time.time(),available_gpu_seconds=9001,fixture_only=True)
        return cfg
    def stage(self):
        code=self.base/'code';b.stage_code(code,'lotus30/mx-code-fixture');return code

    def test_real_source_staging_and_actual_mount_catalog(self):
        code=self.stage();manifest=b.read(code/'SOURCE_MANIFEST.json')
        self.assertEqual(7,len(manifest['files']))
        self.assertEqual('01e12716ee64eaaa64ab0dd889a5a895507afcf47e3df1cd7c2ae01f1d7357b0',b.sha(code/'MX_SUFFIX010_PREPARATION.bin'))
        catalog,refs=b.catalog()
        self.assertEqual(6,len(catalog['mounts']));self.assertEqual(5,len(refs))
        self.assertTrue(catalog['mounts']['training_tree'].startswith('/kaggle/input/datasets/lotus30/'))
        with self.assertRaises(FileExistsError):b.stage_code(code,'lotus30/mx-code-fixture')

    def test_upload_bundle_opaque_name_preserves_original_bytes_and_unpack(self):
        code=self.stage()
        bundle=code/'MX_SUFFIX010_PREPARATION.bin'
        self.assertEqual('.bin',bundle.suffix)
        auto_archive=('.zip','.tar','.tar.gz','.tgz','.gz','.bz2','.xz','.7z')
        self.assertFalse(any(p.name.lower().endswith(auto_archive) for p in code.iterdir()))
        self.assertEqual(b.BUNDLE.read_bytes(),bundle.read_bytes())
        spec=importlib.util.spec_from_file_location('mx012_bin_adapter',b.INTEGRATION/'adapter.py')
        adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
        adapter.unpack(bundle,self.base/'unpacked')
        self.assertEqual(adapter.MANIFEST_SHA,b.sha(self.base/'unpacked/FILES.json'))

    def test_complete_freeze_notebook_config_roundtrip_and_budget_equations(self):
        code=self.stage();cfg=self.profile(code);profile=self.base/'PROFILE.json';v.write(profile,cfg)
        result=b.freeze(profile,b.sha(profile),code,self.base/'freeze')
        self.assertEqual('NOTEBOOK_FROZEN_NOT_SUBMITTED',result['status'])
        frozen=b.read(self.base/'freeze/CONFIG.json');v.check_profile(frozen)
        self.assertEqual(5400,frozen['supervisor_profile']['wall_seconds']-600-30-10)
        self.assertEqual(4800,5400-frozen['supervisor_profile']['stop_grace_seconds'])
        self.assertEqual(8905,sum(frozen['phase_seconds'].values()))
        self.assertLessEqual(sum(frozen['phase_seconds'].values())+frozen['dispatch_seconds'],9000)
        notebook=b.read(self.base/'freeze/notebook.ipynb')
        body=''.join(notebook['cells'][0]['source']);compile(body,'fixture-notebook','exec')
        self.assertIn('wrapper_execution_closed',body)
        self.assertIn('vm_runner.run(path',body)
        self.assertEqual(frozen['kernel_ref'].split('/')[1],b.read(self.base/'freeze/kernel-metadata.json')['title'])
        with self.assertRaises(FileExistsError):b.freeze(profile,b.sha(profile),code,self.base/'freeze')

    def test_drift_expired_slot_and_credential_public_config_refused(self):
        code=self.stage();original=self.profile(code)
        for name in ('source_drift','expired','secret','old_scope','grace180','outer_expand'):
            cfg=copy.deepcopy(original)
            if name=='source_drift':cfg['source_input_receipt']['files']['adapter.py']['sha256']='0'*64
            elif name=='expired':cfg['private_input_receipt']['expires_at_epoch']=time.time()+100
            elif name=='secret':cfg['job_profile']['access_token']='fixture-secret'
            elif name=='old_scope':cfg['new_evaluation_cases']=24
            elif name=='grace180':cfg['supervisor_profile']['stop_grace_seconds']=180
            else:cfg['total_seconds']=15000
            path=self.base/(name+'.json');v.write(path,cfg)
            with self.assertRaises((ValueError,TypeError)):
                b.freeze(path,b.sha(path),code,self.base/name)
            self.assertFalse((self.base/name).exists())

    def test_bounded_log_redaction_omits_raw_tokens_and_messages(self):
        path=self.base/'log'
        path.write_text('\n'.join(['access_token=SECRET','Traceback token ya29.SECRET',
            json.dumps(dict(error_type='ValueError',error='Bearer SECRET',access_token='SECRET')),
            json.dumps(dict(phase='Bearer SECRET')),
            json.dumps(dict(mx_boundary_request_id='safe-id')),
            json.dumps(dict(mx_terminal_status='CLOSED',terminal_provider_commit=True))]))
        value=v.safe_tail(path);encoded=json.dumps(value)
        self.assertNotIn('SECRET',encoded);self.assertNotIn('Bearer',encoded)
        self.assertIn('ValueError',encoded);self.assertIn('CLOSED',encoded)
        self.assertNotIn('mx_boundary_request_id',encoded)

    def test_failure_always_writes_redacted_terminal_and_no_replay(self):
        code=self.stage();cfg=self.profile(code);cfg.update(b.catalog()[0],endpoint=cfg['kernel_ref']+'@'+cfg['nonce'])
        config=self.base/'CONFIG.json';v.write(config,cfg)
        resultpath=self.base/'PUBLIC_RESULT.json';evidence=self.base/'PUBLIC_EVIDENCE.json'
        with patch.object(v,'PUBLIC_RESULT',resultpath),patch.object(v,'PUBLIC_EVIDENCE',evidence):
            result=v.run(config,'0'*64)
        self.assertEqual('FAILED_NO_REPLAY',result['status']);self.assertEqual('ValueError',result['error_type'])
        self.assertFalse(result['automatic_replay']);self.assertFalse(result['terminal_provider_commit'])
        self.assertTrue(resultpath.exists())
        with patch.object(v,'PUBLIC_RESULT',resultpath),self.assertRaises(FileExistsError):
            v.run(config,'0'*64)

    def test_exact_staged_code_manifest_validation(self):
        code=self.stage();cfg=self.profile(code)
        cfg['source_manifest_sha256']=v.sha(code/'SOURCE_MANIFEST.json')
        with patch.object(v,'HERE',code):v.verify_code(cfg)
        (code/'adapter.py').write_text('corruption')
        with patch.object(v,'HERE',code),self.assertRaises(ValueError):v.verify_code(cfg)

    def test_prepared_continuation_orders_stage_freeze_validate_supervise(self):
        code=self.stage();cfg=self.profile(code);home=self.base/'vm'
        source=home/'bundle/package';source.mkdir(parents=True)
        cfg.update(home=str(home),actual_boot_id='fixture-actual-boot',endpoint=cfg['kernel_ref']+'@'+cfg['nonce'])
        namespace=dict(line='mx01',parent_id='fixture-original-parent')
        v.write(source/'MX_NAMESPACE.json',namespace)
        cfg['source_manifest_sha256']=v.sha(code/'SOURCE_MANIFEST.json')
        config=self.base/'LIVE.json';v.write(config,cfg)
        assessment=b.read(ROOT/'reports/mx_kaggle_20261026/private_exchange001/launch010_evidence_gap001/ROOT_ASSESSMENT.json')
        apath=home/'assessment.json';v.write(apath,assessment)
        package=home/'preparation/package';package.mkdir(parents=True)
        active=home/'private/access.json';v.write(active,dict(expires_at_epoch=time.time()+3500,fixture_only=True))
        calls=[]
        def phase(argv,log,**kwargs):
            calls.append((argv,kwargs))
            if 'stage' in argv:
                v.write(home/'stage/SUPERVISOR_INPUTS.json',dict(assessment=dict(path=str(apath)),source_root=str(package)))
            elif 'freeze' in argv:
                v.write(home/'freeze/FREEZE.json',dict(validate_argv=['fixture-python','-B','fixture-supervisor','validate'],
                                                     supervise_argv=['fixture-python','-B','fixture-supervisor','supervise']))
            elif 'supervise' in argv:
                v.write(home/'publication/RESULT.json',dict(status='CLOSED_ARCHIVE_PERSISTED_REQUIRES_ROOT_ACCEPTANCE',
                        execution_status='COMPLETED',terminal_provider_commit=True,provider=dict(file_id='fixture-provider-ref')))
            return dict(returncode=0)
        with patch.object(v,'HERE',code),patch.object(v,'check_profile',side_effect=lambda x:x),\
             patch.object(v,'postsetup_access',return_value=active),patch.object(v,'bounded_phase',side_effect=phase):
            result=v.after_setup(config,v.sha(config))
        self.assertEqual(4,len(calls))
        self.assertEqual(['stage','freeze','validate','supervise'],[next(x for x in a if x in ('stage','freeze','validate','supervise')) for a,_ in calls])
        fields=v.read(home/'ROOT_FIELDS.json')
        self.assertEqual(18,len(fields['proposal']['units']))
        self.assertEqual(4800,fields['proposal']['wall_seconds'])
        self.assertEqual(5287.942817069,fields['proposal']['inherited_elapsed_upper_s'])
        self.assertEqual(0,fields['proposal']['new_native_caps']['optimizer_updates'])
        self.assertEqual(6040,fields['supervisor']['wall_seconds'])
        self.assertEqual(600,fields['job']['worst_case_safe_boundary_seconds'])
        self.assertFalse(result['provider_release_verified'])
        self.assertTrue(result['terminal_provider_commit'])
        self.assertNotIn('train',json.dumps([a for a,_ in calls]))


if __name__=='__main__':unittest.main()
