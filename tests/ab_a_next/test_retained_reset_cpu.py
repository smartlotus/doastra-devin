"""Synthetic retained-array identity checks;real100-state audit runs on Kaggle."""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np

TASK=Path(__file__).resolve().parents[2];sys.path.insert(0,str(TASK/'research/ab_a_next'))
m=importlib.import_module('retained_reset_cpu');worker=importlib.import_module('retained_v2_ci_transfer')
SOURCE=(TASK/'reports/ab_a_next/input_preparation/reset_encoding_004/PINNED_A_MODULE_SOURCE.txt').read_bytes()


class RetainedTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.path=Path(self.temp.name)/'123.npz'
        self.values={key:np.zeros(shape,dtype='int64' if key=='wrapper_step' else 'float64') for key,shape in m.SHAPES.items()}
        self.values['qpos'][0]=.123
        self.values['time'][()]=.2
        self.values['wrapper_step'][()]=10
    def write(self):
        np.savez_compressed(self.path,**self.values);body=self.path.read_bytes()
        return dict(name=self.path.name,bytes=len(body),sha256=hashlib.sha256(body).hexdigest())
    def test_array_content_and_original_native_encoder_match_but_file_digest_differs(self):
        result=m.inspect(self.path,self.write(),m.encoder(SOURCE))
        self.assertEqual(result['logical_array_sha256'],result['native_reset_vector_sha256'])
        self.assertNotEqual(result['file_sha256'],result['logical_array_sha256']);self.assertEqual(result['native_calls'],0)
        self.assertEqual(result['original_native_time'],.2);self.assertEqual(result['original_wrapper_step'],10)
    def test_bad_dtype_clock_fields_and_file_tampering_are_refused(self):
        original=copy.deepcopy(self.values)
        for kind in ('dtype','shape','clock','field','nan','tamper'):
            self.values=copy.deepcopy(original)
            if kind=='dtype':self.values['qpos']=self.values['qpos'].astype('float32')
            elif kind=='shape':self.values['qpos']=self.values['qpos'].reshape((1,13))
            elif kind=='clock':self.values['time'][()]=-.002
            elif kind=='field':self.values['unexpected']=np.zeros(1)
            elif kind=='nan':self.values['qvel'][0]=np.nan
            pin=self.write()
            if kind=='tamper':pin['sha256']='0'*64
            with self.subTest(kind=kind),self.assertRaises(ValueError):m.inspect(self.path,pin,m.encoder(SOURCE))
    def test_repeated_identity_or_missing_source_is_not_full_population_proof(self):
        pin=self.write();pins=dict(original_A_encoder_module=dict(sha256=m.sha(SOURCE)),states=[pin]*100)
        with self.assertRaises(ValueError):m.run(Path(self.temp.name),pins,SOURCE,time.monotonic()+10)
        with self.assertRaises(ValueError):m.run(Path(self.temp.name),pins,SOURCE+b'changed',time.monotonic()+10)


class TransferTests(unittest.TestCase):
    def test_full107_member_manifest_and_reject_path_duplicate_missing_source(self):
        base=worker.load_base(TASK.parents[1]/'.runtime/ab_a_native_env/research/ab_a/a02_ci_transfer.py')
        members=[dict(name=n,bytes=1,sha256='b'*64) for n in sorted(worker.profile().REQUIRED|{'RETAINED_RESETS.json'})]
        members += [dict(name=f'original_states/{100+i}.npz',bytes=2232,sha256='d'*64) for i in range(100)]
        archive=dict(name='doastra_'+worker.RUN_ID+'_'+('a'*16)+'.tar.gz',bytes=100,sha256='a'*64,files=members)
        value=dict(run_id=worker.RUN_ID,source_url='https://www.kaggle.com/example',
            upload_url='https://www.googleapis.com/upload/drive/v3/files?upload_id=synthetic',
            drive_access_token='synthetic-token-only-for-tests',drive_expiry_epoch=time.time()+3600,
            folder_id='synthetic_folder_123',drive_file_id='synthetic_object_123',archive=archive,
            prep=dict(ref=worker.REF,kernel_id=123,version=1,provider_status='COMPLETE',source_sha256='c'*64,
                run_id=worker.RUN_ID,automatic_replay=False,compact_names=['COMPUTE.json'],
                archive={k:archive[k] for k in ('name','bytes','sha256')}),
            compact_results=[r for r in members if r['name']=='COMPUTE.json'])
        self.assertEqual(worker.parse_spec(json.dumps(value),base)['archive']['files'],members)
        for kind in ('path','duplicate','source','identity'):
            bad=copy.deepcopy(value)
            if kind=='path':bad['archive']['files'][-1]['name']='original_states/../escape.npz'
            elif kind=='duplicate':bad['archive']['files'][-1]=copy.deepcopy(bad['archive']['files'][-2])
            elif kind=='source':bad['archive']['files']=[r for r in bad['archive']['files'] if r['name']!='original_A_encoder.py']
            else:bad['prep']['ref']='lotus30/other'
            with self.subTest(kind=kind),self.assertRaises(base.TransferError):worker.parse_spec(json.dumps(bad),base)


if __name__=='__main__':unittest.main()
