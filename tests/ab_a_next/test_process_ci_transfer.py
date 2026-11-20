"""Exact nested process evidence is admitted;provider and payload guards remain."""
import copy
import importlib
import json
from pathlib import Path
import sys
import time
import unittest

TASK=Path(__file__).resolve().parents[2];sys.path.insert(0,str(TASK/'research/ab_a_next'))
worker=importlib.import_module('process_ci_transfer')
base=worker.load_base(TASK.parents[1]/'.runtime/ab_a_native_env/research/ab_a/a02_ci_transfer.py')


class ProfileTests(unittest.TestCase):
    def test_exact_nested_zero_byte_logs_and_required_sources(self):
        members=[dict(name=n,bytes=1,sha256='b'*64) for n in sorted(worker.profile().REQUIRED|{'PROCESS_REHEARSAL.json'})]
        members.append(dict(name='process/start/STDOUT.txt',bytes=0,sha256='c'*64))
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
        for mutation in ('path','source','identity','duplicate'):
            bad=copy.deepcopy(value)
            if mutation=='path':bad['archive']['files'][-1]['name']='process/../escape.txt'
            elif mutation=='source':bad['archive']['files']=[r for r in members if r['name']!='qualification_process.py']
            elif mutation=='identity':bad['prep']['ref']='lotus30/wrong-version'
            else:bad['archive']['files'].append(copy.deepcopy(members[-1]))
            with self.subTest(mutation=mutation),self.assertRaises(base.TransferError):worker.parse_spec(json.dumps(bad),base)


if __name__=='__main__':unittest.main()
