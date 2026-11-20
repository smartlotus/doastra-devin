"""Packet audit cannot use another run or omit its original-source files."""
import copy
import importlib.util
import json
from pathlib import Path
import time
import unittest

TASK=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('packets_transfer_profile',TASK/'research/ab_a_next/packets_ci_transfer.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
base=worker.load_base(TASK.parents[1]/'.runtime/ab_a_native_env/research/ab_a/a02_ci_transfer.py')


class ProfileTests(unittest.TestCase):
    def test_exact_new_identity_and_original_source_members_required(self):
        members=[dict(name=name,bytes=1,sha256='b'*64) for name in sorted(worker.profile().REQUIRED|worker.profile().OPTIONAL)]
        archive=dict(name='doastra_'+worker.RUN_ID+'_'+('a'*16)+'.tar.gz',bytes=100,sha256='a'*64,files=members)
        value=dict(run_id=worker.RUN_ID,source_url='https://www.kaggle.com/example',
            upload_url='https://www.googleapis.com/upload/drive/v3/files?upload_id=synthetic',
            drive_access_token='synthetic-token-only-for-tests',drive_expiry_epoch=time.time()+3600,
            folder_id='synthetic_folder_123',drive_file_id='synthetic_object_123',archive=archive,
            prep=dict(ref=worker.REF,kernel_id=123,version=1,provider_status='COMPLETE',source_sha256='c'*64,
                run_id=worker.RUN_ID,automatic_replay=False,compact_names=['COMPUTE.json'],
                archive={k:archive[k] for k in ('name','bytes','sha256')}),
            compact_results=[r for r in members if r['name']=='COMPUTE.json'])
        self.assertEqual(worker.parse_spec(json.dumps(value),base)['run_id'],worker.RUN_ID)
        for name in ('serving_original.py','native_codec_original.py','native_cut_archive_check.py'):
            bad=copy.deepcopy(value);bad['archive']['files']=[r for r in members if r['name']!=name]
            with self.subTest(name=name),self.assertRaises(base.TransferError):worker.parse_spec(json.dumps(bad),base)
        bad=copy.deepcopy(value);bad['run_id']='ab_a_next_a2_protocol_20261112_001'
        with self.assertRaises(base.TransferError):worker.parse_spec(json.dumps(bad),base)


if __name__=='__main__':unittest.main()
