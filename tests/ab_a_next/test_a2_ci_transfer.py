"""A2 profile identity and support-file requirements over the pinned transport."""
import copy
import importlib.util
import json
from pathlib import Path
import time
import unittest


TASK=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('a2_transfer_profile',TASK/'research/ab_a_next/a2_ci_transfer.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
base=worker.load_base(TASK.parents[1]/'.runtime/ab_a_native_env/research/ab_a/a02_ci_transfer.py')


class ProfileTests(unittest.TestCase):
    def test_exact_new_identity_and_all_source_members_required(self):
        profile=worker.profile()
        members=[dict(name=name,bytes=1,sha256='b'*64) for name in sorted(profile.REQUIRED|{'PROTOCOL_CHECK.json'})]
        archive=dict(name='doastra_'+worker.RUN_ID+'_'+('a'*16)+'.tar.gz',bytes=100,sha256='a'*64,files=members)
        value=dict(run_id=worker.RUN_ID,source_url='https://www.kaggle.com/example',
            upload_url='https://www.googleapis.com/upload/drive/v3/files?upload_id=synthetic',
            drive_access_token='synthetic-token-only-for-tests',drive_expiry_epoch=time.time()+3600,
            folder_id='synthetic_folder_123',drive_file_id='synthetic_object_123',archive=archive,
            prep=dict(ref=worker.REF,kernel_id=123,version=1,provider_status='COMPLETE',source_sha256='c'*64,
                run_id=worker.RUN_ID,automatic_replay=False,compact_names=['COMPUTE.json'],
                archive={key:archive[key] for key in ('name','bytes','sha256')}),
            compact_results=[row for row in members if row['name']=='COMPUTE.json'])
        self.assertEqual(worker.parse_spec(json.dumps(value),base)['run_id'],worker.RUN_ID)
        wrong=copy.deepcopy(value);wrong['run_id']='ab_a_next_a1_population_20261112_002'
        with self.assertRaises(base.TransferError):worker.parse_spec(json.dumps(wrong),base)
        wrong=copy.deepcopy(value);wrong['archive']['files']=[row for row in members if row['name']!='sequence_protocol.py']
        with self.assertRaises(base.TransferError):worker.parse_spec(json.dumps(wrong),base)
        wrong=copy.deepcopy(value);wrong['prep']['ref']='lotus30/doastra-ab-a-next-a1-audit-20261112-002'
        with self.assertRaises(base.TransferError):worker.parse_spec(json.dumps(wrong),base)


if __name__=='__main__':unittest.main()
