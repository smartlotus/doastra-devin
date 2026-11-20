import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from .provider_lifecycle import create, submit, terminal, collect, read_state, save_once, reconcile_save, normalize_ref
from research.pusht_formal_act_20261024.portable_unit.manifest import read, atomic


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parents[2]
        self.tmp=tempfile.TemporaryDirectory(dir=root/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'unit001'
        create(self.path,unit={'id':'dose30_seed886102/initial0'},kernel_ref='lotus30/unit001',
               notebook_sha256='a'*64,runtime_revision_sha256='b'*64,budget_seconds=2400,
               budget_snapshot_sha256='c'*64)

    def test_exact_once_lifecycle(self):
        submit(self.path,kernel_id=10,version=1,ref='lotus30/unit001')
        with self.assertRaisesRegex(ValueError,'no replay'):
            submit(self.path,kernel_id=10,version=2,ref='lotus30/unit001')
        terminal(self.path,kernel_id=10,version=1,status='COMPLETE')
        collect(self.path,archive_sha256='d'*64,archive_bytes=100,source_verified=True)
        self.assertEqual(read_state(self.path)['status'],'COLLECTED_READY_FOR_ACCEPTANCE')

    def test_wrong_order_or_terminal_rejected(self):
        with self.assertRaisesRegex(ValueError,'out of lifecycle'):
            terminal(self.path,kernel_id=10,version=1,status='COMPLETE')
        submit(self.path,kernel_id=10,version=1,ref='lotus30/unit001')
        with self.assertRaisesRegex(ValueError,'Unknown provider'):
            terminal(self.path,kernel_id=10,version=1,status='RUNNING')

    def test_error_cannot_be_collected(self):
        submit(self.path,kernel_id=10,version=1,ref='lotus30/unit001')
        terminal(self.path,kernel_id=10,version=1,status='ERROR')
        with self.assertRaisesRegex(ValueError,'Only COMPLETE'):
            collect(self.path,archive_sha256='d'*64,archive_bytes=100,source_verified=True)

    def test_real_sdk_response_format_and_title_slug_are_retained(self):
        root=Path(__file__).resolve().parents[2]
        raw=read(root/'reports/b1_remaining_kaggle_20261025/CROSS_KERNEL_SUBMISSION_001.json')
        calls=[]
        def send():calls.append(1);return raw
        result=save_once(self.path,send)
        self.assertEqual(result['status'],'SUBMITTED_UNVERIFIED')
        self.assertEqual(read(self.path/'SAVE_RESPONSE.json'),raw)
        self.assertEqual(read(self.path/'SUBMISSION.json')['ref'],raw['ref'][6:])
        with self.assertRaisesRegex(ValueError,'no replay'):save_once(self.path,send)
        self.assertEqual(len(calls),1)

    def test_unknown_save_never_repeats(self):
        calls=[]
        def send():calls.append(1);raise TimeoutError('fixture')
        with self.assertRaises(TimeoutError):save_once(self.path,send)
        with self.assertRaisesRegex(ValueError,'no replay'):save_once(self.path,send)
        self.assertEqual(calls,[1])
        self.assertEqual(read(self.path/'SAVE_ERROR.json')['status'],'UNKNOWN_RECONCILE_NO_RETRY')

    def test_interrupted_response_can_reconcile_without_new_save(self):
        atomic(self.path/'SAVE_ATTEMPT.json',{'automatic_replay':False})
        atomic(self.path/'SAVE_RESPONSE.json',dict(kernelId=10,versionNumber=1,ref='/code/lotus30/unit001-renamed'))
        self.assertEqual(reconcile_save(self.path)['provider_calls'],1)
        self.assertEqual(reconcile_save(self.path)['provider_calls'],1)

    def test_malformed_response_is_preserved_and_foreign_identity_rejected(self):
        raw=dict(kernelId=10,versionNumber=1,ref='/code/other-user/unit001')
        with self.assertRaises(ValueError):save_once(self.path,lambda:raw)
        self.assertEqual(read(self.path/'SAVE_RESPONSE.json'),raw)
        with self.assertRaisesRegex(ValueError,'no replay'):save_once(self.path,lambda:raw)
        for ref in ['https://www.kaggle.com/code/lotus30/x','lotus30/../x','lotus30/x?foo=1']:
            with self.assertRaises(ValueError):normalize_ref(ref)

    def test_state_write_interruption_recovers_from_exact_response(self):
        real_atomic=atomic
        def interrupted(path,value,replace=False):
            if Path(path).name=='STATE.json' and replace:raise RuntimeError('fixture interruption')
            return real_atomic(path,value,replace)
        raw=dict(kernelId=10,versionNumber=1,ref='/code/lotus30/unit001-renamed')
        with patch('research.b1_remaining_kaggle_20261025.provider_lifecycle.atomic',side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError,'interruption'):save_once(self.path,lambda:raw)
        self.assertTrue((self.path/'SUBMISSION.json').exists())
        self.assertEqual(reconcile_save(self.path)['status'],'SUBMITTED_UNVERIFIED')
        with patch('research.b1_remaining_kaggle_20261025.provider_lifecycle.atomic',side_effect=interrupted):
            with self.assertRaises(RuntimeError):terminal(self.path,kernel_id=10,version=1,status='COMPLETE')
        terminal(self.path,kernel_id=10,version=1,status='COMPLETE')
        with patch('research.b1_remaining_kaggle_20261025.provider_lifecycle.atomic',side_effect=interrupted):
            with self.assertRaises(RuntimeError):collect(self.path,archive_sha256='e'*64,archive_bytes=10,source_verified=True)
        self.assertEqual(collect(self.path,archive_sha256='e'*64,archive_bytes=10,source_verified=True)['status'],
                         'COLLECTED_READY_FOR_ACCEPTANCE')


if __name__=='__main__':unittest.main()
