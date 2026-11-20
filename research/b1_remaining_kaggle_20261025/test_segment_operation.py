"""Real tiny archive/controller integration; all provider sends are fixtures."""
from datetime import datetime, timezone
from pathlib import Path
import unittest
from unittest.mock import patch

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read
from .test_segment_collection import CollectionTests
from .segment_controller import initialize, load, request_stop, accept
from .provider_lifecycle import create, reconcile_save
from .segment_operation import save_next_once, commit_collected


class OperationTests(unittest.TestCase):
    def setUp(self):
        self.fx = CollectionTests('test_real_archive_exports_next_mount_without_advancing_controller')
        self.fx.setUp(); self.addCleanup(self.fx.doCleanups)
        self.kw = dict(contract=self.fx.fx.contract,prefix=self.fx.fx.prefix)
        self.release = self.fx.root/'RELEASE.json'
        now = datetime.now(timezone.utc).isoformat()
        atomic(self.release,dict(schema='doastra.kaggle.release-confirmation.v1',
            kernel_ref='lotus30/unit003',kernel_id=123,version=1,
            observed_utc=now,public_api_observed_utc=now,release_confirmed=True,
            browser_terminal='Complete',browser_active_events=0,public_api_status='COMPLETE',
            kernel_deleted=False,resubmitted=False))

    def commit(self):
        return commit_collected(self.fx.controller,self.fx.prepared,self.fx.lifecycle,
            self.fx.root/'accepted',self.release,**self.kw)

    def new_attempt(self,name='other'):
        lifecycle=self.fx.root/name
        intent=read(self.fx.lifecycle/'INTENT.json')
        create(lifecycle,**{key:intent[key] for key in ('unit','kernel_ref','notebook_sha256',
            'runtime_revision_sha256','budget_seconds','budget_snapshot_sha256')})
        return lifecycle

    def test_different_lifecycle_cannot_resend_same_controller_unit(self):
        called=[]
        with self.assertRaisesRegex(ValueError,'Existing controller attempt'):
            save_next_once(self.fx.controller,self.fx.prepared,self.new_attempt(),
                lambda:called.append(1),**self.kw)
        self.assertEqual(called,[])

    def test_actual_collected_bytes_commit_once_and_export_exact_successor(self):
        self.fx.observe();self.fx.collect()
        state=self.commit()
        self.assertEqual(state['next_index'],1)
        self.assertEqual(state['provider_operations'][0]['status'],'COLLECTED_AND_RELEASE_VERIFIED')
        self.assertIn('receipt_file_sha256',state['committed_units'][0])
        self.assertEqual(self.commit(),state)

    def test_terminal_alone_does_not_confirm_release(self):
        self.fx.observe();self.fx.collect()
        evidence=read(self.release);evidence['browser_active_events']=1
        atomic(self.release,evidence,replace=True)
        with self.assertRaisesRegex(ValueError,'observed provider release'):self.commit()
        self.assertEqual(load(self.fx.controller)['next_index'],0)

    def test_wrong_provider_release_and_changed_archive_are_rejected(self):
        self.fx.observe();self.fx.collect()
        original=read(self.release);bad=dict(original,version=2)
        atomic(self.release,bad,replace=True)
        with self.assertRaisesRegex(ValueError,'observed provider release'):self.commit()
        atomic(self.release,original,replace=True)
        with (self.fx.download/'RESULTS.tar').open('ab') as stream:stream.write(b'changed')
        with self.assertRaisesRegex(ValueError,'archived acceptance'):self.commit()

    def test_modified_acceptance_cannot_be_committed(self):
        self.fx.observe();self.fx.collect()
        path=self.fx.root/'accepted/B1_PREDECESSOR_ACCEPTANCE.json'
        value=read(path);value['raw_field_fingerprints']['model']='a'*64
        atomic(path,value,replace=True)
        with self.assertRaisesRegex(ValueError,'archived acceptance'):self.commit()

    def test_stop_allows_collection_but_prevents_commit(self):
        self.fx.observe();request_stop(self.fx.controller);self.fx.collect()
        with self.assertRaisesRegex(ValueError,'forbids successor'):self.commit()
        self.assertEqual(load(self.fx.controller)['next_index'],0)
        self.assertTrue((self.fx.lifecycle/'COMMIT_EVIDENCE.json').exists())

    def test_controller_raw_accept_cannot_skip_operation_verification(self):
        self.fx.observe();receipt=self.fx.collect()
        with self.assertRaisesRegex(ValueError,'Registered operation'):
            accept(self.fx.controller,receipt=receipt,**self.kw)

    def test_commit_interruption_can_reconcile_without_new_send(self):
        self.fx.observe();self.fx.collect()
        with patch('research.b1_remaining_kaggle_20261025.segment_operation.accept',
                   side_effect=RuntimeError('fixture interrupted before controller advance')):
            with self.assertRaises(RuntimeError):self.commit()
        self.assertEqual(load(self.fx.controller)['next_index'],0)
        self.assertEqual(self.commit()['next_index'],1)
        request_stop(self.fx.controller)
        # Already completed exact commit is idempotent and does not clear STOP.
        self.assertTrue(self.commit()['stop_requested'])

    def test_finalized_operation_cannot_commit_a_different_receipt(self):
        self.fx.observe();receipt=self.fx.collect()
        with patch('research.b1_remaining_kaggle_20261025.segment_operation.accept',side_effect=RuntimeError('cut')):
            with self.assertRaises(RuntimeError):self.commit()
        operation=load(self.fx.controller)['provider_operations'][0]
        changed=dict(receipt,capsule_sha256='a'*64)
        with self.assertRaisesRegex(ValueError,'Receipt differs'):
            accept(self.fx.controller,receipt=changed,operation=operation,**self.kw)
        self.assertEqual(load(self.fx.controller)['next_index'],0)
        self.assertEqual(self.commit()['next_index'],1)

    def test_stop_before_attempt_prevents_send_and_unknown_never_retries(self):
        controller=self.fx.root/'second-controller.json'
        initialize(controller,**self.kw,runtime_revision_sha256=self.fx.fx.revision,budget=105600)
        request_stop(controller);called=[]
        with self.assertRaisesRegex(ValueError,'STOP'):
            save_next_once(controller,self.fx.prepared,self.new_attempt(),lambda:called.append(1),**self.kw)
        self.assertEqual(called,[])
        controller=self.fx.root/'third-controller.json'
        initialize(controller,**self.kw,runtime_revision_sha256=self.fx.fx.revision,budget=105600)
        lifecycle=self.new_attempt('unknown')
        def unknown():
            called.append(1)
            # STOP can be recorded while the network callback is in progress.
            request_stop(controller)
            raise TimeoutError('unknown provider response')
        with self.assertRaises(TimeoutError):
            save_next_once(controller,self.fx.prepared,lifecycle,unknown,**self.kw)
        self.assertTrue(load(controller)['stop_requested'])
        self.assertEqual(len(load(controller)['provider_operations']),1)
        self.assertTrue((lifecycle/'SAVE_ERROR.json').exists())
        with self.assertRaises(ValueError):
            save_next_once(controller,self.fx.prepared,self.new_attempt('again'),unknown,**self.kw)
        self.assertEqual(called,[1])

    def test_received_response_reconciles_without_another_send(self):
        controller=self.fx.root/'response-controller.json'
        initialize(controller,**self.kw,runtime_revision_sha256=self.fx.fx.revision,budget=105600)
        lifecycle=self.new_attempt('response')
        raw=dict(kernelId=124,versionNumber=1,ref='/code/lotus30/unit003-title')
        with patch('research.b1_remaining_kaggle_20261025.provider_lifecycle.reconcile_save',
                   side_effect=RuntimeError('interrupted after raw response')):
            with self.assertRaises(RuntimeError):
                save_next_once(controller,self.fx.prepared,lifecycle,lambda:raw,**self.kw)
        self.assertEqual(read(lifecycle/'SAVE_RESPONSE.json'),raw)
        self.assertEqual(reconcile_save(lifecycle)['provider_calls'],1)
        with self.assertRaisesRegex(ValueError,'Existing controller attempt'):
            save_next_once(controller,self.fx.prepared,lifecycle,lambda:raw,**self.kw)


if __name__=='__main__':unittest.main()
