from pathlib import Path
import tempfile
import unittest
import hashlib
import io
import json
import tarfile
from unittest.mock import Mock
from research.pusht_formal_act_20261024.portable_unit.checkpoint_store import commit
from research.pusht_formal_eval_20261024.ledger import durable_new
from research.pusht_formal_eval_20261024.ledger import read
from .persistence import Checkpoints,PersistenceUnknown,TIER


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime')
        self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        src=self.root/'synthetic.pt';src.write_bytes(b'LOCAL_FULL_STATE_FORMAT_FIXTURE')
        self.receipt=commit(src,self.root/'model/checkpoints',dict(identity='fixture',step=1000,platform={'fixture':True}))
        self.run=self.root/'RUN.json';self.run_value=dict(outer_contract='fixture',cubeplace_contract='fixture-data',platform={'fixture':True},formal=True)
        durable_new(self.run,self.run_value)
        self.binding=dict(identity='fixture',run=self.run_value)
        self.store=Mock();self.store.private=self.root/'private'
        self.store.put.side_effect=lambda path,line,generation,digest,size:dict(file_id='fixture-id',
            line=line,generation=generation,sha256=digest,bytes=size,tier=TIER,parent_id='b1-parent')
        self.publisher=Checkpoints(self.store,dict(line='b1',parent_id='b1-parent'),None,self.binding)

    def test_original_namespace_and_durable_receipt(self):
        result=self.publisher.publish(self.receipt,self.run)
        self.assertEqual(result,self.publisher.require(self.receipt,self.run))
        self.assertEqual(result['step'],1000)
        self.store.bind_namespace.assert_called_once_with(dict(line='b1',parent_id='b1-parent'),'b1')
        with self.assertRaises(FileExistsError):self.publisher.publish(self.receipt,self.run)
        self.assertEqual(self.store.put.call_count,1)

    def test_uncertain_upload_is_retained_and_not_replayed(self):
        self.store.put.side_effect=TimeoutError()
        with self.assertRaises(PersistenceUnknown):self.publisher.publish(self.receipt,self.run)
        with self.assertRaises(FileNotFoundError):self.publisher.require(self.receipt,self.run)
        with self.assertRaises(FileExistsError):self.publisher.publish(self.receipt,self.run)
        self.assertEqual(self.store.put.call_count,1)
        self.assertTrue(next((self.root/'model/provider').glob('*/full_state.tar')).is_file())

    def test_foreign_namespace_and_changed_run_rejected(self):
        with self.assertRaises(ValueError):Checkpoints(self.store,dict(line='mainline',parent_id='other'),None,self.binding)
        self.publisher.publish(self.receipt,self.run)
        self.run.write_text('{}')
        with self.assertRaises(ValueError):self.publisher.require(self.receipt,self.run)

    def test_unknown_original_journal_reconciled_using_get_only(self):
        self.store.put.side_effect=TimeoutError()
        with self.assertRaises(PersistenceUnknown):self.publisher.publish(self.receipt,self.run)
        intent=read(next((self.root/'model/provider').glob('*/INTENT.json')))
        journal=dict(line='b1',generation=intent['generation'],parent='b1-parent',
            sha256=intent['sha256'],bytes=intent['bytes'],file_id='original-id')
        durable_new(self.store.private/'uploads'/('b1-'+intent['generation']+'.json'),journal)
        self.store.api.verify_bytes.return_value=intent['bytes']
        result=self.publisher.reconcile(self.receipt,self.run)
        self.assertEqual(result['file_id'],'original-id')
        self.assertEqual(self.store.put.call_count,1)
        self.store.api.verify_bytes.assert_called_once_with('original-id',intent['sha256'],intent['bytes'])

    def test_foreign_run_refused_before_provider_effect(self):
        foreign=self.root/'FOREIGN.json';durable_new(foreign,dict(self.run_value,cubeplace_contract='foreign'))
        with self.assertRaisesRegex(ValueError,'actual worker binding'):
            self.publisher.publish(self.receipt,foreign)
        self.store.put.assert_not_called()
        self.assertFalse((self.root/'model/provider').exists())

    def provider_download(self):
        proof=self.publisher.publish(self.receipt,self.run)
        archive=next((self.root/'model/provider').glob('*/full_state.tar')).read_bytes()
        def get(file_id,digest,size,output):
            self.assertEqual(file_id,proof['file_id'])
            output.write(archive)
            return len(archive)
        self.store.api.verify_bytes.side_effect=get
        return archive

    def test_fresh_restore_without_local_capsule(self):
        self.provider_download()
        local=self.receipt.parent/read(self.receipt)['object']
        local.unlink()
        restored=self.publisher.restore(self.receipt,self.run)
        self.assertEqual(restored.read_bytes(),b'LOCAL_FULL_STATE_FORMAT_FIXTURE')
        self.assertNotEqual(restored,local)
        self.assertFalse(local.exists())
        self.store.api.verify_bytes.assert_called_once()
        self.assertEqual(self.store.put.call_count,1)

    def test_corrupt_download_never_returns_local_fallback(self):
        archive=self.provider_download()
        def corrupt(file_id,digest,size,output):
            output.write(b'X'+archive[1:]);return len(archive)
        self.store.api.verify_bytes.side_effect=corrupt
        with self.assertRaisesRegex(ValueError,'archive differs'):
            self.publisher.restore(self.receipt,self.run)
        self.assertFalse(list((self.root/'model/restore').glob('*/RESTORED.json')))

    def test_changed_run_rejected_before_download(self):
        self.provider_download()
        self.run.write_text('{}')
        with self.assertRaises(ValueError):self.publisher.restore(self.receipt,self.run)
        self.store.api.verify_bytes.assert_not_called()

    def test_even_sha_verified_archive_rejects_extra_member(self):
        archive=self.provider_download()
        stream=io.BytesIO(archive)
        with tarfile.open(fileobj=stream,mode='a') as tf:
            member=tarfile.TarInfo('../escape');member.size=1
            tf.addfile(member,io.BytesIO(b'x'))
        bad=stream.getvalue();folder=next((self.root/'model/provider').iterdir())
        for filename in ('INTENT.json','PROVIDER.json'):
            path=folder/filename;value=read(path)
            value.update(sha256=hashlib.sha256(bad).hexdigest(),bytes=len(bad))
            path.write_text(json.dumps(value))
        def download(file_id,digest,size,output):output.write(bad);return len(bad)
        self.store.api.verify_bytes.side_effect=download
        with self.assertRaisesRegex(ValueError,'archive members'):
            self.publisher.restore(self.receipt,self.run)
        self.assertFalse(list((self.root/'model/restore').glob('*/RESTORED.json')))
