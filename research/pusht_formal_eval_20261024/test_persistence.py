"""Local provider fixture only; no cloud or native calls."""
import tempfile
import unittest
from pathlib import Path
import tarfile
import time
from types import SimpleNamespace
from .design import specification
from .ledger import durable_new, file_sha
from .persistence import EpisodePublisher, FILES
from research.pusht_formal_act_20261024.tests.test_persistence import FixtureStore
from research.pusht_formal_act_20261024.portable_unit.provider_persistence import Publisher, PersistenceUncertain


class EpisodePersistenceTests(unittest.TestCase):
    def setUp(self):
        scratch=Path(__file__).resolve().parents[2]/'.runtime/formal_eval_20261024_tests'
        scratch.mkdir(parents=True,exist_ok=True)
        temp=tempfile.TemporaryDirectory(dir=scratch);self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        c=specification();c['status']='FROZEN_MODEL_INPUTS_BOUND';c['model_bindings']={}
        for dose in (24,96):
            for seed in (7101,7102):
                key=f'{dose}_{seed}'
                c['model_bindings'][key]=dict(model_id=key,dose=dose,seed=seed,step=5000,
                    checkpoint_sha256='a'*64,tensor_fingerprint='b'*64,normalization_sha256='c'*64)
        self.store=FixtureStore(self.root/'private')
        self.adapter=EpisodePublisher(self.root/'run',c,Publisher(self.store,{'parent_id':'LOCAL_FIXTURE_PARENT'}))
        self.unit=next(iter(self.adapter.ledger.units.values()))
        self.adapter.ledger.open(self.unit['id']);self.d=self.adapter.ledger.directory(self.unit['id'])

    def test_open_and_result_archive_verified(self):
        result=self.adapter.publish_open(self.d/'OPEN.json',self.unit)
        self.assertEqual(result['sha256'],file_sha(self.d/'OPEN.json'))
        durable_new(self.d/'OPEN_PROVIDER.json',result)
        for name in FILES:
            if not (self.d/name).exists():durable_new(self.d/name,self.unit if name=='RESULT.json' else {'fixture':True})
        receipt=self.adapter.publish_unit(self.d,self.unit)
        self.assertEqual(receipt['sha256'],file_sha(self.d/'EPISODE.tar'))
        with tarfile.open(self.d/'EPISODE.tar') as archive:self.assertEqual(set(archive.getnames()),set(FILES))

    def test_response_loss_reconciles_get_only_and_never_reuploads(self):
        self.store.fail_after_upload=True
        with self.assertRaises(PersistenceUncertain):self.adapter.publish_open(self.d/'OPEN.json',self.unit)
        with self.assertRaises(FileExistsError):self.adapter.publish_open(self.d/'OPEN.json',self.unit)
        self.assertEqual(self.store.calls.count('put'),1)
        receipt=self.adapter.reconcile(self.unit,'OPEN')
        self.assertEqual(receipt['reconciliation'],'GET_ONLY_ORIGINAL_STABLE_ID')
        self.assertEqual(self.store.calls.count('put'),1)
        self.assertEqual(self.adapter.ledger.state(self.unit['id']),'UNKNOWN_OPEN_NO_REPLAY')

    def test_changed_original_cannot_reconcile(self):
        self.adapter.publish_open(self.d/'OPEN.json',self.unit)
        (self.d/'OPEN.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'intent differs'):self.adapter.reconcile(self.unit,'OPEN')

    def test_new_local_folder_cannot_reuse_original_provider_open(self):
        self.adapter.publish_open(self.d/'OPEN.json',self.unit)
        second=EpisodePublisher(self.root/'other',self.adapter.ledger.contract,self.adapter.publisher)
        second.ledger.open(self.unit['id'])
        with self.assertRaisesRegex(ValueError,'Original provider journal exists'):
            second.publish_open(second.ledger.directory(self.unit['id'])/'OPEN.json',self.unit)
        self.assertEqual(self.store.calls.count('put'),1)

    def test_get_reconcile_never_invokes_credential_exchange(self):
        self.adapter.publish_open(self.d/'OPEN.json',self.unit)
        access=self.root/'access.json';durable_new(access,{'expires_at_epoch':time.time()+300})
        def forbidden():raise AssertionError('Credential exchange is a separate stage')
        boundary=SimpleNamespace(access=access,inflight=False,ensure=forbidden)
        self.adapter.publisher.boundary=boundary
        self.adapter.reconcile(self.unit,'OPEN')
        self.assertFalse(boundary.inflight)
        self.assertEqual(self.store.calls.count('put'),1)

    def complete_fixture(self):
        opened=self.adapter.publish_open(self.d/'OPEN.json',self.unit)
        durable_new(self.d/'OPEN_PROVIDER.json',opened)
        for name in FILES:
            if not (self.d/name).exists():
                durable_new(self.d/name,dict(self.unit,outcome='FAILURE',success=False) if name=='RESULT.json' else {'fixture':True})
        self.store.fail_after_upload=True
        with self.assertRaises(PersistenceUncertain):self.adapter.publish_unit(self.d,self.unit)

    def test_completed_result_recovery_commits_without_replay(self):
        self.complete_fixture()
        durable_new(self.d/'ERROR.json',{'error_type':'PersistenceUncertain'})
        self.assertEqual(self.adapter.recover_completed(self.unit),'FAILURE')
        self.assertEqual(self.store.calls.count('put'),2)
        with self.assertRaisesRegex(ValueError,'unresolved OPEN'):
            self.adapter.recover_completed(self.unit)

    def test_changed_evidence_keeps_completed_upload_uncommitted(self):
        self.complete_fixture()
        (self.d/'EVENTS.jsonl').write_text('changed')
        with self.assertRaisesRegex(ValueError,'archive member differs|evidence changed'):
            self.adapter.recover_completed(self.unit)
        self.assertEqual(self.adapter.ledger.state(self.unit['id']),'UNKNOWN_OPEN_NO_REPLAY')

    def test_json_publish_never_leaves_partial_or_overwrites(self):
        path=self.d/'ATOMIC.json'
        with self.assertRaises(ValueError):durable_new(path,{'invalid':float('nan')})
        self.assertFalse(path.exists())
        durable_new(path,{'original':True});original=path.read_bytes()
        with self.assertRaises(FileExistsError):durable_new(path,{'replacement':True})
        self.assertEqual(path.read_bytes(),original)


if __name__=='__main__':unittest.main()
