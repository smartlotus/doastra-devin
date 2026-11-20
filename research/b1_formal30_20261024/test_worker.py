"""Exercise prospective production control flow with explicit simulated computation."""
from pathlib import Path
import contextlib
import io
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'reports/branch1_fresh120_prepare_20261023/training_snapshot'))
from .cubeplace_unit import worker as w
from .persistence import PersistenceUnknown


class Boundary:
    def __init__(self,base):self.base=base;self.inflight=False;self.closeout_only=False;self.calls=0
    def ensure(self):self.calls+=1


class WorkerTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(temp.cleanup)
        self.root=Path(temp.name);self.run=self.root/'campaign';self.base=self.root/'exchange';self.base.mkdir()
        self.boundary=Boundary(self.base)
        self.item=dict(id='dose30_seed886101',seed=886101,dose=30)
        self.outer=dict(status='BUDGET_FROZEN',contract_id='outer',budget=dict(
            checkpoint_every_updates=1000,max_cloud_lag_seconds=60,min_free_bytes=1,max_output_bytes=10**10),
            execution_scope=dict(status='EXACT_MODEL_SCOPE_FROZEN',allowed_model_ids=[self.item['id']]))
        self.contract=dict(contract_id='cube',stats={},experiment=dict(campaign_id='campaign',model_order=[self.item]*6))
        self.qual=self.root/'qualification.json';w.atomic(self.qual,dict(status='PASS',basis='basis',platform={}))
        self.checkpoints=Mock();self.checkpoints.publish.return_value={'file_id':'actual-test-provider'}
        self.factory=Mock(return_value=self.checkpoints)
        self.stack=contextlib.ExitStack();self.addCleanup(self.stack.close)
        def bind(name,*args,**kwargs):return self.stack.enter_context(patch.object(w,name,*args,**kwargs))
        bind('load_inputs',return_value=(self.outer,self.contract));bind('qualify_environment',return_value={})
        bind('basis',return_value='basis');bind('budget_check');bind('process_identity',return_value=dict(pid=1,created_epoch=1,boot_id='fixture'))
        self.stack.enter_context(patch.object(w.backend,'construct',return_value=(object(),object())))
        bind('dataset',return_value=object())
        self.stack.enter_context(patch.object(w.backend,'SamplingStream',return_value=object()))
        self.stack.enter_context(patch.object(w.vendor_model,'tensor_digest',return_value='initial'))
        self.stack.enter_context(patch.object(w.vendor_model,'validation',return_value=0.5))
        self.stack.enter_context(patch.object(w.backend,'capsule',side_effect=lambda step,*args:dict(step=step)))
        self.stack.enter_context(patch.object(w.common_state,'save',side_effect=self.save))
        self.stack.enter_context(patch.object(w.store,'capacity_check',return_value={'reserve_bytes':10000,'used_output_bytes':0}))
        self.calls=0
        self.stack.enter_context(patch.object(w.backend,'update',side_effect=self.compute))

    def save(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(str(value).encode())

    def compute(self,*args):
        self.assertTrue(self.boundary.inflight)
        self.calls+=1
        if self.calls==2:(self.base/'STOP').touch()
        return dict(loss=1.0)

    def execute(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return w.work(self.root,self.run,'train',self.item['id'],qualification=self.qual,
                          checkpoint_factory=self.factory,boundary=self.boundary)

    def test_real_control_path_stops_after_two_updates_and_provider_save(self):
        self.execute();status=w.read(self.run/'STATUS.json')
        self.assertEqual((status['event'],status['step'],status['drive_confirmed_step']),('PAUSED',2,2))
        self.assertEqual(self.calls,2);self.assertEqual(self.checkpoints.publish.call_count,2)
        self.assertEqual(self.checkpoints.require.call_count,2)
        self.assertFalse(self.boundary.inflight)

    def test_initial_unknown_publication_does_not_start_optimizer(self):
        self.checkpoints.publish.side_effect=PersistenceUnknown('fixture')
        with self.assertRaises(PersistenceUnknown):self.execute()
        status=w.read(self.run/'STATUS.json')
        self.assertEqual(status['event'],'PERSISTENCE_UNKNOWN');self.assertIsNone(status['last_committed_receipt'])
        self.assertEqual(self.calls,0);self.assertFalse((self.run/'TERMINAL.json').exists())

    def test_stop_during_renewal_is_saved_before_clean_pause(self):
        def ensure(): (self.base/'STOP').touch()
        self.boundary.ensure=ensure
        self.execute();status=w.read(self.run/'STATUS.json')
        self.assertEqual((status['event'],status['step']),('PAUSED',0));self.assertEqual(self.calls,0)
        self.assertEqual(self.checkpoints.publish.call_count,2)

    def test_unknown_save_during_boundary_stop_is_not_clean_pause(self):
        self.boundary.ensure=lambda:(self.base/'STOP').touch()
        self.checkpoints.publish.side_effect=[{'file_id':'initial'},PersistenceUnknown('fixture')]
        with self.assertRaises(PersistenceUnknown):self.execute()
        status=w.read(self.run/'STATUS.json')
        self.assertEqual(status['event'],'PERSISTENCE_UNKNOWN');self.assertEqual(status['drive_confirmed_step'],0)
        self.assertEqual(self.calls,0)

    def test_missing_actual_adapter_refused_before_run_creation(self):
        with self.assertRaises(ValueError):w.work(self.root,self.run,'train',self.item['id'])
        self.assertFalse(self.run.exists())

    def test_rejected_exchange_preserves_capsule_without_claiming_clean_resume(self):
        from .runtime import ExchangeStopped
        self.boundary.ensure=Mock(side_effect=ExchangeStopped('fixture rejected T1'))
        self.execute();status=w.read(self.run/'STATUS.json')
        self.assertEqual(status['event'],'PAUSED_EXCHANGE_UNRESOLVED')
        self.assertFalse(status['clean_resume_proven'])
        self.assertEqual(status['drive_confirmed_step'],0)
        self.assertEqual(self.checkpoints.publish.call_count,2)

    def test_load_state_uses_fresh_provider_capsule_with_original_store(self):
        # Original B1 store lacks receipt_metadata; exercise the exact imported closure.
        src=self.root/'saved.pt';src.write_bytes(b'fixture')
        receipt=w.store.commit(src,self.root/'checkpoints',dict(identity='fixture',step=1,platform={}))
        original=receipt.parent/w.read(receipt)['object'];original.unlink()
        fresh=self.root/'fresh_provider.pt';fresh.write_bytes(b'verified fixture')
        self.checkpoints.restore.return_value=fresh
        torch=Mock();torch.load.return_value={'step':1}
        with patch.dict(sys.modules,{'torch':torch}):
            value=w.load_state(receipt,'fixture',{},self.checkpoints,self.root/'RUN.json')
        self.assertEqual(value,{'step':1})
        torch.load.assert_called_once_with(fresh,map_location='cpu',weights_only=False)
        self.checkpoints.restore.assert_called_once_with(receipt,self.root/'RUN.json')
