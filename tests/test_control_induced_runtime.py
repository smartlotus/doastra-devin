from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from research.skill_recovery import common
from research.control_induced_transfer.runtime import Ledger,Paused,Exhausted,commit,prediction
from test_control_induced_native_entry import FakeEnv,FakeMJ
from types import SimpleNamespace


class Student:
    def __init__(self,fail=False):self.calls=0;self.fail=fail
    def predict(self,window):
        self.calls+=1
        if self.fail:raise RuntimeError('interrupted before prediction commit')
        return np.zeros((6,2),dtype=np.float32)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=common.ROOT/'.runtime',prefix='transfer_cpu_')
        self.root=Path(self.tmp.name);self.root_patch=patch.object(common,'ROOT',self.root);self.root_patch.start()
        self.run=self.root/'run';self.caps={'controls':2,'resets':2,'restores':2,'queries':2}
        self.ledger=Ledger(self.run,'fixture',self.caps)
    def tearDown(self):self.root_patch.stop();self.tmp.cleanup()

    def test_limits_and_exact_ledger_reentry(self):
        self.ledger.reserve('controls');self.ledger.reserve('controls')
        with self.assertRaises(Exhausted):self.ledger.reserve('controls')
        self.assertEqual(Ledger(self.run,'fixture',self.caps).state['controls'],2)
        with self.assertRaises(ValueError):Ledger(self.run,'wrong',self.caps)

    def test_stop_at_unit_boundary_preserves_inflight_unit(self):
        self.ledger.begin('source');(self.run/'STOP').write_text('fixture',encoding='utf-8')
        self.ledger.reserve('controls')
        with self.assertRaises(Paused):self.ledger.boundary()

    def test_committed_unit_is_immutable(self):
        self.ledger.save();commit(self.run,'fixture','a',{'value':1},{'x':np.ones(2)})
        with self.assertRaises(ValueError):commit(self.run,'fixture','a',{'value':2},{'x':np.ones(2)})
        self.assertEqual(common.episode_unit(self.run,'fixture','a')[0],{'value':1})

    def test_cached_prediction_is_not_recomputed(self):
        b=SimpleNamespace(env=FakeEnv(),mj=FakeMJ());s=Student();w=[b.env._obs]*2
        a=prediction(self.run,self.ledger,s,b,w,'a','sha');bb=prediction(self.run,self.ledger,s,b,w,'a','sha')
        self.assertTrue(np.array_equal(a,bb));self.assertEqual(s.calls,1);self.assertEqual(self.ledger.state['queries'],1)

    def test_unknown_forward_is_not_silently_replayed(self):
        b=SimpleNamespace(env=FakeEnv(),mj=FakeMJ());s=Student(fail=True);w=[b.env._obs]*2
        with self.assertRaises(RuntimeError):prediction(self.run,self.ledger,s,b,w,'a','sha')
        s.fail=False
        with self.assertRaisesRegex(ValueError,'unknown uncommitted'):prediction(self.run,self.ledger,s,b,w,'a','sha')
        self.assertEqual(s.calls,1)

    def test_committed_query_survives_crash_before_pending_marker_clear(self):
        b=SimpleNamespace(env=FakeEnv(),mj=FakeMJ());s=Student();w=[b.env._obs]*2
        value=prediction(self.run,self.ledger,s,b,w,'a','sha')
        row,_=common.episode_unit(self.run,'queries','a')
        self.ledger.state['pending_query']={'key':'a','row':row}
        self.ledger.save()  # durable state at the real crash window
        reentered=Ledger(self.run,'fixture',self.caps)
        reentered.reconcile_pending()
        self.assertIsNone(reentered.state['pending_query'])
        self.assertEqual(reentered.state['queries'],1)
        self.assertTrue(np.array_equal(prediction(self.run,reentered,s,b,w,'a','sha'),value))
        self.assertEqual(s.calls,1)

    def test_pending_receipt_identity_mismatch_is_not_cleared(self):
        b=SimpleNamespace(env=FakeEnv(),mj=FakeMJ());s=Student();w=[b.env._obs]*2
        prediction(self.run,self.ledger,s,b,w,'a','sha')
        row,_=common.episode_unit(self.run,'queries','a')
        self.ledger.state['pending_query']={'key':'a','row':dict(row,endpoint_sha256='wrong')}
        self.ledger.save();reentered=Ledger(self.run,'fixture',self.caps)
        with self.assertRaisesRegex(ValueError,'unknown uncommitted'):reentered.reconcile_pending()
        self.assertIsNotNone(reentered.state['pending_query'])
        self.assertEqual(s.calls,1)

    def test_black_camera_fails_before_model_and_query_charge(self):
        b=SimpleNamespace(env=FakeEnv(),mj=FakeMJ());s=Student();w=[b.env._obs]*2
        with self.assertRaisesRegex(ValueError,'camera health'):
            prediction(self.run,self.ledger,s,b,w,'a','sha',{'min_std_uint8':1.,'max_zero_fraction':.99})
        self.assertEqual(s.calls,0);self.assertEqual(self.ledger.state['queries'],0)

    def test_healthy_camera_receipts_bind_cached_prediction(self):
        b=SimpleNamespace(env=FakeEnv(),mj=FakeMJ());s=Student()
        for name in ('cam_top','cam_side'):b.env._obs[name]=np.arange(48,dtype=np.uint8).reshape(4,4,3)
        w=[b.env._obs]*2;rule={'min_std_uint8':1.,'max_zero_fraction':.99}
        prediction(self.run,self.ledger,s,b,w,'a','sha',rule)
        row,_=common.episode_unit(self.run,'queries','a')
        self.assertEqual(row['contract_digest'],'fixture');self.assertTrue(row['camera_receipts'][0]['cam_top']['healthy'])


if __name__=='__main__':unittest.main()
