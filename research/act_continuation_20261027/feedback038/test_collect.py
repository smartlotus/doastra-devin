"""Synthetic local interface checks; no model assets/native/provider calls."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from .collect import Writer,application,decoded,shadow,JOINTS
from .analyze import normalized_hash
from research.act_time_20261021.serving import observation_hash
from research.pusht_act_pool_20261021.portable_unit.vendor_data import observation_numpy


class FakeServing:
    t=2
    def __init__(self,mutate=False):self.queue=[1,2];self.mutate=mutate
    def state(self):return dict(queue=list(self.queue),t=self.t)
    def original_predict(self,batch):
        if self.mutate:self.queue.pop()
        return torch.rand(1,16,2)


class Tests(unittest.TestCase):
    def test_shadow_restores_rng_and_preserves_queue(self):
        toy=FakeServing();before=torch.get_rng_state().clone();events=[]
        result=shadow(toy,{},lambda:None,lambda k,v:events.append(k))
        self.assertEqual(np.asarray(result).shape,(16,2));self.assertEqual(toy.queue,[1,2])
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertEqual(events,['shadow_query_entered','shadow_query_returned'])
        with self.assertRaises(ValueError):shadow(FakeServing(True),{},lambda:None,lambda *a:None)

    def test_guard_refuses_shadow_before_call(self):
        class Refuse(FakeServing):
            def original_predict(self,batch):raise AssertionError('Must not run')
        def guard():raise RuntimeError('STOP')
        with self.assertRaises(RuntimeError):shadow(Refuse(),{},guard,lambda *a:None)

    def test_sent_float32_and_observed_mocap_exactly_bound(self):
        action=decoded([.234,-.456],dict(mean=[.1,.2],std=[.3,.4]))
        self.assertEqual(application(action,dict(mocap_xy=action.astype(float).tolist())),0)
        wrong=action.astype(float);wrong[0]+=1e-5
        with self.assertRaises(ValueError):application(action,dict(mocap_xy=wrong))

    def test_raw_capture_rebuilds_actual_normalized_input_hash(self):
        obs={k:np.arange(224*224*3,dtype=np.uint8).reshape(224,224,3) for k in ('cam_top','cam_side')}
        obs.update({k:float(i)/10 for i,k in enumerate(JOINTS)})
        stats=dict(images=dict(mean=[.1,.2,.3],std=[.2,.3,.4]),state=dict(mean=[0]*5,std=[1]*5))
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as name:
            path=Path(name)/'actual.npz';writer=Writer(name,400000);ref=writer.sample(path,obs)
            with np.load(path,allow_pickle=False) as a:
                batch=observation_numpy({k:a[k] for k in ('cam_top','cam_side')},a['joint_state'],stats)
                actual={k:torch.from_numpy(v[None]) for k,v in batch.items()}
                self.assertEqual(normalized_hash(batch),observation_hash(actual))
            self.assertEqual(ref['path'],'actual.npz')
            with self.assertRaises(RuntimeError):writer.sample(Path(name)/'extra.npz',obs)
            self.assertFalse((Path(name)/'extra.npz').exists())


if __name__=='__main__':unittest.main()
