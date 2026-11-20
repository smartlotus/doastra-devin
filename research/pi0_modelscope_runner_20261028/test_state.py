"""Synthetic standard-library bookkeeping only. No torch or actual model import."""
import json
from pathlib import Path
import tempfile
import unittest
import state


class FakeSmallModel:
    def __init__(self): self.weight=1.; self.moment=0.
    def snapshot(self):
        return {'parameters': {'weight':self.weight}, 'optimizer': {'moment':self.moment},
                'rng': {'fake_cpu_state':7}, 'frozen_hashes': {'base':'synthetic'}}


class FakeSampler:
    def state(self): return {'cursor':1, 'exposure':[1]}


class Transactions(unittest.TestCase):
    def test_coherently_shifted_source_locks_refused(self):
        from runner import validate_source_lock, SOURCE_LOCK_SHA
        project=Path(__file__).resolve().parents[2]
        original=project/'plans/pi0_min_train_20261021/ENVIRONMENT_SOURCE_LOCK.json'
        self.assertEqual(state.sha(original),SOURCE_LOCK_SHA)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            root=Path(temp); canonical=root/'plans/pi0_min_train_20261021'; canonical.mkdir(parents=True)
            assets=root/'assets'; assets.mkdir()
            for target in (canonical,assets):
                (target/'ENVIRONMENT_SOURCE_LOCK.json').write_bytes(original.read_bytes())
            validate_source_lock(root,assets)
            for target in (canonical,assets):
                (target/'ENVIRONMENT_SOURCE_LOCK.json').write_bytes(original.read_bytes()+b' ')
            with self.assertRaises(ValueError): validate_source_lock(root,assets)

    def test_cross_device_optimizer_comparison_preserves_float64(self):
        from worker import compare
        class Tensor:
            shape=(1,)
            def __init__(self,value,device,dtype='float64'): self.value,self.device,self.dtype=value,device,dtype
            def detach(self): return Tensor(self.value,self.device,self.dtype)
            def cpu(self): return Tensor(self.value,'cpu',self.dtype)
            def to(self,*,dtype): return Tensor(self.value,self.device,dtype)
            def is_floating_point(self): return self.dtype.startswith('float')
        class Bool:
            def all(self): return True
        calls=[]
        class Torch:
            float64='float64'; float32='float32'
            @staticmethod
            def isfinite(t): return Bool()
            @staticmethod
            def allclose(a,b,**kwargs):
                assert a.device==b.device=='cpu', 'device mismatch'
                calls.append((a.dtype,b.dtype)); return abs(a.value-b.value)<1e-6
            @staticmethod
            def equal(a,b):
                assert a.device==b.device=='cpu', 'device mismatch'
                return a.value==b.value
        Torch.Tensor=Tensor
        class Numpy: ndarray=type('NoArray',(),{})
        saved,live=Tensor(1.,'cpu'),Tensor(1.+1e-7,'cuda:0')
        compare(saved,live,Torch,Numpy,'state.backend.optimizer.exp_avg')
        self.assertEqual(calls,[('float64','float64')])
        self.assertEqual(live.device,'cuda:0')
        compare(Tensor(2,'cpu','int64'),Tensor(2,'cuda:0','int64'),Torch,Numpy,'state.backend.optimizer.step')
        with self.assertRaises(ValueError):
            compare(Tensor(2,'cpu','int64'),Tensor(3,'cuda:0','int64'),Torch,Numpy,'state.backend.optimizer.step')

    def test_budget_includes_prior_setup_and_closeout(self):
        from runner import effective_deadline
        self.assertEqual(effective_deadline(3000,1000,8200,7200),7000)
        self.assertEqual(effective_deadline(3000,1000,8200,1000),4000)
        with self.assertRaises(ValueError): effective_deadline(6900,1000,8200,7200)
        with self.assertRaises(ValueError): effective_deadline(3000,1000,8300,7200)

    def test_replay_tolerance_excludes_rng_and_sampler(self):
        from worker import compare
        class FakeTorch:
            Tensor=type('NoTensor',(),{})
        class FakeNumpy:
            ndarray=type('NoArray',(),{})
        compare(1.,1.+1e-7,FakeTorch,FakeNumpy,'state.optimizer')
        for path in ('state.backend.rng.cached', 'state.data_state.cached', 'state.counts.value', 'state.schedule.next_lr'):
            with self.assertRaises(ValueError): compare(1.,1.+1e-7,FakeTorch,FakeNumpy,path)
        with self.assertRaises(ValueError): compare(float('nan'),float('nan'),FakeTorch,FakeNumpy)

    def test_boundary_has_schedule_sampler_and_counters(self):
        result=state.boundary(1, {'kind':'SYNTHETIC_TEST_ONLY'}, FakeSmallModel(), FakeSampler(), [], lambda u:u/100.)
        self.assertEqual(result['schedule']['next_update'],2)
        self.assertEqual(result['schedule']['next_lr'],.02)
        self.assertEqual(result['counts'],dict(updates=1, forwards=1, backwards=1, sampled_windows=1))
        self.assertEqual(result['data_state']['cursor'],1)
        self.assertIn('rng',result['backend'])

    def test_commit_readback_and_corruption_refusal(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            path=Path(temp)/'fake.pt'; value={'fake_model_weight':1,'sampler_cursor':1}
            dump=lambda v,f:f.write(json.dumps(v).encode())
            state.commit(path,value,dump,state.read,lambda v:self.assertEqual(v,value))
            self.assertEqual(state.checked(path,state.read),value)
            with self.assertRaises(FileExistsError): state.commit(path,value,dump,state.read,lambda v:None)
            path.write_text('{}')
            with self.assertRaises(ValueError): state.checked(path,state.read)

    def test_failed_readback_never_commits(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            path=Path(temp)/'fake.pt'
            def reject(v): raise ValueError('synthetic validation failure')
            with self.assertRaises(ValueError):
                state.commit(path,{},lambda v,f:f.write(b'{}'),state.read,reject)
            self.assertFalse(path.exists())
            self.assertTrue(path.with_suffix('.pending').exists())


if __name__=='__main__': unittest.main()
