"""CPU fixtures for real rollout/recorder calls. Never scientific trajectories."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch

from . import recovery_runtime as rt
from . import recovery_evaluation as ev


class FakeBudget:
    def __init__(self, folder):
        self.run=Path(folder);self.c={'digest':'fixture'}
        self.s={'actual':dict(attempts=0,controls=0,queries=0,physics=0,renders=0),'evaluation_completed':{}}
    def tick(self,*a):pass
    def storage(self,*a):pass
    def stopping(self):return False
    def reserve(self,key,counts):
        for k,v in counts.items():self.s['actual'][k]+=v
    def commit(self):pass


class FakeBackend:
    """Visible test pixels and counter-only native functions; no real physics."""
    def __init__(self, initial_success=False):
        self.initial_success=initial_success;self.target=np.asarray([.2,0.])
        self.device=SimpleNamespace(type='cpu')
        self.torch=SimpleNamespace(manual_seed=lambda _:None,cuda=SimpleNamespace(is_available=lambda:False))
        self.ee=1
        model=SimpleNamespace(opt=SimpleNamespace(timestep=.002),body=lambda n:SimpleNamespace(id=0 if n=='T_block' else 1))
        self.env=SimpleNamespace(model=model,data=SimpleNamespace(ncon=0),current_step=0,max_steps=6,
                                 renderer=SimpleNamespace(render=self.render))
        self.mj=SimpleNamespace(mj_step=lambda *a,**k:None,mjtState=SimpleNamespace(mjSTATE_INTEGRATION=0),
            mj_stateSize=lambda *a:1,mj_getState=lambda m,d,state,spec:state.__setitem__(0,self.env.current_step))
        self.env.step=self.step
    def render(self):
        return np.tile(np.arange(224,dtype=np.uint8)[None,:,None],(224,1,3))
    def obs(self):
        x={k:self.env.renderer.render() for k in ('cam_top','cam_side')}
        x.update(dict(zip(('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll'),[.1,.2,.3,.4,.5])))
        return x
    def reset(self,condition,seed):
        self.env.current_step=0;self.obs();return self.obs()
    def truth(self,obs):
        dxy=.01 if self.initial_success else .1
        return dict(dxy=dxy,yaw_error_deg=1.,block_xy=np.asarray([.3,0.]),target_xy=self.target,
                    block_yaw=0.,target_yaw=0.,ee_xy=np.asarray([.1,0.]),joint_state=np.asarray([.1,.2,.3,.4,.5]))
    def step(self,action):
        for _ in range(50):self.mj.mj_step(self.env.model,self.env.data)
        self.env.current_step+=1
        return self.obs(),0.,False,self.env.current_step>=self.env.max_steps,{}
    def close(self):pass


class ProbePolicy(torch.nn.Module):
    def __init__(self):super().__init__();self.calls=0
    def predict_action_chunk(self,batch):
        self.calls+=1;self.last=batch
        return torch.zeros((1,16,2))


class EvaluationTests(unittest.TestCase):
    def test_initial_success_makes_zero_neural_queries_or_controls(self):
        with tempfile.TemporaryDirectory(dir=rt.ROOT/'.runtime') as folder:
            b=FakeBudget(folder);native=ev.NativeRecorder(FakeBackend(True),b,{});p=ProbePolicy()
            row=ev.episode(b,native,p,{},'A','MASK',7101,20271003,ev.conditions()[0])
            self.assertFalse(row['valid']);self.assertFalse(row['success']);self.assertTrue(row['initial_success'])
            self.assertEqual(row['steps'],0);self.assertEqual(p.calls,0)
            self.assertEqual(b.s['actual'],dict(attempts=1,controls=0,queries=0,physics=0,renders=4))
            native.close()

    def test_native_pair_hash_includes_goal_and_detects_drift(self):
        with tempfile.TemporaryDirectory(dir=rt.ROOT/'.runtime') as folder:
            b=FakeBudget(folder);base=FakeBackend();native=ev.NativeRecorder(base,b,{});native.key='fixture'
            native.reset(ev.conditions()[0],20271003);base.target=np.asarray([.21,0.])
            with self.assertRaisesRegex(ValueError,'full initial state/goal differs'):
                native.reset(ev.conditions()[0],20271003)
            native.close()

    def test_real_rollout_counter_and_action_lane_path(self):
        # Use the production rollout function with CPU fake native calls and
        # the actual shared observation/serving adapter. No checkpoint/model is loaded.
        stats={'state':{'mean':[0]*5,'std':[1]*5},'action':{'mean':[.2,0],'std':[1,1]}}
        with tempfile.TemporaryDirectory(dir=rt.ROOT/'.runtime') as folder:
            b=FakeBudget(folder);native=ev.NativeRecorder(FakeBackend(),b,{})
            p=ProbePolicy()
            # Server's default CUDA target is intentionally replaced only for
            # this isolated CPU fixture; production code is untouched.
            from unittest.mock import patch
            original=rt.Server
            def cpu_server(*args,**kw):return original(*args,device='cpu',**kw)
            with patch.object(rt,'Server',side_effect=cpu_server):
                row=ev.episode(b,native,p,stats,'A','MASK',7101,20271003,ev.conditions()[0],max_controls=6)
            self.assertEqual(row['steps'],6);self.assertEqual(p.calls,1)
            self.assertEqual(torch.count_nonzero(p.last['observation.state']).item(),0)
            self.assertEqual(b.s['actual'],dict(attempts=1,controls=6,queries=1,physics=300,renders=16))
            rec=rt.read(next(Path(folder,'evaluation_units').glob('*.json')))
            with np.load(next(Path(folder,'evaluation_units').glob('*.npz'))) as data:
                self.assertEqual(data['normalized_ACT16'].shape,(1,16,2))
                self.assertEqual(rt.sha_array(data['normalized_ACT16']),rec['prediction_provenance']['normalized_ACT16_sha256'])
            self.assertEqual(len(b.s['evaluation_completed']),1);native.close()

    def test_wrong_served_lane_or_first_hit_rejected(self):
        row=dict(steps=6,success=False)
        arrays=dict(action_xy=np.zeros((6,2)),replan_steps=np.asarray([0]),dxy=np.full(7,.1),yaw_error_deg=np.full(7,20.))
        ev.validate_action_receipts(row,arrays,[np.zeros((6,2))])
        with self.assertRaises(ValueError):ev.validate_action_receipts(row,arrays,[np.ones((6,2))])
        arrays['dxy'][2]=.001;arrays['yaw_error_deg'][2]=1
        with self.assertRaisesRegex(ValueError,'First simultaneous success'):ev.validate_action_receipts(row,arrays,[np.zeros((6,2))])

    def test_no_evaluation_seal_before_all_training_endpoints(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir=rt.ROOT/'.runtime') as folder:
            with patch.object(rt,'RUN',Path(folder)):
                with self.assertRaisesRegex(RuntimeError,'All8finaltrainingendpointsrequired'):ev.training_seal()

    def test_full_prediction_transform_catches_wrong_lane_and_tail_shape(self):
        stats={'action':{'mean':[.2,.1],'std':[.3,.4]}}
        pred=np.arange(32,dtype=np.float32).reshape(16,2)/100
        chunk=rt.source_adapter.unnormalize(pred[:6],stats['action']).astype(np.float32)
        ev.validate_predictions([pred],[chunk],stats)
        with self.assertRaisesRegex(ValueError,'transformation differs'):
            ev.validate_predictions([pred],[chunk[::-1]],stats)

    def test_dispatcher_partial_seal_rolls_back_and_rejects_foreign_edits(self):
        from . import evaluation_commit as commit
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir=rt.ROOT/'.runtime') as folder:
            d=Path(folder);dispatcher=d/'run.ps1';dispatcher.write_bytes(b'before');target=d/'protocol.json'
            original=commit.atomic_bytes
            def failure(path,data):
                if Path(path)==target:raise OSError('fixture write failure')
                return original(path,data)
            with patch.object(commit,'atomic_bytes',side_effect=failure):
                with self.assertRaisesRegex(OSError,'fixture write failure'):
                    commit.install_seal(dispatcher,target,b'before',b'after',dict(digest='fixture'))
            self.assertEqual(dispatcher.read_bytes(),b'before');self.assertFalse(target.exists())
            self.assertEqual(rt.read(d/'EVALUATION_SEAL_ROLLBACK.json')['status'],'ROLLED_BACK_NO_EVALUATION')
            dispatcher.write_bytes(b'foreign')
            with self.assertRaisesRegex(ValueError,'unrecognized'):commit.recover_seal(dispatcher,target)

    def test_successful_seal_is_committed_and_byte_exact(self):
        from . import evaluation_commit as commit
        with tempfile.TemporaryDirectory(dir=rt.ROOT/'.runtime') as folder:
            d=Path(folder);dispatcher=d/'run.ps1';dispatcher.write_bytes(b'before');target=d/'protocol.json'
            commit.install_seal(dispatcher,target,b'before',b'after',dict(digest='fixture'))
            self.assertEqual(dispatcher.read_bytes(),b'after')
            self.assertEqual(commit.recover_seal(dispatcher,target),'COMMITTED')
            target.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'identity differs'):commit.recover_seal(dispatcher,target)

    def test_constructor_hooks_count_fixture_calls_and_restore_on_failure(self):
        from unittest.mock import patch
        import mujoco
        original=mujoco.mj_step
        with tempfile.TemporaryDirectory(dir=rt.ROOT/'.runtime') as folder:
            b=FakeBudget(folder)
            def factory():
                mujoco.mj_step(None,None);raise ValueError('fixture constructor failure')
            with patch.object(mujoco,'mj_step',lambda *a:None):
                with self.assertRaisesRegex(ValueError,'fixture constructor failure'):ev.metered_constructor('fixture',factory,b)
            self.assertIs(mujoco.mj_step,original)
            rec=rt.read(next(Path(folder,'constructor_receipts').glob('*.json')))
            self.assertEqual(rec['actual_calls']['physics'],1);self.assertEqual(rec['outcome'],'FAILED')

    def test_partial_hook_install_failure_restores_previously_installed_hook(self):
        first=SimpleNamespace(call='original')
        class RefusesAssignment:
            call='original_second'
            def __setattr__(self,name,value):raise TypeError('fixture second hook assignment denied')
        entered=False
        with self.assertRaisesRegex(TypeError,'second hook assignment denied'):
            with ev.installed_hooks([(first,'call','hooked'),(RefusesAssignment(),'call','second')]):
                entered=True
        self.assertEqual(first.call,'original');self.assertFalse(entered)

    def test_qualification_cannot_accept_shortened_prefix(self):
        row=dict(valid=True,steps=6,actual_native_counts=dict(controls=6,physics=300,renders=16,queries=1))
        ev.validate_qualification(row)
        row.update(steps=3,actual_native_counts=dict(controls=3,physics=150,renders=10,queries=1))
        with self.assertRaisesRegex(RuntimeError,'fixed six-control prefix'):ev.validate_qualification(row)

    def test_completion_requires_final_receipt_budget_cleanup_and_closed_owner(self):
        from . import evaluation_commit as commit
        with tempfile.TemporaryDirectory(dir=rt.ROOT/'.runtime') as folder:
            d=Path(folder);b=FakeBudget(d);b.s.update(status='RUNNING',pending=None,session_open={'pid':1},contract_digest='fixture')
            b.tick=lambda *a:rt.atomic(d/'BUDGET.json',b.s)
            result=dict(status='COMPLETE',contract_digest='fixture',evaluation_protocol_digest='eval')
            cleanup=dict(status='SUCCESS',contract_digest='fixture')
            rt.atomic(d/'RESULT.json',result)
            with self.assertRaises(FileNotFoundError):commit.completion(d)
            commit.commit_completion(d,result,b,cleanup);commit.completion(d)
            b.s['pending']={'key':'unresolved'};rt.atomic(d/'BUDGET.json',b.s)
            with self.assertRaisesRegex(ValueError,'identity differs'):commit.completion(d)


if __name__=='__main__':unittest.main(verbosity=2)
