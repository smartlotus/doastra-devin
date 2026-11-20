"""Actual serialization/optimizer paths and adversarial P2 input-contract tests."""
import copy
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from . import recovery_runtime as rt
from .source_dataset import SourceDataset
from research import short01_act_data_20261017 as adapter


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundles=[rt.read(rt.REPORT/f'P2_SOURCE_BUNDLE_{n}.json') for n in ('A_DDPM100_FTE','B_SIMULATION_EXPERT')]

    def test_same_pair_stream_including_serialized_resume(self):
        for arm in ('FULL','MASK'):
            stream=rt.sampler([10,20,30],7101,arm)
            draws=stream.draw(16)
            if arm=='FULL':reference=draws
            else:self.assertEqual(draws,reference)
            saved=copy.deepcopy(stream.state());wanted=stream.draw(16)
            other=rt.sampler([10,20,30],999,arm);other.restore(saved)
            self.assertEqual(wanted,other.draw(16))

    def test_real_source_batches_equal_serving_and_tail_padding(self):
        names=('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll')
        original_manifest=rt.read(rt.ROOT/'reports/fte_paper_act_baseline_20261017/ACT_DATA_MANIFEST.json')
        for bundle in self.bundles:
            for split in ('train','validation'):
                full=SourceDataset(bundle,split,'FULL');mask=SourceDataset(bundle,split,'MASK')
                idx=[(0,0),(0,full.rows[0]['steps']-1)]
                x=full.batch_numpy(idx);y=mask.batch_numpy(idx)
                for k in x:
                    if k!='observation.state':np.testing.assert_array_equal(x[k],y[k])
                self.assertEqual(int(x['action_is_pad'][-1].sum()),15)
                a=full.arrays[0];obs={cam:a[cam][0] for cam in ('cam_top','cam_side')}
                obs.update(dict(zip(names,a['joint_state'][0])))
                for arm,batch in [('FULL',x),('MASK',y)]:
                    served=rt.observation(obs,bundle['stats'],arm)
                    for k in served:np.testing.assert_array_equal(served[k],batch[k][0])
                if bundle['source_id']=='A_DDPM100_FTE':
                    original=adapter.Dataset(original_manifest,split).batch_numpy(idx)
                    for k in x:np.testing.assert_array_equal(original[k],x[k])

    def test_served_chunk6_and_mask_enter_actual_policy_call(self):
        class Probe(torch.nn.Module):
            def predict_action_chunk(self,batch):
                self.last=batch
                return torch.zeros((1,16,2))
        b=self.bundles[0];ds=SourceDataset(b,'train','FULL');a=ds.arrays[0]
        obs={cam:a[cam][0] for cam in ('cam_top','cam_side')}
        obs.update(dict(zip(('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll'),a['joint_state'][0])))
        for arm in ('FULL','MASK'):
            p=Probe();server=rt.Server(p,b['stats'],arm,device='cpu');actions=server.chunk([obs])
            self.assertEqual(actions.shape,(6,2));self.assertEqual(len(server.chunks),1)
            self.assertEqual(torch.count_nonzero(p.last['observation.state']).item()==0,arm=='MASK')

    def test_real_optimizer_rng_and_checkpoint_resume(self):
        torch.manual_seed(17);random.seed(17);np.random.seed(17)
        model=torch.nn.Sequential(torch.nn.Linear(5,8),torch.nn.Dropout(.2),torch.nn.Linear(8,2))
        opt=torch.optim.AdamW(model.parameters(),lr=1e-3);sched=torch.optim.lr_scheduler.StepLR(opt,2)
        stream=rt.sampler([20,31],77,'FULL')
        def update():
            draws=stream.draw(4);x=torch.rand(4,5);target=torch.rand(4,2)
            opt.zero_grad();loss=(model(x)-target).square().mean();loss.backward();opt.step();sched.step()
            return draws,loss.detach().item()
        update()
        with tempfile.TemporaryDirectory(dir=rt.ROOT/'.runtime') as folder:
            path=Path(folder)/'checkpoint.pt';state=rt.payload(1,model,opt,sched,stream,'fixture','fixture')
            rec=rt.save_checkpoint(path,state)
            draws1,loss1=update();expected=rt.fingerprint(rt.payload(2,model,opt,sched,stream,'fixture','fixture'))
            rt.restore(path,model,opt,sched,stream,rec['sha256'],1)
            draws2,loss2=update();actual=rt.fingerprint(rt.payload(2,model,opt,sched,stream,'fixture','fixture'))
            self.assertEqual(draws1,draws2);self.assertEqual(loss1,loss2);self.assertEqual(actual,expected)
            with self.assertRaises(ValueError):rt.restore(path,model,opt,sched,stream,'bad',1)

    def test_budget_retains_pending_and_limits(self):
        c=dict(digest='fixture',inherited=dict(spent_s={'preparation':0.,'training':0.,'evaluation':0.,'audit':0.},actual={'updates':2}),
               caps=dict(total_s=60,stage_s={'preparation':60,'training':60,'evaluation':60,'audit':60},actual={'updates':3}))
        with tempfile.TemporaryDirectory(dir=rt.ROOT/'.runtime') as folder:
            b=rt.Budget(c,Path(folder));b.reserve('one',dict(updates=1));saved=rt.read(b.path)
            self.assertEqual(saved['actual']['updates'],3);self.assertEqual(saved['pending']['key'],'one')
            with self.assertRaises(RuntimeError):b.reserve('two',dict(updates=1))
            b.commit()
            with self.assertRaises(RuntimeError):b.reserve('three',dict(updates=1))

    def test_entry_accepts_prepared_once_and_clean_paused_only(self):
        rt.validate_entry(dict(status='PREPARED',pending=None,session_open=None),False)
        rt.validate_entry(dict(status='PAUSED',pending=None,session_open=None),True)
        for state in ['RUNNING','COMPLETE','INCOMPLETE','TRAINING_COMPLETE']:
            for resume in [False,True]:
                with self.assertRaises(RuntimeError):rt.validate_entry(dict(status=state,pending=None,session_open=None),resume)
        with self.assertRaises(RuntimeError):rt.validate_entry(dict(status='PAUSED',pending={'key':'unknown'},session_open=None),True)


if __name__=='__main__':unittest.main(verbosity=2)
