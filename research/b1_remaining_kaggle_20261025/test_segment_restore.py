"""Real two-process CPU fixture; not ACT/CUDA qualification."""
import copy
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch
from .segment_backend import restore_state
from research.pusht_formal_act_20261024.portable_unit import state


class Stream:
    def __init__(self): self.rng=np.random.default_rng(39);self.trace=[]
    def state(self):return copy.deepcopy(dict(rng=self.rng.bit_generator.state,sample_trace=self.trace))
    def restore(self,v):self.rng.bit_generator.state=copy.deepcopy(v['rng']);self.trace=copy.deepcopy(v['sample_trace'])
    def draw(self):
        x=self.rng.normal(size=(4,3));self.trace.append(x.tolist());return torch.tensor(x,dtype=torch.float32)


def build(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1)
    p=torch.nn.Linear(3,1);return p,torch.optim.AdamW(p.parameters(),lr=1e-4),Stream()


def step(p,o,s):
    o.zero_grad();x=s.draw()
    target=torch.rand(4,1)+random.random()+float(np.random.rand())
    loss=((p(x)-target)**2).mean();loss.backward();o.step();return float(loss.detach())


def payload(p,o,s):
    return dict(identity='fixture',platform={'device':'CPU_FIXTURE'},stats={},recipe={},
        precision='fp32',scheduler=None,scaler=None,step=len(s.trace),sampled_windows=4*len(s.trace),
        model=copy.deepcopy(p.state_dict()),optimizer=copy.deepcopy(o.state_dict()),
        sampler=s.state(),rng=state.rng())


def worker(mode,root):
    p,o,s=build(44 if mode=='continuous' else 99)
    if mode=='continuous':
        step(p,o,s);state.save(root/'split.pt',payload(p,o,s))
    else:
        v=torch.load(root/'split.pt',map_location='cpu',weights_only=False)
        restore_state(v,p,o,s,identity='fixture',platform={'device':'CPU_FIXTURE'},stats={},recipe={})
    loss=step(p,o,s)
    (root/(mode+'.json')).write_text(json.dumps(dict(loss=loss,fingerprint=state.fingerprint(payload(p,o,s)))))


class RestoreTests(unittest.TestCase):
    def test_actual_fresh_process_next_update(self):
        with tempfile.TemporaryDirectory(dir='.runtime') as d:
            root=Path(d).resolve()
            for mode in ('continuous','restored'):
                subprocess.run([sys.executable,'-B','-m',__name__,mode,str(root)],check=True,timeout=90)
            self.assertEqual(json.loads((root/'continuous.json').read_text()),
                             json.loads((root/'restored.json').read_text()))

    def test_identity_and_sampler_cursor_rejected(self):
        p,o,s=build(44);step(p,o,s);v=payload(p,o,s)
        for bad in (dict(v,identity='wrong'),dict(v,sampled_windows=0),dict(v,step=2,sampled_windows=8)):
            with self.assertRaises(ValueError):
                restore_state(bad,p,o,s,identity='fixture',platform={'device':'CPU_FIXTURE'},stats={},recipe={})


if __name__=='__main__':
    if len(sys.argv)==3:worker(sys.argv[1],Path(sys.argv[2]))
    else:unittest.main()
