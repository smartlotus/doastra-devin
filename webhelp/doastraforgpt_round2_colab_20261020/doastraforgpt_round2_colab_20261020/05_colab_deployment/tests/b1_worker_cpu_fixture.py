"""Synthetic CPU worker integration fixture, never cloud/ACT qualification evidence."""
import sys,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from cubeplace_unit import worker,model_backend
from portable_unit.manifest import read

root,run,mode=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
prepared=read(Path(__file__).resolve().parents[1]/"b1_r2_preparation_v1/CONTRACT.json")
outer=dict(contract_id="CPU_FIXTURE_ONLY",runtime={},assets=[],
           qualification=dict(seed=886102,max_seconds=300,max_updates=200,required_optimizer_calls=3,run_name="run"),
           budget=dict(min_free_bytes=1,max_output_bytes=16*1024**3,checkpoint_reserve_bytes=1024**2))
worker.load_inputs=lambda root,formal:(outer,prepared)
worker.qualify_environment=lambda root,m:dict(fixture="SYNTHETIC_CPU_NOT_ACT_OR_CLOUD")
worker.basis=lambda *args:"CPU_FIXTURE_BASIS"
worker.profile=lambda:dict(fixture=True,gpu_executed=False)

class Data:
    rows=[dict(id="a",frames=3),dict(id="b",frames=4)]
    def sample(self,rng,count,return_trace=False):
        indices=[(int(e),int(rng.integers(self.rows[e]["frames"]))) for e in rng.integers(2,size=count)]
        trace=[dict(episode_id=self.rows[e]["id"],episode_index=e,start_frame=t,branch="uniform") for e,t in indices]
        return (indices,trace) if return_trace else indices
worker.dataset=lambda *args,**kw:Data()

def construct(c,seed,qualification):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=torch.nn.Linear(2,4)
    return model,torch.optim.AdamW(model.parameters(),lr=.001)
model_backend.construct=construct

def update(model,opt,ds,stream):
    opt.zero_grad();x=torch.tensor(stream.draw(),dtype=torch.float32)
    loss=(model(x)+torch.rand(4,4)).square().mean();loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
    opt.step()
    return dict(loss=float(loss.detach()),gradient_norm=float(norm),elapsed_s=.01,sampled_windows=4)
model_backend.update=update
cp=read(run/"QUALIFICATION_STAGE1.json")["split_receipt"] if mode=="qualify-resume" else None
worker.work(root,run,mode,checkpoint=cp)

