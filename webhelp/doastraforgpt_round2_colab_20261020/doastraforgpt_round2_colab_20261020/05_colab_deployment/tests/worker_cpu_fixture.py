"""Isolated worker control-path fixture; synthetic CPU work is not ACT/GPU qualification."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import random
import numpy as np
import torch
from portable_unit import train_worker as worker
from portable_unit import vendor_act
from portable_unit.manifest import read,sha
from portable_unit.dataset_adapter import Sampler

root,run,mode=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
package=Path(worker.__file__).parent
manifest=dict(line_id="fixture",data={},stats={},episodes=[],runtime={},
              experiment=dict(optimization_seeds=[7]),
              budget=dict(qualification_max_seconds_per_attempt=45,min_free_bytes=1,
                          checkpoint_reserve_bytes=1024**2,max_output_bytes=32*1024**2),
              assets=[dict(relative_path="portable_unit/"+p.name,sha256=sha(p)) for p in package.glob("*.py")])
worker.verify=lambda root:manifest
worker.validate_selection=lambda m:None
worker.check_stats=lambda root,m:None
worker.qualify_environment=lambda root,m:{"test":"synthetic_CPU_not_ACT_or_Colab"}

def construct(root,m,seed,dose):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=torch.nn.Linear(2,1)
    opt=torch.optim.AdamW(model.parameters(),lr=.01)
    sched=torch.optim.lr_scheduler.StepLR(opt,1,.9)
    stream=Sampler([dict(condition="home",steps=3),dict(condition="target_x_p030",steps=4)],seed)
    return model,opt,sched,None,stream

def update(model,opt,sched,ds,stream,guard):
    guard();opt.zero_grad()
    x=torch.tensor(stream.draw(4),dtype=torch.float32)
    loss=(model(x)+torch.rand(4,1)).square().mean()
    loss.backward();opt.step();sched.step()
    return dict(loss=float(loss.detach()),elapsed_s=.01,drawn_windows=4)

worker.construct=construct
vendor_act.update=update
checkpoint=read(run/"QUALIFICATION_STAGE1.json")["split_receipt"] if mode=="qualify-resume" else None
worker.run(root,run,mode,None,checkpoint=checkpoint)

