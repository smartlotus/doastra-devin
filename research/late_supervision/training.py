"""Matched source optimizer, ordinary loss, two persistent sampler streams."""
from pathlib import Path
import hashlib,random
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.baseline_stability import training as base
from research.f4_learning.dense_cache import load_pool
from research.p1_closeout.runtime import Budget,Paused,progress

class Samplers:
    def __init__(self,seed,offset):self.original=np.random.default_rng(seed);self.late=np.random.default_rng(seed+offset)
    @property
    def bit_generator(self):return self
    @property
    def state(self):return {'original':self.original.bit_generator.state,'late':self.late.bit_generator.state}
    @state.setter
    def state(self,s):self.original.bit_generator.state=s['original'];self.late.bit_generator.state=s['late']

def state_digest(value):
    import torch
    h=hashlib.sha256()
    def visit(x):
        if isinstance(x,dict):
            for key in sorted(x,key=str):h.update(str(key).encode());visit(x[key])
        elif isinstance(x,(tuple,list)):
            for item in x:visit(item)
        elif torch.is_tensor(x):
            a=x.detach().cpu().numpy();h.update(str(a.dtype).encode());h.update(repr(a.shape).encode());h.update(a.tobytes())
        else:h.update(repr(x).encode())
    visit(value);return h.hexdigest()

def late_indices(seeds,rng,n):
    unique=np.unique(seeds);episodes=rng.integers(len(unique),size=n);out=np.empty(n,dtype=np.int64)
    for i,seed in enumerate(unique):
        positions=np.flatnonzero(episodes==i);choices=np.flatnonzero(seeds==seed)
        out[positions]=choices[rng.integers(len(choices),size=len(positions))]
    return out

def train(cfg,run,seed,arm,*,device='cuda',pool=None,late_pool=None,pause_after=None):
    import torch
    run=Path(run);budget=Budget(run,cfg['caps_hours']['train_each']);budget.tick();torch.set_num_threads(4);base.seed_all(seed,torch)
    dense=load_pool(cfg['dense_cache'],'train') if pool is None else pool
    if late_pool is None:
        path=run.parent.parent/'features/FEATURES.npz';receipt=common.read_json(path.parent/'RESULT.json')
        if common.sha256_file(path)!=receipt['feature_sha256']:raise ValueError('N15 feature cache drift')
        with np.load(path,allow_pickle=False) as d:late_pool={k:d[k] for k in d.files}
    z=torch.as_tensor(dense['z'],device=device);y=torch.as_tensor(dense['labels'],device=device)
    late_z=torch.as_tensor(late_pool['z'],device=device);late_y=torch.as_tensor(late_pool['labels'],device=device)
    if z.ndim!=3 or z.shape[1]!=6 or y.shape!=(len(z),6,6,2):raise ValueError('N15 original dense group shape')
    if late_z.shape[1]!=z.shape[-1] or late_y.shape!=(len(late_z),6,2):raise ValueError('N15 late feature/target shape')
    head=bridge.build_head(z.shape[-1],{'head':cfg['head']}).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=cfg['train']['lr'],weight_decay=cfg['train']['weight_decay'])
    rng=Samplers(seed,cfg['train']['late_rng_offset']);identity=f"{cfg['digest']}|{arm}|{seed}";step=0
    source,item=base.load_checkpoint(cfg['initial'][str(seed)]['run'])
    if source['step']!=cfg['initial'][str(seed)]['step'] or item['sha256']!=cfg['initial'][str(seed)]['sha256']:raise ValueError('N15 original endpoint drift')
    original={'source_endpoint_sha256':item['sha256'],'head_sha256':state_digest(source['head']),'optimizer_sha256':state_digest(source['optimizer']),'source_step':source['step']}
    if (run/'INITIALIZATION.json').exists() and common.read_json(run/'INITIALIZATION.json')!=original:raise ValueError('N15 initialization drift')
    common.write_json(run/'INITIALIZATION.json',original)
    if (run/'CHECKPOINT.json').exists():
        saved,_=base.load_checkpoint(run);step=base.restore(saved,head,opt,rng,identity,torch)
    else:
        head.load_state_dict(source['head']);opt.load_state_dict(source['optimizer'])
        random.setstate(source['python_rng']);np.random.set_state(source['numpy_rng']);torch.set_rng_state(source['torch_rng'])
        if torch.cuda.is_available() and source['cuda_rng']:torch.cuda.set_rng_state_all(source['cuda_rng'])
        rng.original.bit_generator.state=source['sampler_rng']
    try:
        while step<cfg['train']['updates']:
            budget.tick();idx=rng.original.integers(len(z),size=cfg['train']['batch'])
            batch_z=z[idx].reshape(-1,z.shape[-1]).clone();batch_y=y[idx].reshape(-1,6,2).clone()
            chosen=late_indices(late_pool['reset_seeds'],rng.late,cfg['train']['candidate_late_contexts'])
            if arm=='candidate':
                n=len(chosen);batch_z[-n:]=late_z[chosen];batch_y[-n:]=late_y[chosen]
            elif arm!='control':raise ValueError('N15 unknown arm')
            opt.zero_grad(set_to_none=True);prediction=head(batch_z)
            loss=torch.nn.functional.smooth_l1_loss(prediction,batch_y,beta=cfg['train']['beta'])
            if not torch.isfinite(loss):raise FloatingPointError('N15 nonfinite ordinary loss')
            loss.backward();opt.step();step+=1
            if step%cfg['train']['checkpoint_every']==0 or step==cfg['train']['updates']:base.save_checkpoint(run,head,opt,step,rng,identity,budget)
            if step%25==0 or step==cfg['train']['updates']:progress(run,'N15 ordinary continuation',updates=step,updates_planned=cfg['train']['updates'],seed=seed,arm=arm,loss=float(loss.item()))
            budget.tick()
            if pause_after is not None and step==pause_after:raise Paused('isolated matched continuation pause')
    except Paused:
        base.save_checkpoint(run,head,opt,step,rng,identity,budget);raise
    head.eval()
    with torch.inference_mode():
        late_mae=float((head(late_z)-late_y).abs().mean().item())
    _,item=base.load_checkpoint(run)
    result={'status':'COMPLETE','contract_digest':cfg['digest'],'identity':identity,'seed':seed,'arm':arm,'updates':step,'total_updates':original['source_step']+step,
        'endpoint_sha256':item['sha256'],'initialization':original,'late_normalized_mae':late_mae,'scope':'fixed-endpoint ordinary fit; not closed-loop learning proof'}
    budget.tick();common.write_json(run/'RESULT.json',result);return result
