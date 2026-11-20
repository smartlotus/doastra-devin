from pathlib import Path
import random, numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.baseline_stability import training as base
from research.f4_learning.dense_cache import load_pool
from research.late_supervision.training import state_digest,Samplers
from research.p1_closeout.runtime import Budget,Paused,progress

def train(cfg,run,seed,arm='candidate',*,device='cuda',pause_after=None):
    import torch
    run=Path(run);budget=Budget(run,cfg['caps_hours']['train_each']);budget.tick();base.seed_all(seed,torch)
    dense=load_pool(cfg['dense_cache'],'train');features=run.parent.parent/'features/FEATURES.npz'
    receipt=common.read_json(features.parent/'RESULT.json')
    if common.sha256_file(features)!=receipt['feature_sha256']:raise ValueError('N20 feature drift')
    with np.load(features,allow_pickle=False) as d:late={k:d[k] for k in d.files}
    z=torch.as_tensor(dense['z'],device=device);y=torch.as_tensor(dense['labels'],device=device);lz=torch.as_tensor(late['z'][-1:],device=device);ly=torch.as_tensor(late['labels'][-1:],device=device);mask=torch.as_tensor(late['masks'][-1:],device=device)
    head=bridge.build_head(z.shape[-1],{'head':cfg['head']}).to(device);opt=torch.optim.AdamW(head.parameters(),lr=cfg['train']['lr'],weight_decay=cfg['train']['weight_decay'])
    if arm=='control':source,source_ptr=base.load_checkpoint(cfg['controls'][f'control_{seed}']['run'])
    else:source,source_ptr=base.load_checkpoint(cfg['initial'][str(seed)]['run'])
    head.load_state_dict(source['head']);opt.load_state_dict(source['optimizer'])
    random.setstate(source['python_rng']);np.random.set_state(source['numpy_rng']);torch.set_rng_state(source['torch_rng']);rng=Samplers(seed,100000)
    identity=f"{cfg['digest']}|{arm}|{seed}";step=0
    if arm=='control':
        ptr=base.save_checkpoint(run,head,opt,200,rng,identity,budget)
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'identity':identity,'seed':seed,'arm':arm,'updates':200,'endpoint_sha256':ptr['sha256'],'mask_valid_lanes':6,
            'source_head_sha256':state_digest(source['head']),'optimizer_source_sha256':state_digest(source['optimizer'])}
        common.write_json(run/'RESULT.json',result);return result
    if (run/'CHECKPOINT.json').exists():saved,_=base.load_checkpoint(run);step=base.restore(saved,head,opt,rng,identity,torch)
    try:
        while step<cfg['train']['updates']:
            budget.tick();idx=rng.original.integers(len(z),size=cfg['train']['batch']);bz=z[idx].reshape(-1,z.shape[-1]).clone();by=y[idx].reshape(-1,6,2).clone();bm=torch.ones_like(by)
            late_idx=rng.late.integers(len(lz),size=cfg['train']['candidate_late_contexts']);n=len(late_idx);bz[-n:]=lz[late_idx];by[-n:]=ly[late_idx];bm[-n:]=mask.expand(n,-1,-1)
            opt.zero_grad(set_to_none=True);prediction=head(bz);loss=((prediction-by).abs().clamp_min(0)**2*bm).sum()/bm.sum()
            if not torch.isfinite(loss):raise FloatingPointError('N20 nonfinite masked loss')
            loss.backward();opt.step();step+=1
            if step%cfg['train']['checkpoint_every']==0 or step==cfg['train']['updates']:base.save_checkpoint(run,head,opt,step,rng,identity,budget)
            if step%25==0:progress(run,'N20 masked terminal training',updates=step,updates_planned=cfg['train']['updates'],seed=seed,loss=float(loss.item()))
            budget.tick()
            if pause_after is not None and step==pause_after:raise Paused('N20 masked training pause')
    except Paused:base.save_checkpoint(run,head,opt,step,rng,identity,budget);raise
    _,ptr=base.load_checkpoint(run);result={'status':'COMPLETE','contract_digest':cfg['digest'],'identity':identity,'seed':seed,'updates':step,'endpoint_sha256':ptr['sha256'],'mask_valid_lanes':5,
        'source_head_sha256':state_digest(source['head']),'optimizer_source_sha256':state_digest(source['optimizer'])}
    common.write_json(run/'RESULT.json',result);return result
