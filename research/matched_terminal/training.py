from pathlib import Path
from copy import deepcopy
import random
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.baseline_stability import training as base
from research.late_supervision.training import Samplers,state_digest,late_indices
from research.f4_learning.dense_cache import load_pool
from research.masked_terminal_v2.training import _masked_smooth_l1
from research.p1_closeout.runtime import Budget,progress,Paused

def optimizer_steps(payload):
    values={int(v['step'].item()) for v in payload['state'].values()}
    if len(values)!=1:raise ValueError('inconsistent AdamW step counters')
    return next(iter(values))

def initialize(source,head,opt,rng,torch):
    head.load_state_dict(source['head']);opt.load_state_dict(deepcopy(source['optimizer']))
    random.setstate(source['python_rng']);np.random.set_state(source['numpy_rng']);torch.set_rng_state(source['torch_rng'])
    if torch.cuda.is_available() and source['cuda_rng']:torch.cuda.set_rng_state_all(source['cuda_rng'])
    rng.original.bit_generator.state=deepcopy(source['sampler_rng'])

def train(cfg,run,seed,*,device='cuda',request_stop_after=None):
    import torch
    run=Path(run)
    if request_stop_after is not None and not run.is_relative_to(common.ROOT/'.runtime'):raise ValueError('STOP injection only in isolated engineering run')
    budget=Budget(run,cfg['caps_hours']['train_each']);budget.tick();torch.set_num_threads(4);base.seed_all(seed,torch)
    dense=load_pool(cfg['dense_cache'],'train');feature=run.parent.parent/'features/FEATURES.npz'
    feature_receipt=common.read_json(feature.parent/'RESULT.json')
    if common.sha256_file(feature)!=feature_receipt['feature_sha256']:raise ValueError('qualified feature file changed')
    with np.load(feature,allow_pickle=False) as f:late={k:f[k] for k in f.files}
    z=torch.as_tensor(dense['z'],device=device);y=torch.as_tensor(dense['labels'],device=device)
    lz=torch.as_tensor(late['z'],device=device);ly=torch.as_tensor(late['labels'],device=device);lm=torch.as_tensor(late['masks'],device=device)
    head=bridge.build_head(cfg['feature_dim'],{'head':cfg['head']}).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=cfg['train']['lr'],weight_decay=cfg['train']['weight_decay'])
    source,p=base.load_checkpoint(cfg['initial'][str(seed)]['run'])
    if p['sha256']!=cfg['initial'][str(seed)]['sha256']:raise ValueError('source endpoint changed')
    expected=cfg['retained_controls'][f'control_{seed}']['initialization']
    initial={'source_endpoint_sha256':p['sha256'],'head_sha256':state_digest(source['head']),
        'optimizer_sha256':state_digest(source['optimizer']),'source_step':source['step']}
    if initial!=expected:raise ValueError('N18/N23 source model/optimizer mismatch')
    rng=Samplers(seed,cfg['train']['late_rng_offset']);initialize(source,head,opt,rng,torch)
    initial.update(original_sampler_sha256=state_digest(rng.original.bit_generator.state),
        source_optimizer_step=optimizer_steps(source['optimizer']),late_sampler_sha256=state_digest(rng.late.bit_generator.state))
    ip=run/'INITIALIZATION.json'
    if ip.exists() and common.read_json(ip)!=initial:raise ValueError('initialization receipt changed')
    common.write_json(ip,initial);identity=f"{cfg['digest']}|candidate|{seed}";step=0
    if (run/'CHECKPOINT.json').exists():saved,_=base.load_checkpoint(run);step=base.restore(saved,head,opt,rng,identity,torch)
    try:
        while step<cfg['train']['updates']:
            budget.tick();idx=rng.original.integers(len(z),size=cfg['train']['batch'])
            bz=z[idx].reshape(-1,cfg['feature_dim']).clone();by=y[idx].reshape(-1,6,2).clone();bm=torch.ones_like(by)
            chosen=late_indices(late['reset_seeds'],rng.late,cfg['train']['candidate_late_contexts']);n=len(chosen)
            bz[-n:]=lz[chosen];by[-n:]=ly[chosen];bm[-n:]=lm[chosen]
            opt.zero_grad(set_to_none=True);loss=_masked_smooth_l1(head(bz),by,bm,cfg['train']['beta'])
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite matched masked loss')
            loss.backward();opt.step();step+=1
            if step%cfg['train']['checkpoint_every']==0 or step==cfg['train']['updates']:base.save_checkpoint(run,head,opt,step,rng,identity,budget)
            if step%25==0 or step==cfg['train']['updates']:progress(run,'N23 matched candidate',updates=step,updates_planned=cfg['train']['updates'],seed=seed,loss=float(loss.item()))
            if request_stop_after==step:(run/'STOP').write_text('engineering-only requested STOP\n',encoding='utf-8')
            budget.tick()
    except Paused:
        base.save_checkpoint(run,head,opt,step,rng,identity,budget);raise
    saved,p=base.load_checkpoint(run)
    if optimizer_steps(saved['optimizer'])!=initial['source_optimizer_step']+step:raise ValueError('actual optimizer updates mismatch')
    result={'status':'COMPLETE','contract_digest':cfg['digest'],'identity':identity,'seed':seed,'updates':step,
        'total_updates':source['step']+step,'endpoint_sha256':p['sha256'],'initialization':initial,
        'original_optimizer_steps':initial['source_optimizer_step'],'endpoint_optimizer_steps':optimizer_steps(saved['optimizer']),
        'dense_groups':len(z),'loss':float(loss.item())}
    common.write_json(run/'RESULT.json',result);return result
