"""Same 384-context update; only 24 coupled slots change their data source."""
from pathlib import Path
from copy import deepcopy
import random
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.baseline_stability import training as base
from research.coupled_learning.training import FourSamplers,optimizer_steps,feature_pool
from research.late_supervision.training import state_digest,late_indices
from research.f4_learning.dense_cache import load_pool
from research.masked_terminal_v2.training import _masked_smooth_l1
from .runtime import Budget,Paused,progress


class FiveSamplers(FourSamplers):
    def __init__(self,seed,late_offset,angular_offset,coupled_offset,recovery_offset):
        super().__init__(seed,late_offset,angular_offset,coupled_offset)
        self.recovery=np.random.default_rng(seed+recovery_offset)
    @property
    def state(self):return {**super().state,'recovery':deepcopy(self.recovery.bit_generator.state)}
    @state.setter
    def state(self,value):
        if set(value)!={'original','late','angular','coupled','recovery'}:raise ValueError('complete five-stream checkpoint required')
        FourSamplers.state.fset(self,{k:deepcopy(value[k]) for k in ('original','late','angular','coupled')})
        self.recovery.bit_generator.state=deepcopy(value['recovery'])


def initialize(source,head,opt,rng,torch):
    if optimizer_steps(source['optimizer'])!=3600 or set(source['sampler_rng'])!={'original','late','angular','coupled'}:
        raise ValueError('matched actual3600-step four-stream source required')
    head.load_state_dict(source['head']);opt.load_state_dict(deepcopy(source['optimizer']))
    random.setstate(source['python_rng']);np.random.set_state(source['numpy_rng']);torch.set_rng_state(source['torch_rng'])
    if torch.cuda.is_available() and source['cuda_rng']:torch.cuda.set_rng_state_all(source['cuda_rng'])
    FourSamplers.state.fset(rng,deepcopy(source['sampler_rng']))


def recovery_indices(seeds,rng,n=24):
    unique=np.unique(seeds)
    if len(unique)!=2 or n%2:raise ValueError('two episode-balanced recovery paths required')
    groups=[np.flatnonzero(seeds==s) for s in unique]
    indices=np.concatenate([g[rng.integers(len(g),size=n//2)] for g in groups])
    return indices[rng.permutation(n)]


def compose(z,y,old,angular,coupled,recovery,rng,cfg,arm):
    import torch
    if arm not in ('control','candidate'):raise ValueError('unknown arm')
    if cfg['train']['batch']!=64:raise ValueError('384 fixed contexts required')
    idx=rng.original.integers(len(z),size=64)
    bz=z[idx].reshape(-1,cfg['feature_dim']).clone();by=y[idx].reshape(-1,6,2).clone();bm=torch.ones_like(by)
    oi=late_indices(old['reset_seeds'],rng.late,192)
    ai=late_indices(angular['reset_seeds'],rng.angular,96)
    ci=rng.coupled.integers(len(coupled['z']),size=48)
    ri=recovery_indices(recovery['reset_seeds'],rng.recovery,24)
    # Retain N30's complete draws, including overwritten tails. The control
    # update is its original candidate mixture; only24 final slots differ.
    bz[192:288]=old['z'][oi[:96]];by[192:288]=old['labels'][oi[:96]];bm[192:288]=old['masks'][oi[:96]]
    bz[288:336]=angular['z'][ai[:48]];by[288:336]=angular['labels'][ai[:48]];bm[288:336]=angular['masks'][ai[:48]]
    bz[336:]=coupled['z'][ci];by[336:]=coupled['labels'][ci];bm[336:]=coupled['masks'][ci]
    if arm=='candidate':
        bz[360:]=recovery['z'][ri];by[360:]=recovery['labels'][ri];bm[360:]=recovery['masks'][ri]
    return bz,by,bm


def train(cfg,run,seed,arm,*,device='cuda',request_stop_after=None):
    run=Path(run);budget=Budget(run,cfg['caps_hours']['train_each'])
    try:return _train(cfg,run,seed,arm,budget,device,request_stop_after)
    finally:budget.account()


def _train(cfg,run,seed,arm,budget,device,request_stop_after):
    import torch
    if not 1<=cfg['train']['updates']<=200:raise ValueError('fixed maximum200 updates')
    if request_stop_after is not None and not run.is_relative_to(common.ROOT/'.runtime'):raise ValueError('engineering STOP only')
    budget.tick();torch.set_num_threads(4);base.seed_all(seed,torch)
    dense=load_pool(cfg['dense_cache'],'train');z=torch.as_tensor(dense['z'],device=device);y=torch.as_tensor(dense['labels'],device=device)
    def tensors(path):
        pool=feature_pool(path)
        return {k:torch.as_tensor(v,device=device) if k in ('z','labels','masks') else v for k,v in pool.items()}
    old=tensors(cfg['old_features']);angular=tensors(cfg['angular_features'])
    coupled=tensors(cfg['coupled_features']);recovery=tensors(run.parent.parent/'features')
    head=bridge.build_head(cfg['feature_dim'],{'head':cfg['head']}).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=cfg['train']['lr'],weight_decay=cfg['train']['weight_decay'])
    rng=FiveSamplers(seed,cfg['train']['late_rng_offset'],cfg['train']['angular_rng_offset'],cfg['train']['coupled_rng_offset'],400000)
    source,pointer=base.load_checkpoint(cfg['initial'][str(seed)]['run'])
    if pointer['sha256']!=cfg['initial'][str(seed)]['sha256']:raise ValueError('source endpoint changed')
    initialize(source,head,opt,rng,torch)
    init={'source_endpoint_sha256':pointer['sha256'],'source_optimizer_steps':3600,
        'head_sha256':state_digest(source['head']),'optimizer_sha256':state_digest(source['optimizer']),
        'source_sampler_sha256':state_digest(source['sampler_rng']),
        'restored_source_sampler_sha256':state_digest({k:rng.state[k] for k in source['sampler_rng']}),
        'recovery_initial_sampler_sha256':state_digest(rng.recovery.bit_generator.state)}
    if init['source_sampler_sha256']!=init['restored_source_sampler_sha256']:raise ValueError('source streams lost')
    if (run/'INITIALIZATION.json').exists() and common.read_json(run/'INITIALIZATION.json')!=init:raise ValueError('initialization drift')
    common.write_json(run/'INITIALIZATION.json',init);identity=f"{cfg['digest']}|{arm}|{seed}";step=0;loss=None
    if (run/'CHECKPOINT.json').exists():
        saved,_=base.load_checkpoint(run);step=base.restore(saved,head,opt,rng,identity,torch)
        if optimizer_steps(saved['optimizer'])!=3600+step:raise ValueError('resumed optimizer count')
    try:
        while step<cfg['train']['updates']:
            budget.tick();bz,by,bm=compose(z,y,old,angular,coupled,recovery,rng,cfg,arm)
            opt.zero_grad(set_to_none=True);loss=_masked_smooth_l1(head(bz),by,bm,cfg['train']['beta'])
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite N33 loss')
            loss.backward();opt.step();step+=1
            if step%cfg['train']['checkpoint_every']==0 or step==cfg['train']['updates']:base.save_checkpoint(run,head,opt,step,rng,identity,budget)
            if step%25==0 or step==cfg['train']['updates']:progress(run,'N33 matched recovery learning',updates=step,updates_planned=cfg['train']['updates'],seed=seed,arm=arm,loss=float(loss.item()))
            if request_stop_after==step:(run/'STOP').write_text('native N33 STOP\n',encoding='utf-8')
            budget.tick()
    except Paused:
        base.save_checkpoint(run,head,opt,step,rng,identity,budget);raise
    saved,pointer=base.load_checkpoint(run)
    if optimizer_steps(saved['optimizer'])!=3600+step:raise ValueError('actual optimizer count')
    result={'status':'COMPLETE','contract_digest':cfg['digest'],'identity':identity,'seed':seed,'arm':arm,'updates':step,
        'source_optimizer_steps':3600,'endpoint_optimizer_steps':3600+step,'endpoint_sha256':pointer['sha256'],
        'initialization':init,'sampler_sha256':state_digest(saved['sampler_rng']),'loss':None if loss is None else float(loss.item()),
        'mixture':{'dense':192,'old_late':96,'angular':48,'old_coupled':48 if arm=='control' else 24,'recovery':0 if arm=='control' else 24}}
    common.write_json(run/'RESULT.json',result);return result
