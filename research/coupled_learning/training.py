from pathlib import Path
from copy import deepcopy
import random
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.baseline_stability import training as base
from research.angular_supervision.training import ThreeSamplers,feature_pool,optimizer_steps
from research.late_supervision.training import state_digest,late_indices
from research.f4_learning.dense_cache import load_pool
from research.masked_terminal_v2.training import _masked_smooth_l1
from .runtime import Budget,Paused,progress

class FourSamplers(ThreeSamplers):
    def __init__(self,seed,late_offset,angular_offset,coupled_offset):
        super().__init__(seed,late_offset,angular_offset);self.coupled=np.random.default_rng(seed+coupled_offset)
    @property
    def state(self):return {**super().state,'coupled':deepcopy(self.coupled.bit_generator.state)}
    @state.setter
    def state(self,value):
        if set(value)!={'original','late','angular','coupled'}:raise ValueError('complete four-stream checkpoint required')
        ThreeSamplers.state.fset(self,{k:value[k] for k in ('original','late','angular')})
        self.coupled.bit_generator.state=deepcopy(value['coupled'])

def initialize(source,head,opt,rng,torch):
    if optimizer_steps(source['optimizer'])!=3400 or set(source['sampler_rng'])!={'original','late','angular'}:
        raise ValueError('matched3400-step three-stream source required')
    head.load_state_dict(source['head']);opt.load_state_dict(deepcopy(source['optimizer']))
    random.setstate(source['python_rng']);np.random.set_state(source['numpy_rng']);torch.set_rng_state(source['torch_rng'])
    if torch.cuda.is_available() and source['cuda_rng']:torch.cuda.set_rng_state_all(source['cuda_rng'])
    ThreeSamplers.state.fset(rng,deepcopy(source['sampler_rng']))

def compose(z,y,old,angular,coupled,rng,cfg,arm):
    import torch
    idx=rng.original.integers(len(z),size=cfg['train']['batch'])
    bz=z[idx].reshape(-1,cfg['feature_dim']).clone();by=y[idx].reshape(-1,6,2).clone();bm=torch.ones_like(by)
    oi=late_indices(old['reset_seeds'],rng.late,192)
    bz[-192:]=old['z'][oi];by[-192:]=old['labels'][oi];bm[-192:]=old['masks'][oi]
    ai=late_indices(angular['reset_seeds'],rng.angular,96)
    bz[-96:]=angular['z'][ai];by[-96:]=angular['labels'][ai];bm[-96:]=angular['masks'][ai]
    ci=rng.coupled.integers(len(coupled['z']),size=48)
    if arm=='candidate':
        bz[-48:]=coupled['z'][ci];by[-48:]=coupled['labels'][ci];bm[-48:]=coupled['masks'][ci]
    return bz,by,bm

def train(cfg,run,seed,arm,*,device='cuda',request_stop_after=None):
    run=Path(run);budget=Budget(run,cfg['caps_hours']['train_each'])
    try:return _train(cfg,run,seed,arm,budget,device,request_stop_after)
    finally:budget.account()

def _train(cfg,run,seed,arm,budget,device,request_stop_after):
    import torch
    if arm not in ('control','candidate'):raise ValueError('unknown arm')
    if request_stop_after is not None and not run.is_relative_to(common.ROOT/'.runtime'):raise ValueError('native STOP only')
    budget.tick();torch.set_num_threads(4);base.seed_all(seed,torch)
    dense=load_pool(cfg['dense_cache'],'train');z=torch.as_tensor(dense['z'],device=device);y=torch.as_tensor(dense['labels'],device=device)
    def tensors(path):
        pool=feature_pool(path)
        return {k:torch.as_tensor(v,device=device) if k in ('z','labels','masks') else v for k,v in pool.items()}
    old=tensors(cfg['old_features']);angular=tensors(cfg['angular_features']);coupled=tensors(run.parent.parent/'features')
    head=bridge.build_head(cfg['feature_dim'],{'head':cfg['head']}).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=cfg['train']['lr'],weight_decay=cfg['train']['weight_decay'])
    rng=FourSamplers(seed,cfg['train']['late_rng_offset'],cfg['train']['angular_rng_offset'],cfg['train']['coupled_rng_offset'])
    source,pointer=base.load_checkpoint(cfg['initial'][str(seed)]['run'])
    if pointer['sha256']!=cfg['initial'][str(seed)]['sha256']:raise ValueError('source endpoint changed')
    initialize(source,head,opt,rng,torch)
    init={'source_endpoint_sha256':pointer['sha256'],'head_sha256':state_digest(source['head']),'optimizer_sha256':state_digest(source['optimizer']),
        'source_optimizer_steps':3400,'source_sampler_sha256':state_digest(source['sampler_rng']),
        'restored_source_sampler_sha256':state_digest({k:rng.state[k] for k in ('original','late','angular')}),
        'coupled_initial_sampler_sha256':state_digest(rng.coupled.bit_generator.state)}
    if init['source_sampler_sha256']!=init['restored_source_sampler_sha256']:raise ValueError('source sampler lost')
    if (run/'INITIALIZATION.json').exists() and common.read_json(run/'INITIALIZATION.json')!=init:raise ValueError('initialization drift')
    common.write_json(run/'INITIALIZATION.json',init);identity=f"{cfg['digest']}|{arm}|{seed}";step=0
    if (run/'CHECKPOINT.json').exists():
        saved,_=base.load_checkpoint(run);step=base.restore(saved,head,opt,rng,identity,torch)
        if optimizer_steps(saved['optimizer'])!=3400+step:raise ValueError('resumed update count')
    try:
        while step<cfg['train']['updates']:
            budget.tick();bz,by,bm=compose(z,y,old,angular,coupled,rng,cfg,arm)
            opt.zero_grad(set_to_none=True);loss=_masked_smooth_l1(head(bz),by,bm,cfg['train']['beta'])
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite N30 masked loss')
            loss.backward();opt.step();step+=1
            if step%cfg['train']['checkpoint_every']==0 or step==cfg['train']['updates']:base.save_checkpoint(run,head,opt,step,rng,identity,budget)
            if step%25==0 or step==cfg['train']['updates']:progress(run,'N30 matched coupled learning',updates=step,updates_planned=cfg['train']['updates'],seed=seed,arm=arm,loss=float(loss.item()))
            if request_stop_after==step:(run/'STOP').write_text('native N30 STOP\n',encoding='utf-8')
            budget.tick()
    except Paused:
        base.save_checkpoint(run,head,opt,step,rng,identity,budget);raise
    saved,pointer=base.load_checkpoint(run)
    if optimizer_steps(saved['optimizer'])!=3400+step:raise ValueError('actual new optimizer updates')
    result={'status':'COMPLETE','contract_digest':cfg['digest'],'identity':identity,'seed':seed,'arm':arm,'updates':step,
        'source_optimizer_steps':3400,'endpoint_optimizer_steps':3400+step,'endpoint_sha256':pointer['sha256'],
        'initialization':init,'sampler_sha256':state_digest(saved['sampler_rng']),'loss':float(loss.item()),
        'mixture':{'dense':192,'old_late':96,'old_angular':96 if arm=='control' else 48,'coupled':0 if arm=='control' else 48}}
    common.write_json(run/'RESULT.json',result);return result
