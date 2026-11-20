from pathlib import Path
from copy import deepcopy
import random
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge
from research.baseline_stability import training as base
from research.late_supervision.training import Samplers, state_digest, late_indices
from research.matched_terminal.training import optimizer_steps
from research.f4_learning.dense_cache import load_pool
from research.masked_terminal_v2.training import _masked_smooth_l1
from .runtime import Budget, Paused, progress


class ThreeSamplers(Samplers):
    def __init__(self,seed,late_offset,angular_offset):
        super().__init__(seed,late_offset)
        self.angular = np.random.default_rng(seed+angular_offset)
    @property
    def state(self):
        return {**super().state,'angular':deepcopy(self.angular.bit_generator.state)}
    @state.setter
    def state(self,value):
        if set(value) != {'original','late','angular'}:
            raise ValueError('complete three-stream sampler checkpoint required')
        Samplers.state.fset(self,value)
        self.angular.bit_generator.state=deepcopy(value['angular'])


def initialize(source,head,opt,rng,torch,expected=3200):
    if optimizer_steps(source['optimizer']) != expected or set(source['sampler_rng']) != {'original','late'}:
        raise ValueError('wrong source optimizer counter or missing original/late sampler')
    head.load_state_dict(source['head']);opt.load_state_dict(deepcopy(source['optimizer']))
    random.setstate(source['python_rng']);np.random.set_state(source['numpy_rng']);torch.set_rng_state(source['torch_rng'])
    if torch.cuda.is_available() and source['cuda_rng']:
        torch.cuda.set_rng_state_all(source['cuda_rng'])
    Samplers.state.fset(rng,deepcopy(source['sampler_rng']))


def feature_pool(path):
    path=Path(path)
    receipt=common.read_json(path/'RESULT.json')
    if common.sha256_file(path/'FEATURES.npz') != receipt['feature_sha256']:
        raise ValueError('qualified feature identity changed')
    with np.load(path/'FEATURES.npz',allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def train(cfg,run,seed,arm,*,device='cuda',request_stop_after=None):
    run=Path(run)
    budget=Budget(run,cfg['caps_hours']['train_each'])
    try:
        return _train(cfg,run,seed,arm,budget,device=device,request_stop_after=request_stop_after)
    finally:
        budget.account()


def _train(cfg,run,seed,arm,budget,*,device,request_stop_after):
    import torch
    run=Path(run)
    if request_stop_after is not None and not run.is_relative_to(common.ROOT/'.runtime'):
        raise ValueError('STOP injection only in engineering directory')
    if arm not in ('control','candidate'):
        raise ValueError('unknown arm')
    budget.tick()
    torch.set_num_threads(4);base.seed_all(seed,torch)
    dense=load_pool(cfg['dense_cache'],'train')
    old=feature_pool(cfg['old_features']);angular=feature_pool(run.parent.parent/'features')
    z=torch.as_tensor(dense['z'],device=device);y=torch.as_tensor(dense['labels'],device=device)
    oz=torch.as_tensor(old['z'],device=device);oy=torch.as_tensor(old['labels'],device=device);om=torch.as_tensor(old['masks'],device=device)
    az=torch.as_tensor(angular['z'],device=device);ay=torch.as_tensor(angular['labels'],device=device);am=torch.as_tensor(angular['masks'],device=device)
    head=bridge.build_head(cfg['feature_dim'],{'head':cfg['head']}).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=cfg['train']['lr'],weight_decay=cfg['train']['weight_decay'])
    rng=ThreeSamplers(seed,cfg['train']['late_rng_offset'],cfg['train']['angular_rng_offset'])
    source,pointer=base.load_checkpoint(cfg['initial'][str(seed)]['run'])
    if pointer['sha256'] != cfg['initial'][str(seed)]['sha256']:
        raise ValueError('source checkpoint changed')
    initialize(source,head,opt,rng,torch,cfg['initial'][str(seed)]['optimizer_steps'])
    initial={'source_endpoint_sha256':pointer['sha256'],'head_sha256':state_digest(source['head']),
        'optimizer_sha256':state_digest(source['optimizer']),'source_optimizer_steps':optimizer_steps(source['optimizer']),
        'source_sampler_sha256':state_digest(source['sampler_rng']),'restored_sampler_sha256':state_digest(Samplers.state.fget(rng)),
        'angular_sampler_sha256':state_digest(rng.angular.bit_generator.state)}
    if initial['source_sampler_sha256'] != initial['restored_sampler_sha256']:
        raise ValueError('both source samplers not restored')
    if (run/'INITIALIZATION.json').exists() and common.read_json(run/'INITIALIZATION.json') != initial:
        raise ValueError('initialization identity changed')
    common.write_json(run/'INITIALIZATION.json',initial)
    identity=f"{cfg['digest']}|{arm}|{seed}"
    step=0
    if (run/'CHECKPOINT.json').exists():
        saved,_=base.load_checkpoint(run)
        step=base.restore(saved,head,opt,rng,identity,torch)
        if optimizer_steps(saved['optimizer']) != initial['source_optimizer_steps']+step:
            raise ValueError('resumed optimizer counter mismatch')
    try:
        while step<cfg['train']['updates']:
            budget.tick()
            idx=rng.original.integers(len(z),size=cfg['train']['batch'])
            bz=z[idx].reshape(-1,cfg['feature_dim']).clone();by=y[idx].reshape(-1,6,2).clone();bm=torch.ones_like(by)
            old_idx=late_indices(old['reset_seeds'],rng.late,cfg['train']['candidate_late_contexts'])
            n=len(old_idx);bz[-n:]=oz[old_idx];by[-n:]=oy[old_idx];bm[-n:]=om[old_idx]
            angular_idx=late_indices(angular['reset_seeds'],rng.angular,cfg['train']['angular_contexts'])
            if arm=='candidate':
                n=len(angular_idx);bz[-n:]=az[angular_idx];by[-n:]=ay[angular_idx];bm[-n:]=am[angular_idx]
            opt.zero_grad(set_to_none=True)
            loss=_masked_smooth_l1(head(bz),by,bm,cfg['train']['beta'])
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite N27 masked loss')
            loss.backward();opt.step();step+=1
            if step%cfg['train']['checkpoint_every']==0 or step==cfg['train']['updates']:
                base.save_checkpoint(run,head,opt,step,rng,identity,budget)
            if step%25==0 or step==cfg['train']['updates']:
                progress(run,'N27 matched learning',updates=step,updates_planned=cfg['train']['updates'],seed=seed,arm=arm,loss=float(loss.item()))
            if request_stop_after==step:
                (run/'STOP').write_text('engineering real training STOP\n',encoding='utf-8')
            budget.tick()
    except Paused:
        base.save_checkpoint(run,head,opt,step,rng,identity,budget)
        raise
    finally:
        # Count the unfinished interval even when a load/update raises.
        budget.account()
    saved,pointer=base.load_checkpoint(run)
    if optimizer_steps(saved['optimizer']) != initial['source_optimizer_steps']+step:
        raise ValueError('new optimizer update count mismatch')
    result={'status':'COMPLETE','contract_digest':cfg['digest'],'identity':identity,'seed':seed,'arm':arm,
        'updates':step,'endpoint_sha256':pointer['sha256'],'initialization':initial,
        'source_optimizer_steps':initial['source_optimizer_steps'],'endpoint_optimizer_steps':optimizer_steps(saved['optimizer']),
        'sampler_sha256':state_digest(saved['sampler_rng']),'loss':float(loss.item()),'angular_contexts':cfg['train']['angular_contexts'] if arm=='candidate' else 0}
    common.write_json(run/'RESULT.json',result)
    return result
