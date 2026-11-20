"""Matched N30 exposure plus root-balanced corrective/replay supplementary contexts."""
from copy import deepcopy
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.baseline_stability import training as base
from research.coupled_learning import training as n30
from research.recovery_learning.training import initialize
from research.coupled_learning.training import feature_pool,optimizer_steps
from research.masked_terminal_v2.training import _masked_smooth_l1
from research.late_supervision.training import state_digest
from research.p1_closeout.runtime import progress
from . import config,models,selection
from .runtime import Paused,Exhausted
from .storage import StorageLow

class SupplementSamplers(n30.FourSamplers):
    def __init__(self,seed):
        super().__init__(seed,100000,200000,300000)
        self.supplement=np.random.default_rng(seed+500000);self.supplement_cursor=0
    @property
    def state(self):
        return {**super().state,'supplement':deepcopy(self.supplement.bit_generator.state),'supplement_cursor':self.supplement_cursor}
    @state.setter
    def state(self,value):
        if set(value)!={'original','late','angular','coupled','supplement','supplement_cursor'}:raise ValueError('complete supplementary sampler state required')
        n30.FourSamplers.state.fset(self,{k:deepcopy(v) for k,v in value.items() if k not in ('supplement','supplement_cursor')})
        self.supplement.bit_generator.state=deepcopy(value['supplement']);self.supplement_cursor=int(value['supplement_cursor'])

def compose(z,y,old,angular,coupled,pool,rng,cfg):
    import torch
    bz,by,bm=n30.compose(z,y,old,angular,coupled,rng,cfg,'candidate')
    if bz.shape!=(384,266):raise ValueError('original384-context exposure required')
    uniforms=rng.supplement.random(96);order=rng.supplement.permutation(96)
    ix,_=selection.balanced_indices(pool['groups'],96,rng.supplement_cursor,uniforms,order)
    rng.supplement_cursor+=96
    return tuple(torch.cat([a,pool[name][ix]],dim=0) for a,name in ((bz,'z'),(by,'labels'),(bm,'masks')))

def ordinary_groups(c):
    return np.concatenate([np.full(x['groups']*6,x['reset_seed'],dtype=np.int64) for x in c['ordinary_replay']['episodes']])

def train_all(c,ledger,correction):
    complete={}
    for model in c['models']:
        folder=ledger.run/'training'/model;done=folder/'RESULT.json'
        if done.exists():
            row=common.read_json(done);models.endpoint(folder,row['endpoint_sha256'],3800)
            if row['contract_digest']!=c['digest']:raise ValueError('foreign trained endpoint')
            complete[model]=row
    if len(complete)==len(c['models']):return complete
    import torch
    ledger.phase('training');cfg=c['historical_training'];torch.set_num_threads(4)
    if not torch.cuda.is_available() or 'RTX 5060' not in torch.cuda.get_device_name(0):raise ValueError('required CUDA:0 absent')
    torch.cuda.set_device(0)
    dense=base.load_pool(cfg['dense_cache'],'train')
    z=torch.as_tensor(dense['z'],device='cuda:0');y=torch.as_tensor(dense['labels'],device='cuda:0')
    def tensors(p):return {k:torch.as_tensor(v,device='cuda:0') if k in ('z','labels','masks') else v for k,v in p.items()}
    old=tensors(feature_pool(cfg['old_features']));angular=tensors(feature_pool(cfg['angular_features']));coupled=tensors(feature_pool(cfg['coupled_features']))
    corrective=tensors(correction)
    ordinary=dict(z=z.reshape(-1,266),labels=y.reshape(-1,6,2),masks=torch.ones_like(y.reshape(-1,6,2)),groups=ordinary_groups(c))
    if len(ordinary['groups'])!=len(ordinary['z']):raise ValueError('ordinary root ordering differs from dense cache')
    outputs=dict(complete)
    for model in c['models']:
        folder=ledger.run/'training'/model;done=folder/'RESULT.json'
        if model in complete:continue
        ledger.boundary();seed=int(model.split('_')[1]);base.seed_all(seed,torch)
        head=bridge.build_head(266,{'head':cfg['head']}).to('cuda:0')
        opt=torch.optim.AdamW(head.parameters(),lr=cfg['train']['lr'],weight_decay=cfg['train']['weight_decay'])
        rng=SupplementSamplers(seed);source_info=c['initial'][str(seed)]
        source,pointer=models.endpoint(config.ROOT/source_info['run'],source_info['sha256'],3600)
        initialize(source,head,opt,rng,torch)
        if state_digest(source['sampler_rng'])!=state_digest({k:rng.state[k] for k in source['sampler_rng']}):raise ValueError('source four-stream restoration differs')
        identity=c['digest']+'|'+model;step=0
        if (folder/'CHECKPOINT.json').exists():
            saved,_=base.load_checkpoint(folder);step=base.restore(saved,head,opt,rng,identity,torch)
        if not 0<=step<=200 or optimizer_steps(opt.state_dict())!=3600+step:raise ValueError('optimizer/update cursor mismatch')
        loss=None;pool=corrective if model.startswith('candidate_') else ordinary
        try:
            head.train()
            while step<200:
                ledger.update(model);bz,by,bm=compose(z,y,old,angular,coupled,pool,rng,cfg)
                opt.zero_grad(set_to_none=True);loss=_masked_smooth_l1(head(bz),by,bm,cfg['train']['beta'])
                if not torch.isfinite(loss):raise ValueError('nonfinite matched training loss')
                loss.backward();opt.step();step+=1
                if step%25==0:base.save_checkpoint(folder,head,opt,step,rng,identity,ledger)
                progress(ledger.run,'paired root-balanced updates',model=model,updates=step,updates_planned=200,loss=float(loss.item()))
                ledger.boundary()
        except (Paused,Exhausted,StorageLow):
            base.save_checkpoint(folder,head,opt,step,rng,identity,ledger);raise
        saved,pointer=base.load_checkpoint(folder)
        if saved['step']!=200 or optimizer_steps(saved['optimizer'])!=3800:raise ValueError('fixed final endpoint incomplete')
        row=dict(status='COMPLETE',contract_digest=c['digest'],model=model,seed=seed,updates=200,source_optimizer_steps=3600,
            endpoint_optimizer_steps=3800,endpoint_sha256=pointer['sha256'],source_checkpoint_sha256=source_info['sha256'],
            sampler_sha256=state_digest(saved['sampler_rng']),supplementary_draws=rng.supplement_cursor,
            mixture=dict(dense=192,old_late=96,angular=48,coupled=48,supplement=96),
            supplementary_roots=int(len(np.unique(pool['groups']))),final_loss=float(loss.item()) if loss is not None else None)
        common.write_json(done,row);outputs[model]=row;del head,opt;torch.cuda.empty_cache()
    return outputs
