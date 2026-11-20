"""Two point labels, preserved historical draws, and bounded candidate learning.

This module does not launch work. The separately authorized runner owns GPU,
budget, input identities, native evaluation and lifecycle control.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge
from research.baseline_stability import training as base
from research.recovery_learning import training as historical
from research.coupled_learning.training import FourSamplers, feature_pool, optimizer_steps
from research.late_supervision.training import state_digest
from research.masked_terminal_v2.training import _masked_smooth_l1

MODELS=('control_6101','candidate_6101','control_6102','candidate_6102')
STATES=('student636_6101','student636_6102','retention870')


class PointSamplers(historical.FiveSamplers):
    def __init__(self,seed):
        super().__init__(seed,100000,200000,300000,400000)
        self.points=np.random.default_rng(seed+500000)

    @property
    def state(self):
        return {**super().state,'points':deepcopy(self.points.bit_generator.state)}

    @state.setter
    def state(self,value):
        if set(value)!={'original','late','angular','coupled','recovery','points'}:
            raise ValueError('complete six-stream checkpoint required')
        historical.FiveSamplers.state.fset(self,{k:deepcopy(v) for k,v in value.items() if k!='points'})
        self.points.bit_generator.state=deepcopy(value['points'])


def compose(z,y,old,angular,coupled,recovery,points,rng,cfg,*,enabled=True):
    """Consume all old draws, then replace dense slots184:192 only."""
    bz,by,bm=historical.compose(z,y,old,angular,coupled,recovery,rng,cfg,'control')
    if bz.shape!=(384,cfg['feature_dim']) or by.shape!=(384,6,2):
        raise ValueError('historical384-context shape required')
    if not enabled:return bz,by,bm
    if (points['z'].shape!=(2,cfg['feature_dim']) or points['labels'].shape!=(2,6,2)
        or points['masks'].shape!=(2,6,2)):
        raise ValueError('exactly two H6 point inputs required')
    if not bool((points['masks']==1).all()):raise ValueError('all12 point lanes must be executed')
    indices=rng.points.permutation(np.repeat(np.arange(2),4))
    bz[184:192]=points['z'][indices]
    by[184:192]=points['labels'][indices]
    bm[184:192]=points['masks'][indices]
    return bz,by,bm


def train(cfg,contract,run,seed,points,ledger,show):
    """CUDA only. Fixed200 semantic updates; any checkpoint replay is charged."""
    import torch
    if seed not in (6101,6102):raise ValueError('fixed two optimization seeds')
    model=f'candidate_{seed}';run=Path(run)
    identity=f"{contract['digest']}|{model}"
    if (run/'RESULT.json').exists():
        row=common.read_json(run/'RESULT.json');saved,pointer=base.load_checkpoint(run)
        if (row['identity']!=identity or row['endpoint_sha256']!=pointer['sha256']
            or saved['identity']!=identity or saved['step']!=200 or optimizer_steps(saved['optimizer'])!=3800):
            raise ValueError('committed candidate endpoint changed')
        return row
    ledger.tick();torch.set_num_threads(4)
    if not torch.cuda.is_available() or 'RTX 5060' not in torch.cuda.get_device_name(0):
        raise ValueError('required NVIDIA CUDA:0 unavailable; no CPU fallback')
    torch.cuda.set_device(0);device='cuda:0';base.seed_all(seed,torch)
    dense=base.load_pool(cfg['dense_cache'],'train')
    z=torch.as_tensor(dense['z'],device=device);y=torch.as_tensor(dense['labels'],device=device)
    def tensors(value):
        return {k:torch.as_tensor(v,device=device) if k in ('z','labels','masks') else v for k,v in value.items()}
    old=tensors(feature_pool(cfg['old_features']));angular=tensors(feature_pool(cfg['angular_features']))
    coupled=tensors(feature_pool(cfg['coupled_features']))
    recovery=tensors(feature_pool(common.ROOT/'runs/recovery_learning_20261012/features'))
    point=tensors(points)
    head=bridge.build_head(cfg['feature_dim'],{'head':cfg['head']}).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=cfg['train']['lr'],weight_decay=cfg['train']['weight_decay'])
    rng=PointSamplers(seed)
    source,pointer=base.load_checkpoint(cfg['initial'][str(seed)]['run'])
    if pointer['sha256']!=cfg['initial'][str(seed)]['sha256']:raise ValueError('source3600 endpoint changed')
    historical.initialize(source,head,opt,rng,torch)
    init=dict(source_checkpoint_sha256=pointer['sha256'],source_optimizer_steps=optimizer_steps(source['optimizer']),
        source_sampler_sha256=state_digest(source['sampler_rng']),
        restored_four_sampler_sha256=state_digest({k:rng.state[k] for k in source['sampler_rng']}))
    if init['source_sampler_sha256']!=init['restored_four_sampler_sha256']:raise ValueError('source RNG lost')
    if (run/'INITIALIZATION.json').exists() and common.read_json(run/'INITIALIZATION.json')!=init:
        raise ValueError('training initialization identity changed')
    common.write_json(run/'INITIALIZATION.json',init)
    step=0
    if (run/'CHECKPOINT.json').exists():
        saved,_=base.load_checkpoint(run);step=base.restore(saved,head,opt,rng,identity,torch)
        if optimizer_steps(saved['optimizer'])!=3600+step:raise ValueError('optimizer resume count changed')
    if not 0<=step<=200 or ledger.state['optimizer_attempts'][model]<step:
        raise ValueError('checkpoint/charged update count inconsistent')
    loss=None
    try:
        while step<200:
            ledger.reserve_update(model)
            bz,by,bm=compose(z,y,old,angular,coupled,recovery,point,rng,cfg)
            opt.zero_grad(set_to_none=True)
            loss=_masked_smooth_l1(head(bz),by,bm,cfg['train']['beta'])
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite point-correction loss')
            loss.backward();opt.step();step+=1
            if step%25==0 or step==200:base.save_checkpoint(run,head,opt,step,rng,identity,ledger)
            show(model,step,None if loss is None else float(loss.item()))
            ledger.tick()
    except (ledger.Pause,ledger.Exhausted):
        base.save_checkpoint(run,head,opt,step,rng,identity,ledger)
        raise
    saved,pointer=base.load_checkpoint(run)
    if saved['step']!=200 or optimizer_steps(saved['optimizer'])!=3800:raise ValueError('fixed endpoint incomplete')
    row=dict(status='COMPLETE',identity=identity,contract_digest=contract['digest'],model=model,seed=seed,
        updates=200,source_optimizer_steps=3600,endpoint_optimizer_steps=3800,endpoint_sha256=pointer['sha256'],
        optimizer_attempts=ledger.state['optimizer_attempts'][model],initialization=init,
        sampler_sha256=state_digest(saved['sampler_rng']),
        loss=None if loss is None else float(loss.item()),
        mixture=dict(dense=184,old_late=96,angular=48,old_coupled=48,points=8),
        point_contexts=2,independent_reset_ids=1,teacher_action_queries=0)
    common.write_json(run/'RESULT.json',row)
    return row


def decide(rows):
    """A development gate; partial behavior never replaces task success."""
    wanted={(m,s) for m in MODELS for s in STATES}
    if len(rows)!=12 or {(r['model'],r['state_id']) for r in rows}!=wanted:
        raise ValueError('complete fixed12-unit matrix required')
    if any(not r['valid'] for r in rows):raise ValueError('technical failure is not scientific failure')
    ok={(r['model'],r['state_id']):bool(r['success']) for r in rows}
    gain=all(all(ok[f'candidate_{seed}',s] for seed in (6101,6102))
        and any(not ok[f'control_{seed}',s] for seed in (6101,6102)) for s in STATES[:2])
    gain=gain and all(any(not ok[f'control_{seed}',s] for s in STATES[:2]) for seed in (6101,6102))
    loss=any(ok[f'control_{seed}','retention870'] and not ok[f'candidate_{seed}','retention870'] for seed in (6101,6102))
    return dict(reading='point_correction_development_signal' if gain and not loss else 'point_correction_gain_not_established',
        old_coupled_control_only_loss=loss,successes={s:{m:ok[m,s] for m in MODELS} for s in STATES},
        student_behavior='See saved first-H6 effects and full trajectories; no task-threshold substitution',
        independent_confirmation=False,generalization_established=False,novel_method_established=False,
        automatic_downstream=False,scope='two supervised correlated known B states and one known retained skill; fixed recipe only')
