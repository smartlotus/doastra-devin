"""Paired offline development fit; no physics, teacher actions or dataset admission."""
from copy import deepcopy
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import time
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge, cycle_control
from research.baseline_stability import training as base
from research.recovery_learning import training as historical
from research.student636_points import PointSamplers
from research.student636_points_run import make_encoder, release_encoder, window, material
from research.coupled_learning.training import feature_pool, optimizer_steps
from research.masked_terminal_v2.training import _masked_smooth_l1
from research.control_transfer_teacher.runtime import Ledger as ExistingLedger, Paused, Exhausted
from research.p1_closeout.runtime import progress

ROOT=common.ROOT
PLAN=ROOT/'plans/20261016_partial_recovery_fit'
RUN=ROOT/'runs/partial_recovery_fit_20261016'
FROZEN=PLAN/'CONTRACT_FROZEN.json'
MODELS=('control_6101','candidate_6101','candidate_6102','control_6102')
CAPS=dict(features=156,head_contexts=936,optimizer=900,encoder_loads=4,controls=0,queries=0)


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def prepare():
    if FROZEN.exists():raise ValueError('existing frozen identity retained')
    cfg,_,_,_,inputs=material()
    capture=common.read_json(ROOT/'plans/20261016_synchronized_visual_capture/CONTRACT_FROZEN.json')
    if common.read_json(ROOT/capture['run']/'RESULT.json')['status']!='COMPLETE':raise ValueError('completed capture required')
    sources=set(capture['sources'])|set(cfg['sources'])
    prior=common.read_json(ROOT/'plans/20261015_student636_targeted_correction/CONTRACT_FROZEN.json')
    sources.update(prior['sources'])
    sources.update(['research/partial_recovery_fit.py','research/control_transfer_teacher/runtime.py',
        'tests/test_partial_recovery_fit.py','operations/partial_recovery_fit/entry.ps1'])
    sources.update(a+'局部恢复拟合'+b+'.bat' for a,b in [('发车',''),('暂停',''),('恢复',''),('监控',''),('查看','状态'),('检查','准备')])
    for n in ['plans/20261016_synchronized_visual_capture/CONTRACT_FROZEN.json',
              'reports/synchronized_visual_capture_20261016/INDEPENDENT_SAVED_CAPTURE_AUDIT.json']:
        inputs[n]=common.sha256_file(ROOT/n)
    for case in capture['cases']:
        stem=ROOT/capture['run']/'units/captures'/hashlib.sha256(case['key'].encode()).hexdigest()
        for suffix in ('.json','.npz'):
            p=stem.with_suffix(suffix);inputs[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    c=dict(schema='partial-recovery-offline-fit-v1',status='FROZEN_AUTHORIZED',launch_authorized=True,
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',run=RUN.relative_to(ROOT).as_posix(),
        question='Can the frozen two-frame/266-feature H6 student fit executed privileged recovery labels while preserving the original finishing-supervision exposure?',
        comparison='identical original384 contexts +96 supplementary contexts: balanced recovery versus dense replay',
        seeds=[6101,6102],models=list(MODELS),updates_per_model=200,source_steps=3600,final_steps=3800,
        original_contexts=384,extra_contexts=96,extra_case_contexts=48,selection='fixed final endpoint',
        caps=CAPS,cap_seconds=1800,capture_run=capture['run'],cases=capture['cases'],
        inputs=inputs,sources={n:common.sha256_file(ROOT/n) for n in sorted(sources)},
        native_resources=prior['native_resources'],teacher_resources=prior['teacher_resources'],
        decision='Offline signal requires both trajectories, both optimization seeds: candidate MAE below matched final Control and <=75% of source MAE. Otherwise close this recipe; no extra dose/seeds. This is a prospective diagnostic screen, not task success.',
        interruption='Full optimizer/RNG checkpoint at25updates and STOP; <=225 charged attempts/model,900 total. Forward reservation without receipt refuses retry. Crash gaps charged; closed runs never reopen.',
        dataset_admitted=False,independent_evaluation=False,automatic_downstream=False,
        scope='Two opened development trajectories; offline imitation only. Closed-loop recovery and retention are not measured; no novelty or generalization claim.')
    c['digest']=digest(c);common.write_json(FROZEN,c);return c


def contract():
    c=common.read_json(FROZEN)
    if c['digest']!=digest({k:v for k,v in c.items() if k!='digest'}):raise ValueError('contract digest changed')
    if (c['schema']!='partial-recovery-offline-fit-v1' or c['caps']!=CAPS or c['run']!=RUN.relative_to(ROOT).as_posix()
        or c['models']!=list(MODELS) or c['updates_per_model']!=200 or c['extra_contexts']!=96
        or c['cap_seconds']!=1800 or c['authorization_source']!='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016'
        or not c['launch_authorized']):raise ValueError('fixed scope changed')
    for name,h in {**c['sources'],**c['inputs'],**c['native_resources'],**c['teacher_resources']}.items():
        if common.sha256_file(ROOT/name)!=h:raise ValueError('bound file changed: '+name)
    return c


def samples(c):
    for ci,case in enumerate(c['cases']):
        _,a=common.episode_unit(ROOT/c['capture_run'],'captures',case['key'])
        n=case['controls']
        if a['action_xy'].shape!=(n,2) or len(a['cam_top'])!=n+2:raise ValueError('capture timeline changed')
        for i in range(n-5):
            raw={k:a[k][i:i+2].copy() for k in ('cam_top','cam_side','joint_state')}
            if raw['joint_state'].dtype!=np.float32:raise ValueError('actual float32 input required')
            yield f'{ci}|{i}',ci,i,raw,a['action_xy'][i:i+6].copy()


class Ledger(ExistingLedger):
    def __init__(self,run,c,**kw):
        super().__init__(run,c,**kw)
        self.state.setdefault('model_attempts',{m:0 for m in MODELS})
        self.state.setdefault('pending',None);self.save()
    def forward(self,stage,key,resource,count=1):
        self.boundary();self.reconcile()
        if self.state[resource]+count>self.state['caps'][resource]:raise Exhausted(resource)
        self.state[resource]+=count
        self.state['pending']=dict(stage=stage,key=key);self.save()
    def reconcile(self):
        p=self.state['pending']
        if p:
            unit=common.episode_unit(self.run,p['stage'],p['key'])
            if unit is None or unit[0]['contract_digest']!=self.state['contract_digest']:
                raise ValueError('unknown forward result; automatic resampling refused')
            self.state['pending']=None;self.save()
    def update(self,model):
        self.boundary()
        if self.state['model_attempts'][model]>=225:raise Exhausted('per-model attempts')
        self.reserve('optimizer');self.state['model_attempts'][model]+=1;self.save()


def features(c,ledger):
    stats=bridge.ActionStats(common.read_json(ROOT/'runs/fte_bridge_20261007/ACTION_STATS.json'))
    data=[];server=None
    try:
        for key,ci,i,raw,label in samples(c):
            ledger.boundary();unit=common.episode_unit(RUN,'features',key)
            if unit is None:
                if server is None:
                    ledger.reserve('encoder_loads');server=make_encoder(RUN)
                ledger.forward('features',key,'features')
                z=np.asarray(server.conditioning(window(raw)),np.float32)
                if z.shape!=(266,) or not np.isfinite(z).all():raise ValueError('finite266 conditioning required')
                common.episode_unit(RUN,'features',key,row=dict(contract_digest=c['digest'],case=ci,offset=i),
                    arrays=dict(z=z,labels=stats.normalize(label).astype(np.float32),physical=label,
                                masks=np.ones((6,2),np.float32)))
                ledger.reconcile();unit=common.episode_unit(RUN,'features',key)
            row,a=unit
            if row['contract_digest']!=c['digest'] or not np.array_equal(a['physical'],label):raise ValueError('feature identity changed')
            data.append((ci,a));progress(RUN,'conditioning partial recovery',features_done=len(data),features_planned=156)
        return {**{n:np.stack([a[n] for _,a in data]) for n in ('z','labels','physical','masks')},
                'cases':np.asarray([ci for ci,_ in data])}
    finally:release_encoder(server)


def compose(z,y,old,angular,coupled,recovery,pool,rng,cfg,arm):
    import torch
    if arm not in ('candidate','control'):raise ValueError('unknown arm')
    bz,by,bm=historical.compose(z,y,old,angular,coupled,recovery,rng,cfg,'control')
    # Independent stream never changes any of the original384 sampler draws.
    u=rng.points.random(96);permutation=rng.points.permutation(96)
    if arm=='candidate':
        groups=[np.flatnonzero(pool['cases']==ci) for ci in (0,1)]
        if any(len(g)==0 for g in groups):raise ValueError('both trajectories required')
        ix=np.concatenate([g[(u[j*48:(j+1)*48]*len(g)).astype(int)] for j,g in enumerate(groups)])[permutation]
        ez,ey,em=pool['z'][ix],pool['labels'][ix],pool['masks'][ix]
    else:
        flat_z=z.reshape(-1,266);flat_y=y.reshape(-1,6,2)
        ix=(u*len(flat_z)).astype(int)[permutation]
        ez,ey=flat_z[ix],flat_y[ix];em=torch.ones_like(ey)
    return tuple(torch.cat([a,b],dim=0) for a,b in ((bz,ez),(by,ey),(bm,em)))


def predict_saved(c,key,head,pool,stats,ledger):
    unit=common.episode_unit(RUN,'fit',key)
    if unit is None:
        import torch
        ledger.forward('fit',key,'head_contexts',len(pool['z']))
        head.eval()
        with torch.inference_mode():pred=head(torch.as_tensor(pool['z'],device='cuda:0')).cpu().numpy()
        if pred.shape!=(156,6,2) or not np.isfinite(pred).all():raise ValueError('invalid head output')
        common.episode_unit(RUN,'fit',key,row=dict(contract_digest=c['digest']),
            arrays=dict(prediction=stats.unnormalize(pred).astype(np.float32),target=pool['physical'],cases=pool['cases']))
        ledger.reconcile();unit=common.episode_unit(RUN,'fit',key)
    if unit[0]['contract_digest']!=c['digest'] or not np.array_equal(unit[1]['target'],pool['physical']):
        raise ValueError('cached fit identity changed')
    return unit[1]


def train_all(c,pool,ledger):
    import torch
    cfg=common.read_json(ROOT/'plans/20261012_recovery_learning/CONTRACT.json')
    torch.set_num_threads(4)
    if not torch.cuda.is_available() or 'RTX 5060' not in torch.cuda.get_device_name(0):raise ValueError('required CUDA:0 absent')
    torch.cuda.set_device(0)
    dense=base.load_pool(cfg['dense_cache'],'train')
    z=torch.as_tensor(dense['z'],device='cuda:0');y=torch.as_tensor(dense['labels'],device='cuda:0')
    def tensors(p):return {k:torch.as_tensor(v,device='cuda:0') if k in ('z','labels','masks') else v for k,v in p.items()}
    old=tensors(feature_pool(cfg['old_features']));angular=tensors(feature_pool(cfg['angular_features']))
    coupled=tensors(feature_pool(cfg['coupled_features']));recovery=tensors(feature_pool(ROOT/'runs/recovery_learning_20261012/features'))
    tp=tensors(pool);stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    for model in MODELS:
        seed=int(model.split('_')[1]);arm=model.split('_')[0];folder=RUN/'training'/model
        if (folder/'RESULT.json').exists():continue
        ledger.boundary();base.seed_all(seed,torch)
        head=bridge.build_head(266,{'head':cfg['head']}).to('cuda:0')
        opt=torch.optim.AdamW(head.parameters(),lr=cfg['train']['lr'],weight_decay=cfg['train']['weight_decay'])
        rng=PointSamplers(seed);source,pointer=base.load_checkpoint(cfg['initial'][str(seed)]['run'])
        if pointer['sha256']!=cfg['initial'][str(seed)]['sha256']:raise ValueError('source head changed')
        historical.initialize(source,head,opt,rng,torch)
        predict_saved(c,f'initial_{seed}',head,pool,stats,ledger)
        identity=c['digest']+'|'+model;step=0
        if (folder/'CHECKPOINT.json').exists():
            saved,_=base.load_checkpoint(folder);step=base.restore(saved,head,opt,rng,identity,torch)
        if optimizer_steps(opt.state_dict())!=3600+step:raise ValueError('optimizer count mismatch')
        try:
            head.train()
            while step<200:
                ledger.update(model)
                bz,by,bm=compose(z,y,old,angular,coupled,recovery,tp,rng,cfg,arm)
                opt.zero_grad(set_to_none=True);loss=_masked_smooth_l1(head(bz),by,bm,cfg['train']['beta'])
                if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
                loss.backward();opt.step();step+=1
                if step%25==0:base.save_checkpoint(folder,head,opt,step,rng,identity,ledger)
                progress(RUN,'paired partial recovery fit',model=model,updates=step,updates_planned=200,loss=float(loss.item()))
                ledger.boundary()
        except (Paused,Exhausted):
            base.save_checkpoint(folder,head,opt,step,rng,identity,ledger);raise
        if optimizer_steps(opt.state_dict())!=3800:raise ValueError('fixed final endpoint required')
        predict_saved(c,model,head,pool,stats,ledger)
        saved,endpoint=base.load_checkpoint(folder)
        if saved['step']!=200 or optimizer_steps(saved['optimizer'])!=3800:raise ValueError('durable final endpoint incomplete')
        common.write_json(folder/'RESULT.json',dict(status='COMPLETE',contract_digest=c['digest'],model=model,
            updates=200,optimizer_steps=3800,endpoint_sha256=endpoint['sha256'],attempts=ledger.state['model_attempts'][model]))
        del head,opt;torch.cuda.empty_cache()


def result(c):
    errors={};summary={}
    for key in ('initial_6101','initial_6102',*MODELS):
        _,a=common.episode_unit(RUN,'fit',key);e=np.abs(a['prediction']-a['target'])*1000
        errors[key]=[float(e[a['cases']==ci].mean()) for ci in (0,1)]
        summary[key]=[dict(coord_mae_mm=errors[key][ci],l2_p95_mm=float(np.percentile(np.linalg.norm(
            (a['prediction']-a['target'])[a['cases']==ci]*1000,axis=-1),95))) for ci in (0,1)]
    signal=all(errors[f'candidate_{s}'][ci]<errors[f'control_{s}'][ci] and
               errors[f'candidate_{s}'][ci]<=.75*errors[f'initial_{s}'][ci] for s in (6101,6102) for ci in (0,1))
    return dict(status='COMPLETE',contract_digest=c['digest'],fit=summary,
        reading='PAIRED_OFFLINE_FIT_SIGNAL' if signal else 'PAIRED_OFFLINE_FIT_NOT_ESTABLISHED',
        new_semantic_updates=800,closed_loop_measured=False,retention_measured=False,
        dataset_admitted=False,generalization_established=False,automatic_downstream=False,scope=c['scope'])


def execute(c):
    if (RUN/'RESULT.json').exists():raise ValueError('closed result retained')
    with common.worker_session(RUN,stage='partial recovery offline fit',device='cuda:0'):
        ledger=Ledger(RUN,c)
        try:
            ledger.reconcile();common.write_json(RUN/'PIPELINE_STATE.json',dict(status='RUNNING',contract_digest=c['digest']))
            pool=features(c,ledger);train_all(c,pool,ledger);contract()
            ledger.boundary();r=result(c)
            common.write_json(RUN/'RESULT.json',r)
            common.write_json(RUN/'PIPELINE_STATE.json',dict(status='COMPLETE',contract_digest=c['digest']))
        except (Paused,Exhausted) as exc:
            state='PAUSED' if isinstance(exc,Paused) else 'BUDGET_EXHAUSTED'
            common.write_json(RUN/'PIPELINE_STATE.json',dict(status=state,reason=str(exc),contract_digest=c['digest']))
            common.write_json(RUN/(state+'.json'),dict(reason=str(exc)))
        except BaseException as exc:
            common.write_json(RUN/'PIPELINE_STATE.json',dict(status='FAILED_TECHNICAL',reason=str(exc),contract_digest=c['digest']))
            raise
        finally:ledger.close()


def snapshot():
    def read(n):return common.read_json(RUN/n) if (RUN/n).exists() else {}
    return '\n'.join(['局部恢复拟合 / partial recovery offline fit — observation only',str(RUN),
        json.dumps(read('PIPELINE_STATE.json')),json.dumps(read('heartbeat.json')),json.dumps(read('budget_ledger.json')),
        'Offline development fit only; closed-loop recovery and retention UNKNOWN. Q closes monitor only.'])


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','check','launch','resume','pause','worker','status','monitor']);p.add_argument('--once',action='store_true');a=p.parse_args()
    if a.action=='prepare':print(json.dumps(dict(digest=prepare()['digest'])));return
    if a.action=='status':print(snapshot());return
    if a.action=='monitor':
        from research.p1_closeout import monitor
        monitor.snapshot=lambda _:snapshot();monitor.main(['--run',str(RUN)]+(['--once'] if a.once else []));return
    c=contract()
    if a.action=='check':print(json.dumps(dict(status='PASS_FROZEN_OFFLINE_SCOPE',digest=c['digest'])));return
    if a.action=='pause':
        if not (RUN/'MANIFEST.json').exists() or (RUN/'RESULT.json').exists():raise ValueError('no unfinished run')
        print(cycle_control.request_pause(RUN,note='Partial recovery fit pause'));return
    if a.action=='worker':execute(c);return
    from research.synchronized_visual_capture.control import same_process
    if (ROOT/'STOP').exists():raise ValueError('project STOP retained')
    with common.worker_session(RUN/'control',stage='partial recovery fit dispatch'):
        if common.owner_alive(RUN) or same_process(common.read_json(RUN/'DISPATCH.json') if (RUN/'DISPATCH.json').exists() else None):raise ValueError('existing owner/dispatch retained')
        if (RUN/'RESULT.json').exists():raise ValueError('completed run stays closed')
        manifest=dict(task='partial-recovery-offline-fit',contract_digest=c['digest'])
        if a.action=='launch':
            if (RUN/'MANIFEST.json').exists():raise ValueError('use exact resume')
            common.write_json(RUN/'MANIFEST.json',manifest)
        else:
            if common.read_json(RUN/'MANIFEST.json')!=manifest:raise ValueError('foreign run')
            state=common.read_json(RUN/'PIPELINE_STATE.json')['status']
            if state!='PAUSED':raise ValueError('resume requires clean PAUSED state')
            cycle_control.resume(RUN,note='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; unchanged exact scope')
        log=RUN/'logs'/f'fit-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
        request=RUN/f'DISPATCH_REQUEST_{time.time_ns()}.json'
        common.write_json(request,dict(module='research.partial_recovery_fit',args=['worker'],log=str(log)))
        out=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/fte_detach.ps1'),'-Request',str(request)],capture_output=True,text=True,check=True)
        import psutil
        pid=int(out.stdout.strip().splitlines()[-1]);created=psutil.Process(pid).create_time()
        common.write_json(RUN/'DISPATCH.json',dict(pid=pid,created=created,log=str(log)))
        print(json.dumps(dict(status='DISPATCHED',pid=pid,created=created,run=str(RUN))))


if __name__=='__main__':main()
