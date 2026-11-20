"""Same-graph lambda0/.1 action-trunk supervision baseline; frozen vision."""
from pathlib import Path
import argparse
import copy
import csv
import io
import json
import os
import random
import sys
import time
import uuid
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research import relative_geometry_20261017 as g
from research import relative_geometry_io_recovery_20261018 as robust
from research import geometry_decodability_probe_20261018 as probe
runtime, common = g.runtime, g.common
PLAN=ROOT/'plans/20261018_geometry_auxiliary_baseline'
REPORT=ROOT/'reports/geometry_auxiliary_baseline_20261018'
RUN=ROOT/'runs/geometry_auxiliary_baseline_20261018'
PARENT=ROOT/'runs/relative_geometry_io_recovery_20261018'
MODELS=[(s,a) for s in (6101,6102) for a in ('control','auxiliary')]
COUNTS=dict(updates=12000,train_windows=768000,diagnostic_windows=4672,
            attempts=80,actions=80000,queries=13360,physics=4000000,renders=160320)
atomic=robust.atomic


def name(seed,arm):return f'{arm}_{seed}'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def build(seed):
    import torch
    class AuxiliaryHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.policy=g.build('control',seed)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed+50000)
                self.auxiliary=torch.nn.Linear(256,4)
        def both(self,x):
            hidden=self.policy.net[:-1](x)
            return self.policy.net[-1](hidden).reshape(-1,6,2),self.auxiliary(hidden)
        def forward(self,x):
            # Deployment path does not execute the auxiliary branch.
            return self.policy(x)
    result=AuxiliaryHead()
    assert sum(p.numel() for p in result.policy.parameters())==138252
    assert sum(p.numel() for p in result.parameters())==139280
    return result


def losses(action,geometry,labels,targets,weight):
    import torch
    action_loss=torch.nn.functional.smooth_l1_loss(action,labels,beta=.02)
    geometry_loss=torch.nn.functional.mse_loss(geometry,targets,reduction='mean')
    return action_loss+weight*geometry_loss,action_loss,geometry_loss


def save(path,payload):
    import torch
    runtime.require_storage([RUN],2*1024**3,1024**3,16*1024**2)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('xb') as f:
        torch.save(payload,f);f.flush();os.fsync(f.fileno())
    restored=torch.load(temp,map_location='cpu',weights_only=False)
    if runtime.smoke.recursive_hash(restored)!=runtime.smoke.recursive_hash(payload):raise ValueError('Checkpoint readback differs')
    del restored
    robust.replace(temp,path)
    atomic(path.with_suffix('.json'),dict(step=payload['step'],sha256=runtime.data.sha(path)))


def cpu_checks():
    import torch
    started=time.monotonic();torch.set_num_threads(2)
    REPORT.mkdir(parents=True,exist_ok=True)
    if (REPORT/'CPU_ACCEPTANCE.json').exists():raise FileExistsError('Reuse complete CPU acceptance')
    records=[];windows=0
    for seed in (6101,6102):
        base,candidate=build(seed),build(seed)
        assert runtime.smoke.recursive_hash(base.state_dict())==runtime.smoke.recursive_hash(candidate.state_dict())
        raw=g.build('control',seed)
        generator=torch.Generator().manual_seed(seed+80000)
        x=torch.randn((2,266),generator=generator)
        labels=torch.randn((2,6,2),generator=generator)
        targets=torch.randn((2,4),generator=generator)
        a,z=base.both(x);b,w=candidate.both(x);reference=raw(x);windows+=6
        assert torch.equal(a,b) and torch.equal(a,reference)
        plain=torch.nn.functional.smooth_l1_loss(reference,labels,beta=.02);plain.backward()
        total,_,_=losses(a,z,labels,targets,0.);total.backward()
        for p,q in zip(base.policy.parameters(),raw.parameters()):assert torch.equal(p.grad,q.grad)
        assert all(p.grad is not None and torch.count_nonzero(p.grad)==0 for p in base.auxiliary.parameters())
        joint,_,_=losses(b,w,labels,targets,.1);joint.backward()
        assert any(not torch.equal(p.grad,q.grad) for p,q in zip(candidate.policy.parameters(),raw.parameters()))
        assert any(torch.count_nonzero(p.grad)>0 for p in candidate.auxiliary.parameters())
        called=[];hook=candidate.auxiliary.register_forward_hook(lambda *args:called.append(True))
        action=candidate(x);windows+=2;hook.remove()
        assert not called and torch.equal(action,b)
        # Complete model/optimizer/RNG state round-trip at a CPU update boundary.
        optimizer=torch.optim.AdamW(candidate.parameters(),lr=3e-4,weight_decay=0.)
        optimizer.step()
        payload=dict(head=candidate.state_dict(),optimizer=optimizer.state_dict(),
                     rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state()))
        buffer=io.BytesIO();torch.save(payload,buffer);buffer.seek(0)
        restored=torch.load(buffer,map_location='cpu',weights_only=False)
        assert runtime.smoke.recursive_hash(payload)==runtime.smoke.recursive_hash(restored)
        records.append(dict(seed=seed,paired_initialization=True,lambda0_exact_action_gradient=True,
            lambda0_aux_gradient_zero=True,candidate_shared_gradient_changes=True,
            no_aux_deployment_execution=True,complete_state_roundtrip=True))
    assert windows<=32 and not torch.cuda.is_initialized()
    failed=read(REPORT/'CPU_CHECK_FAILED_RNG_INTERFACE.json')
    assert windows+failed['synthetic_model_windows']<=32
    atomic(REPORT/'CPU_ACCEPTANCE.json',dict(status='PASS',rows=records,synthetic_model_windows=windows,
        cumulative_synthetic_windows=windows+failed['synthetic_model_windows'],
        preserved_failed_test_activity_charge_s=failed['conservative_activity_charge_s'],
        maximum_synthetic_windows=32,measured_wall_s=time.monotonic()-started,
        source_sha256=runtime.data.sha(Path(__file__)),cuda_initialized=False,
        limits='CPU gradient/interface/checkpoint checks; actual GPU training and pause/resume not yet tested for this new candidate'))
    print(json.dumps(dict(status='PASS',synthetic_windows=windows,measured_s=time.monotonic()-started)))


def prepare():
    started=time.monotonic()
    if (PLAN/'CONTRACT.json').exists() or (RUN/'BUDGET.json').exists():raise FileExistsError('Preserve existing auxiliary baseline')
    check=read(REPORT/'CPU_ACCEPTANCE.json')
    if check['status']!='PASS' or check['source_sha256']!=runtime.data.sha(Path(__file__)):raise ValueError('CPU acceptance source differs')
    prior=read(ROOT/'plans/20261018_relative_geometry_io_recovery/CONTRACT.json')
    # Old immutable sources remain qualified, while dispatcher is explicitly bound anew.
    dispatch=str(ROOT/'scripts/run.ps1')
    g.verify_sources({p:h for p,h in prior['source_manifest'].items() if p!=dispatch})
    files={Path(p) for p in prior['source_manifest']}
    files.update([Path(__file__),ROOT/'research/relative_geometry_io_recovery_20261018.py',
        ROOT/'research/geometry_decodability_probe_20261018.py',REPORT/'CPU_ACCEPTANCE.json',PLAN/'DESIGN.md',
        ROOT/'reports/geometry_decodability_probe_20261018/RESULT.json',
        ROOT/'reports/g3_geometry_probe_feasibility_normalized_20261018/FEASIBILITY.json',
        ROOT/'operations/geometry_auxiliary/entry.ps1',
        ROOT/'webhelp/chatgpt_review/c035_auxiliary_mechanism_design_20261018_v1/LOCAL_REVIEW.md'])
    files.update(PARENT/f'coordinates_{s}_{split}.npz' for s in (6101,6102) for split in ('train','validation'))
    feasibility=read(ROOT/'plans/20261018_g3_geometry_probe_feasibility_normalized/CONTRACT.json')
    files.update(ROOT/p for p in feasibility['source_sha256'])
    target,_=probe.labels('train');mean=target.mean(0);scale=target.std(0);scale=np.where(scale<1e-8,1.,scale)
    c=dict(schema='geometry-auxiliary-actiontrunk-baseline-v1',authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; userdirection4; Astra fixed paired baseline',
        models=[dict(seed=s,arm=a,id=name(s,a),weight=0. if a=='control' else .1) for s,a in MODELS],
        resets=prior['resets'],source_manifest={str(p):runtime.data.sha(p) for p in sorted(files)},
        geometry_normalizer=dict(mean=mean.tolist(),scale=scale.tolist(),split='train-only945windows'),
        stage_caps_s=dict(preparation=1200,training=2400,evaluation=2400),total_activity_cap_s=6000,
        persistent_bytes=2*1024**3,free_floor_bytes=1024**3,counter_caps=COUNTS,
        final_step=3000,train_windows=945,validation_windows=223,batchplan=str(g.OLD/'BATCH_PLAN.npy'),
        cpu_checks=check,trainable_parameters=139280,deployed_parameters=138252,
        lambda_values=[0.,.1],loss='actionSmoothL1beta.02 mean +lambda*geometryMSE mean(batch,4trainstandardizedtargets)',
        primary='eachsource netgain>0 AND 2*losses<=rescues AND candidate>=oldspatial11/20or5/20',
        scope='Direction4 action-trunk supervision mechanism baseline; frozen vision; no novelty or independentconfirmation claim')
    c['contract_sha256']=runtime.digest(c)
    atomic(PLAN/'CONTRACT.json',c);RUN.mkdir(parents=True,exist_ok=True)
    atomic(RUN/'BUDGET.json',dict(contract_digest=c['contract_sha256'],spent_s=dict(preparation=check['measured_wall_s']+check['preserved_failed_test_activity_charge_s']+time.monotonic()-started,training=0.,evaluation=0.),
        actual={k:0 for k in COUNTS},pending=None,session_open=None,completed_steps={name(s,a):0 for s,a in MODELS},status='PREPARED'))
    atomic(PLAN/'LOCAL_ACCEPTANCE.json',dict(accepted=True,contract_digest=c['contract_sha256'],
        basis='Paired gradient/interface CPU tests, closed originalG3 audit, cache/pose alignment, c035 local scientific disposition',
        authorization='Standinguserauthorization; not webpage authority'))
    print(json.dumps(dict(status='FROZEN_AUXILIARY_BASELINE',contract_digest=c['contract_sha256'])))


def datasets(c):
    import torch
    data={};metadata={}
    stats=g.bridge.ActionStats(read(g.assets.ART/'action_stats_6101.json'))
    for split in ('train','validation'):
        geometry,windows=probe.labels(split)
        target=(geometry-np.asarray(c['geometry_normalizer']['mean']))/np.asarray(c['geometry_normalizer']['scale'])
        metadata[split]=windows
        for source in (6101,6102):
            with np.load(PARENT/f'coordinates_{source}_{split}.npz',allow_pickle=False) as z:
                coords=torch.from_numpy(z['coords'].copy()).cuda();states=torch.from_numpy(z['states'].copy()).cuda()
                data[source,split]=dict(x=g.features(coords,states,'control'),
                    labels=torch.from_numpy(stats.normalize(z['labels']).astype(np.float32)).cuda(),
                    geometry=torch.from_numpy(target.astype(np.float32)).cuda())
    return data,metadata


def diagnostics(head,batch,windows,weight,model_id,split,budget):
    import torch
    budget.reserve(f'{model_id}|final_{split}',dict(diagnostic_windows=len(windows)))
    with torch.inference_mode():
        action,geometry=head.both(batch['x'])
        _,aloss,gloss=losses(action,geometry,batch['labels'],batch['geometry'],weight)
        raw=dict(action_normalized=action.cpu().numpy(),geometry_standardized=geometry.cpu().numpy(),
                 action_target_normalized=batch['labels'].cpu().numpy(),geometry_target_standardized=batch['geometry'].cpu().numpy(),
                 episode_id=np.array([w['episode_id'] for w in windows]),anchor=np.array([w['anchor'] for w in windows]))
    temp=RUN/f'{model_id}_{split}_diagnostic.{uuid.uuid4().hex}.tmp'
    with temp.open('xb') as f:np.savez_compressed(f,**raw);f.flush();os.fsync(f.fileno())
    target=RUN/f'{model_id}_{split}_diagnostic.npz';robust.replace(temp,target)
    rows=[]
    ids=raw['episode_id']
    for episode in sorted(set(ids)):
        mask=ids==episode
        a=torch.from_numpy(raw['action_normalized'][mask]);truth=torch.from_numpy(raw['action_target_normalized'][mask])
        pred=raw['geometry_standardized'][mask]*np.array(budget.c['geometry_normalizer']['scale'])+np.array(budget.c['geometry_normalizer']['mean'])
        y=raw['geometry_target_standardized'][mask]*np.array(budget.c['geometry_normalizer']['scale'])+np.array(budget.c['geometry_normalizer']['mean'])
        score=probe.metrics(pred,y)
        rows.append(dict(episode_id=episode,windows=int(mask.sum()),action_loss=float(torch.nn.functional.smooth_l1_loss(a,truth,beta=.02)),**score))
    budget.commit()
    return dict(action_loss=float(aloss),geometry_loss=float(gloss),per_trajectory=rows,arrays_sha256=runtime.data.sha(target))


def run(resume=False):
    import torch
    from research.readout_endpoint_eval_20261017 import CountedBackend
    from research.short01_act_evaluation_20261017 import CountedUnits
    from research.fte_followup.recovery_validation import ResetGuard
    from research.skill_recovery import rollout
    c=read(PLAN/'CONTRACT.json');accept=read(PLAN/'LOCAL_ACCEPTANCE.json')
    if not accept['accepted'] or accept['contract_digest']!=c['contract_sha256']:raise ValueError('Contract acceptance absent')
    if (RUN/'RESULT.json').exists() or (RUN/'INCOMPLETE.json').exists():raise FileExistsError('No complete/incomplete replay')
    state=read(RUN/'BUDGET.json')
    if common.owner_alive(RUN):raise ValueError('Existing owner')
    if resume:
        if state['status']!='PAUSED' or state['pending'] or state['session_open']:raise ValueError('Clean pause required')
        if (RUN/'STOP').exists():
            folder=RUN/'control_history';folder.mkdir(exist_ok=True);os.replace(RUN/'STOP',folder/f'{time.time_ns()}_STOP.json')
    elif state['status']!='PREPARED':raise ValueError('Explicit clean resume required')
    runtime.RUN=RUN;runtime.atomic=atomic
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
    budget=None
    with common.worker_session(RUN,stage='geometry-auxiliary-finite-baseline',device='cuda'):
        try:
            budget=runtime.Budget(c,'preparation');g.verify_sources(c['source_manifest'])
            atomic(RUN/'MANIFEST.json',dict(contract_digest=c['contract_sha256'],scope=c['scope']))
            data,metadata=datasets(c);plan=np.load(c['batchplan'],allow_pickle=False)
            assert plan.shape==(3000,64) and plan.min()>=0 and plan.max()<945
            models={};budget.tick(force=True);budget.stage='training'
            for source in (6101,6102):
                pair={arm:build(source) for arm in ('control','auxiliary')}
                hashes={arm:runtime.smoke.recursive_hash(head.state_dict()) for arm,head in pair.items()}
                assert hashes['control']==hashes['auxiliary']
                atomic(RUN/f'INITIALIZATION_{source}.json',dict(paired_sha256=hashes,source=source,
                    action_seed=source,isolated_aux_seed=source+50000,deployed_parameters=138252,train_parameters=139280))
                for arm,head in pair.items():
                    model_id=name(source,arm);weight=0. if arm=='control' else .1
                    head=head.cuda();optimizer=torch.optim.AdamW(head.parameters(),lr=3e-4,weight_decay=0.)
                    if (RUN/f'{model_id}_RESULT.json').exists():
                        result=read(RUN/f'{model_id}_RESULT.json');path=RUN/f'{model_id}_step3000.pt'
                        if runtime.data.sha(path)!=result['checkpoint_sha256']:raise ValueError('Completed endpoint changed')
                        head.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['head']);head.eval();models[model_id]=head;continue
                    step0=0
                    if resume and (RUN/f'{model_id}_paused.pt').exists():
                        p=torch.load(RUN/f'{model_id}_paused.pt',map_location='cpu',weights_only=False)
                        if p['step']!=budget.state['completed_steps'][model_id] or p['contract_digest']!=c['contract_sha256']:raise ValueError('Pause identity mismatch')
                        head.load_state_dict(p['head']);optimizer.load_state_dict(p['optimizer']);runtime.model.restore_rng(p['rng']);step0=p['step']
                    elif budget.state['completed_steps'][model_id]:raise g.Incomplete('No matching complete checkpoint for cursor')
                    for step in range(step0+1,3001):
                        if runtime.stop_requested():
                            target=RUN/f'{model_id}_paused.pt'
                            if target.exists():
                                folder=RUN/'pause_history';folder.mkdir(exist_ok=True);os.replace(target,folder/f'{time.time_ns()}_{target.name}')
                            save(target,dict(step=step-1,head=head.state_dict(),optimizer=optimizer.state_dict(),rng=runtime.model.rng_state(),contract_digest=c['contract_sha256']))
                            raise runtime.common_pause('STOP at full update with complete model/optimizer/RNG')
                        budget.reserve(f'{model_id}|{step}',dict(updates=1,train_windows=64))
                        batch=data[source,'train'];idx=torch.from_numpy(plan[step-1].copy()).long().cuda()
                        action,geometry=head.both(batch['x'][idx])
                        total,aloss,gloss=losses(action,geometry,batch['labels'][idx],batch['geometry'][idx],weight)
                        if not torch.isfinite(total):raise FloatingPointError('Nonfinite auxiliary baseline loss')
                        optimizer.zero_grad(set_to_none=True);total.backward()
                        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True);optimizer.step()
                        budget.state['completed_steps'][model_id]=step
                        runtime.append(RUN/f'{model_id}_TRAINING.jsonl',dict(step=step,loss=float(total.detach()),action_loss=float(aloss.detach()),geometry_loss=float(gloss.detach()),gradient_norm=float(norm)))
                        budget.commit()
                        if step%500==0:save(RUN/f'{model_id}_step{step}.pt',dict(step=step,head=head.state_dict(),optimizer=optimizer.state_dict(),rng=runtime.model.rng_state(),contract_digest=c['contract_sha256']))
                    head.eval();metric={split:diagnostics(head,data[source,split],metadata[split],weight,model_id,split,budget) for split in ('train','validation')}
                    # Export the deployable model with no geometry decoder tensors.
                    export=RUN/f'{model_id}_deployment.pt'
                    save(export,dict(step=3000,head=head.policy.state_dict(),source=source,contract_digest=c['contract_sha256'],parameters=138252))
                    atomic(RUN/f'{model_id}_RESULT.json',dict(status='COMPLETE_FIXED3000',source=source,arm=arm,weight=weight,metrics=metric,
                        checkpoint_sha256=runtime.data.sha(RUN/f'{model_id}_step3000.pt'),deployment_sha256=runtime.data.sha(export)))
                    models[model_id]=head
            atomic(RUN/'ENDPOINTS_SEALED.json',dict(contract_digest=c['contract_sha256'],models={m:read(RUN/f'{m}_RESULT.json') for m in models}))
            budget.tick(force=True);budget.stage='preparation'
            servers={s:robust.aligned.AlignedServer('task','spatial',s,read(g.assets.OUT/'BACKBONE_ASSET_MANIFEST.json')) for s in (6101,6102)}
            for server in servers.values():server.readout.eval();server.readout.requires_grad_(False)
            atomic(RUN/'ACTUAL_RUNTIME_FLAGS.json',dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                conv_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,benchmark=torch.backends.cudnn.benchmark,
                deterministic=torch.backends.cudnn.deterministic,deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                qualification='Inherited4trainRGB/cachewindows; no newbackboneextraction or validationRGBcheck'))
            if not torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32:raise ValueError('Numerical path drift')
            budget.tick(force=True);budget.stage='evaluation';counter=CountedUnits(budget);backend=CountedBackend(counter);rows=[]
            try:
                for reference in c['resets']:
                    for source,arm in MODELS:
                        if runtime.stop_requested():raise runtime.common_pause('STOP at complete episode boundary')
                        model_id=name(source,arm);unit=f'{model_id}|{reference["seed"]}'
                        if unit in budget.state.setdefault('completed_episodes',[]):
                            rows.append(common.episode_unit(RUN,'auxiliary_development',unit)[0]);continue
                        counter.reserve(unit,dict(attempts=1,actions=1000,queries=167,physics=50000,renders=2004));backend.key=unit;chunks=[]
                        class Server:
                            def synchronize(self):torch.cuda.synchronize()
                            def chunk(self,window):
                                counter.count(unit,'queries');budget.tick()
                                with torch.inference_mode():
                                    images,state=servers[source].prepare_window(window)
                                    coords=servers[source].readout[0](servers[source].backbone(images)).reshape(1,4,32,2)
                                    value=models[model_id](g.features(coords,state.reshape(1,2,5),'control'))
                                    physical=servers[source].stats.unnormalize(value.cpu().numpy())[0]
                                chunks.append(physical.copy());return physical
                        guard=ResetGuard(backend,reference['initial_state_sha256'])
                        row,arrays=rollout.trajectory(guard,Server(),condition=common.condition_for_cell('home'),reset_seed=reference['seed'],
                            inference_seed=reference['seed']+1000000,mode='h6',horizon=6,executed_length=6,max_steps=1000,record_images=False)
                        if not row['valid']:raise g.Incomplete('Invalid registered development unit, no replacement')
                        expected=dict(attempts=1,actions=row['steps'],queries=row['generations'],physics=row['steps']*50,renders=row['steps']*2+4)
                        if counter.actual[unit]!=expected:raise ValueError('Raw control/native counters differ')
                        arrays['raw_chunks6']=np.asarray(chunks)
                        if not np.array_equal(arrays['raw_chunks6'].reshape(-1,2)[:row['steps']],arrays['action_xy']):raise ValueError('Action lanes differ')
                        row.update(model=model_id,source=source,arm=arm,initial_state_sha256=guard.fingerprint,
                            checkpoint_sha256=read(RUN/f'{model_id}_RESULT.json')['checkpoint_sha256'])
                        common.episode_unit(RUN,'auxiliary_development',unit,row=row,arrays=arrays)
                        budget.state['completed_episodes'].append(unit);counter.commit(unit);rows.append(row)
                        print(json.dumps(dict(done=len(rows),model=model_id,success=row['success'])),flush=True)
            finally:backend.close()
            for row in rows:
                saved,z=common.episode_unit(RUN,'auxiliary_development',f'{row["model"]}|{row["reset_seed"]}')
                if saved!=row:raise ValueError('Saved row differs')
                d=np.linalg.norm(z['block_xy']-z['target_xy'],axis=1)
                hits=np.flatnonzero((d<=.015)&(z['yaw_error_deg']<=5))
                if bool(len(hits))!=row['success'] or (len(hits) and hits[0]!=row['steps']) or (not len(hits) and row['steps']!=1000):raise ValueError('First-hit mismatch')
                if not np.allclose(d,z['dxy'],atol=1e-12,rtol=0) or not np.array_equal(z['raw_chunks6'].reshape(-1,2)[:row['steps']],z['action_xy']):raise ValueError('Saved geometry/action mismatch')
            comparisons={}
            for source,old in ((6101,11),(6102,5)):
                vectors={arm:{r['reset_seed']:int(r['success']) for r in rows if r['model']==name(source,arm)} for arm in ('control','auxiliary')}
                contrast=g.paired_reading(vectors['control'],vectors['auxiliary'])
                comparisons[str(source)]=dict(contrast=contrast,historical_spatial_successes=old,
                    promotion=contrast['difference_pp']>0 and 2*contrast['losses']<=contrast['rescues'] and contrast['candidate_successes']>=old)
            reading='development_auxiliary_signal_with_retention' if all(v['promotion'] for v in comparisons.values()) else 'no_qualified_auxiliary_trunk_gain'
            budget.tick(force=True);budget.close('COMPLETE');budget.check_caps()
            atomic(RUN/'RESULT.json',dict(status='COMPLETE',contract_digest=c['contract_sha256'],comparisons=comparisons,rows=rows,
                reading=reading,independent_confirmation=False,novelty_established=False,frozen_visual_representation=True))
            atomic(RUN/'PIPELINE_STATE.json',dict(status='COMPLETE',contract_digest=c['contract_sha256']))
        except runtime.common_pause as error:
            if budget:budget.close('PAUSED')
            atomic(RUN/'PAUSE_RESULT.json',dict(reason=str(error),requires_explicit_clean_resume=True))
        except BaseException as error:
            if budget:budget.close('INCOMPLETE')
            atomic(RUN/'INCOMPLETE.json',dict(type=type(error).__name__,error=str(error),no_automatic_retry=True));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['cpu-checks','prepare','run','resume','pause','status','monitor']);args=parser.parse_args()
    if args.command=='cpu-checks':cpu_checks()
    elif args.command=='prepare':prepare()
    elif args.command in ('run','resume'):run(resume=args.command=='resume')
    elif args.command=='pause':atomic(RUN/'STOP',dict(source='explicit auxiliarybaseline operator pause',utc=common.now_utc()))
    else:runtime.RUN=RUN;runtime.status(watch=args.command=='monitor')
