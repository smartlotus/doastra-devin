"""Finite G3: frozen true coordinates, matched plain/relative-geometry heads."""
from pathlib import Path
import argparse
import csv
import json
import os
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research import short01_act_formal_20261017 as runtime
from research.readout_recovery_controls_20261017 import atomic,verify_sources,Incomplete
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research import readout_recovery_20261017 as assets

PLAN=ROOT/'plans/20261017_relative_geometry_pilot'
REPORT=ROOT/'reports/relative_geometry_pilot_20261017'
RUN=ROOT/'runs/relative_geometry_pilot_20261017'
CACHE=ROOT/'reports/readout_full_cost_20261017'
OLD=ROOT/'runs/readout_formal_pilot_20261017'
MODELS=[(seed,arm) for seed in (6101,6102) for arm in ('control','geometry')]
COUNTS=dict(updates=12000,train_windows=768000,diagnostic_windows=4672,coordinate_prep_windows=2344,
            backbone_prep_windows=4,attempts=80,actions=80000,queries=13360,physics=4000000,renders=160320)


def paired_reading(reference,candidate):
    ids=sorted(reference)
    if len(ids)!=20 or ids!=sorted(candidate):raise ValueError('Exactly20paired opened roots required')
    d=np.array([candidate[i]-reference[i] for i in ids]);rng=np.random.default_rng(7311)
    return dict(n=20,reference_successes=sum(reference.values()),candidate_successes=sum(candidate.values()),
                rescues=int((d==1).sum()),losses=int((d==-1).sum()),difference_pp=float(d.mean()*100),
                pointwise95CI=np.percentile(d[rng.integers(0,20,(10000,20))].mean(1)*100,[2.5,97.5]).tolist())


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def key(seed,arm):return f'{arm}_{seed}'


def features(coords,states,arm):
    import torch
    if coords.shape[1:]!=(4,32,2) or states.shape[1:]!=(2,5):raise ValueError('True coordinate/history/state interface differs')
    if arm=='geometry':
        relative=coords-coords.mean(dim=2,keepdim=True)
        image=torch.cat([coords.flatten(2),relative.flatten(2),relative.square().sum(-1)],dim=-1)
    else:image=coords.flatten(2)
    return torch.cat([states,image.reshape(len(coords),2,-1)],dim=-1).flatten(1)


def build(arm,seed,control=None):
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head=bridge.build_head(266 if arm=='control' else 650,{'head':{'hidden':256 if arm=='control' else 166}})
    if control is not None:
        with torch.no_grad():head.net[-1].bias.copy_(control.net[-1].bias)
    expected=138252 if arm=='control' else 138456
    if sum(p.numel() for p in head.parameters())!=expected:raise ValueError('Actual effective parameter count differs')
    return head


def prepare():
    preparation_start=time.monotonic()
    if (PLAN/'CONTRACT.json').exists():raise FileExistsError('Preserve frozen G3contract')
    qualification=read(REPORT/'INTERFACE_QUALIFICATION.json')
    old=read(ROOT/'plans/20261017_readout_endpoint_eval_rebuild/CONTRACT.json')
    resets=old['resets']
    if len(resets)!=20:raise ValueError('Exact20opened development roots required')
    paths=[Path(__file__),Path(runtime.__file__),Path(assets.__file__),Path(bridge.__file__),
           ROOT/'research/readout_full_cost_20261017.py',ROOT/'research/readout_endpoint_eval_20261017.py',
           ROOT/'research/short01_act_evaluation_20261017.py',ROOT/'research/readout_recovery_controls_20261017.py',
           ROOT/'scripts/run.ps1',PLAN/'DESIGN.md',REPORT/'INTERFACE_QUALIFICATION.json',REPORT/'CPU_ACCEPTANCE.json',
           assets.OUT/'BACKBONE_ASSET_MANIFEST.json',assets.ART/'action_stats_6101.json',OLD/'BATCH_PLAN.npy',
           ROOT/'plans/20261017_readout_full_cost/FULL_CACHE_CONTRACT.json']
    cache_contract=ROOT/'plans/20261017_readout_pilot_preparation/FULL_CACHE_CONTRACT.json'
    if not paths[-1].exists():paths[-1]=cache_contract
    if not paths[-1].exists():
        raise FileNotFoundError('Exact original feature-window contract not located')
    paths += [CACHE/f'task_{split}_backbone_cache.npz' for split in ('train','validation')]
    paths += [ROOT/r['endpoint'] for r in qualification['sources']]
    paths += [ROOT/p for p in common.runtime_source_identity()]
    paths += [ROOT/'reports/readout_endpoint_eval_rebuild_20261017/MODEL_ROOT_RESULTS.csv',
              ROOT/'research/fte_followup/recovery_validation.py',ROOT/'src/spatial/backend.py']
    c=dict(schema='relative-geometry-development-v1',authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; humanconditionalL1resume; AstraG3package',
           models=[dict(seed=s,arm=a,id=key(s,a)) for s,a in MODELS],resets=resets,
           source_manifest={str(p):runtime.data.sha(p) for p in set(paths)},
           stage_caps_s=dict(preparation=1200,training=2400,evaluation=2400),total_activity_cap_s=6000,
           counter_caps=COUNTS,persistent_bytes=2*1024**3,free_floor_bytes=1024**3,
           updates_each=3000,train_windows=945,validation_windows=223,initial_coord_sources=qualification['sources'],
           widths=dict(control=256,geometry=166),input_dims=dict(control=266,geometry=650),
           loss='SmoothL1 beta.02 normalized absoluteXY, train-only inherited actionstats',
           optimizer='AdamW lr3e-4 wd0 clip10 FP32; batch64 exactsame frozen3000batchplan',
           fixed_check_windows=[0,31],coordinate_atol=1e-6,coordinate_rtol=0,
           no_new_roots_teacher_or_extra_engineering_episodes=True,
           primary='both source pairs must have positive geometry-minus-plain netgain and nonnegative geometry-minus-oldspatial netretention to discuss independent materials; no expansion rescue',
           scope='opened development pool, geometry-package/function-class comparison, no semantic keypoint or novelty proof')
    c['contract_sha256']=runtime.digest(c);atomic(PLAN/'CONTRACT.json',c)
    RUN.mkdir(exist_ok=True);initial=dict(contract_digest=c['contract_sha256'],spent_s={k:0. for k in c['stage_caps_s']},
             actual={k:0 for k in COUNTS},pending=None,session_open=None,
             completed_steps={key(s,a):0 for s,a in MODELS},status='PREPARED')
    initial['spent_s']['preparation']=qualification['measured_activity_s']+read(REPORT/'CPU_ACCEPTANCE.json')['measured_wall_s']+time.monotonic()-preparation_start
    atomic(RUN/'BUDGET.json',initial)
    print(json.dumps(dict(status='FROZEN_G3_PREPARED',contract_digest=c['contract_sha256'])))


def save(path,payload):
    import torch
    temp=path.with_suffix('.pt.tmp')
    with temp.open('xb') as stream:torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
    check=torch.load(temp,map_location='cpu',weights_only=False)
    if runtime.smoke.recursive_hash(check)!=runtime.smoke.recursive_hash(payload):raise ValueError('Complete state readback differs')
    del check;os.replace(temp,path)
    atomic(path.with_suffix('.json'),dict(sha256=runtime.data.sha(path),step=payload['step']))


def cache_coordinates(c,budget,servers):
    import torch
    window_contract=next(Path(p) for p in c['source_manifest'] if Path(p).name=='FULL_CACHE_CONTRACT.json')
    windows=read(window_contract)['train_windows'];data={};stats=bridge.ActionStats(read(assets.ART/'action_stats_6101.json'))
    if (RUN/'CACHE_IDENTITY_CHECK.json').exists():
        for path,expected in read(RUN/'CACHE_IDENTITY_CHECK.json')['files_sha256'].items():
            if runtime.data.sha(path)!=expected:raise ValueError('Saved coordinate cache drift')
        for seed in (6101,6102):
            for split in ('train','validation'):
                with np.load(RUN/f'coordinates_{seed}_{split}.npz',allow_pickle=False) as z:
                    data[(seed,split)]=dict(coords=torch.from_numpy(z['coords']).cuda(),states=torch.from_numpy(z['states']).cuda(),labels=torch.from_numpy(stats.normalize(z['labels']).astype(np.float32)).cuda())
        return data
    for split in ('train','validation'):
        with np.load(CACHE/f'task_{split}_backbone_cache.npz',allow_pickle=False) as z:
            maps=z['maps'];states=z['states'];labels=z['labels']
        n=945 if split=='train' else 223
        if maps.shape!=(n,4,512,7,7) or states.shape!=(n,2,5) or labels.shape!=(n,6,2):raise ValueError('Saved maps/labels/history shape differs')
        for seed in (6101,6102):
            out=[];spatial=servers[seed].readout[0]
            for begin in range(0,n,32):
                count=min(32,n-begin);budget.reserve(f'coords|{seed}|{split}|{begin}',dict(coordinate_prep_windows=count))
                with torch.inference_mode():
                    value=spatial(torch.from_numpy(maps[begin:begin+count].copy()).cuda().reshape(-1,512,7,7)).reshape(count,4,32,2).cpu().numpy()
                out.append(value);budget.commit()
            coords=np.concatenate(out)
            if not np.isfinite(coords).all() or np.abs(coords).max()>1.000001:raise ValueError('Invalid true spatial coordinates')
            data[(seed,split)]=dict(coords=torch.from_numpy(coords).cuda(),states=torch.from_numpy(states.copy()).cuda(),
                                  labels=torch.from_numpy(stats.normalize(labels).astype(np.float32)).cuda())
            np.savez_compressed(RUN/f'coordinates_{seed}_{split}.npz',coords=coords,states=states,labels=labels)
            if split=='train':
                from research.readout_full_cost_20261017 import load_arrays
                for index in c['fixed_check_windows']:
                    budget.reserve(f'livecheck|{seed}|{index}',dict(coordinate_prep_windows=2,backbone_prep_windows=1))
                    item=windows[index];raw=load_arrays(item['folder']);window=bridge.window_observation(raw,item['anchor'])
                    with torch.inference_mode():
                        images,live_states=servers[seed].prepare_window(window)
                        live=spatial(servers[seed].backbone(images)).reshape(4,32,2).cpu().numpy()
                        cached=spatial(torch.from_numpy(maps[index].copy()).cuda()).cpu().numpy()
                    if not np.allclose(live,coords[index],atol=1e-6,rtol=0) or not np.allclose(cached,coords[index],atol=1e-6,rtol=0) or not np.array_equal(live_states.cpu().numpy(),states[index]):
                        raise ValueError('Live/cache raw coordinate or joint mismatch')
                    budget.commit()
        del maps
    atomic(RUN/'CACHE_IDENTITY_CHECK.json',dict(status='PASS_TRUE_COORDINATE_CACHE_LIVE_CHECK',fixed_windows=[0,31],sources=2,atol=1e-6,rtol=0,files_sha256={str(p):runtime.data.sha(p) for p in RUN.glob('coordinates_*.npz')}))
    return data


def run(resume=False):
    import torch
    from research.readout_endpoint_eval_20261017 import CountedBackend
    from research.short01_act_evaluation_20261017 import CountedUnits
    from research.fte_followup.recovery_validation import ResetGuard
    from research.skill_recovery import rollout
    c=read(PLAN/'CONTRACT.json');accept=read(PLAN/'LOCAL_ACCEPTANCE.json')
    if not accept['accepted'] or accept['contract_digest']!=c['contract_sha256']:raise ValueError('G3source/scientific acceptance absent')
    if (RUN/'RESULT.json').exists() or (RUN/'INCOMPLETE.json').exists():raise FileExistsError('No replay of complete/incomplete G3run')
    state=read(RUN/'BUDGET.json')
    if common.owner_alive(RUN):raise ValueError('Existing owner')
    if resume:
        if state['status']!='PAUSED' or state['pending'] or state['session_open']:raise ValueError('Only explicit clean pause may resume')
        if (RUN/'STOP').exists():
            history=RUN/'control_history';history.mkdir(exist_ok=True);os.replace(RUN/'STOP',history/f'{time.time_ns()}_STOP.json')
    elif state['status']!='PREPARED':raise ValueError('Existing progress requires clean explicit resume')
    runtime.RUN=RUN;torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    budget=None
    with common.worker_session(RUN,stage='relative-geometry-finite-pilot',device='cuda'):
        try:
            budget=runtime.Budget(c,'preparation');verify_sources(c['source_manifest'])
            atomic(RUN/'MANIFEST.json',dict(contract_digest=c['contract_sha256'],scope=c['scope']))
            servers={s:assets.VerifiedServer('task','spatial',s,read(assets.OUT/'BACKBONE_ASSET_MANIFEST.json')) for s in (6101,6102)}
            for server in servers.values():server.readout.eval();server.readout.requires_grad_(False)
            data=cache_coordinates(c,budget,servers);plan=np.load(OLD/'BATCH_PLAN.npy',allow_pickle=False)
            if plan.shape!=(3000,64) or plan.min()<0 or plan.max()>=945:raise ValueError('Frozen train-window order differs')
            models={};budget.stage='training'
            for seed in (6101,6102):
                control=build('control',seed);geometry=build('geometry',seed,control)
                for arm,head in (('control',control),('geometry',geometry)):
                    name=key(seed,arm);head=head.cuda();optimizer=torch.optim.AdamW(head.parameters(),lr=3e-4,weight_decay=0.)
                    if (RUN/f'{name}_RESULT.json').exists():
                        result=read(RUN/f'{name}_RESULT.json');path=RUN/f'{name}_step3000.pt'
                        if runtime.data.sha(path)!=result['checkpoint_sha256']:raise ValueError('Completed head changed')
                        head.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['head']);head.eval();models[name]=head;continue
                    start=0
                    if resume and (RUN/f'{name}_paused.pt').exists():
                        payload=torch.load(RUN/f'{name}_paused.pt',map_location='cpu',weights_only=False)
                        if payload['step']!=budget.state['completed_steps'][name] or payload['contract_digest']!=c['contract_sha256']:raise ValueError('Paused head cursor/source differs')
                        head.load_state_dict(payload['head']);optimizer.load_state_dict(payload['optimizer']);runtime.model.restore_rng(payload['rng']);start=payload['step']
                    elif budget.state['completed_steps'][name]:raise Incomplete('Unrecovered head state; no implicit replay')
                    for step in range(start+1,3001):
                        indices=plan[step-1]
                        if runtime.stop_requested():
                            target=RUN/f'{name}_paused.pt'
                            if target.exists():
                                history=RUN/'pause_history';history.mkdir(exist_ok=True);os.replace(target,history/f'{time.time_ns()}_{target.name}')
                            save(target,dict(step=step-1,head=head.state_dict(),optimizer=optimizer.state_dict(),rng=runtime.model.rng_state(),contract_digest=c['contract_sha256']))
                            raise runtime.common_pause('STOP at complete update; newG3pause saved, no automatic replay')
                        budget.reserve(f'{name}|{step}',dict(updates=1,train_windows=64));batch=data[(seed,'train')]
                        prediction=head(features(batch['coords'][indices],batch['states'][indices],arm))
                        loss=torch.nn.functional.smooth_l1_loss(prediction,batch['labels'][indices],beta=.02)
                        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite geometry-pilot loss')
                        optimizer.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True);optimizer.step()
                        budget.state['completed_steps'][name]=step
                        runtime.append(RUN/f'{name}_TRAINING.jsonl',dict(step=step,loss=float(loss.detach()),gradient_norm=float(norm)))
                        budget.commit()
                        if step%500==0:save(RUN/f'{name}_step{step}.pt',dict(step=step,head=head.state_dict(),optimizer=optimizer.state_dict(),rng=runtime.model.rng_state(),contract_digest=c['contract_sha256']))
                    metrics={};head.eval()
                    for split in ('train','validation'):
                        batch=data[(seed,split)];budget.reserve(f'{name}|final{split}',dict(diagnostic_windows=len(batch['coords'])))
                        with torch.inference_mode():pred=head(features(batch['coords'],batch['states'],arm));metrics[split]=float(torch.nn.functional.smooth_l1_loss(pred,batch['labels'],beta=.02))
                        budget.commit()
                    models[name]=head
                    atomic(RUN/f'{name}_RESULT.json',dict(status='COMPLETE_FIXED3000',seed=seed,arm=arm,step=3000,parameters=sum(p.numel() for p in head.parameters()),final_split_metrics=metrics,checkpoint_sha256=runtime.data.sha(RUN/f'{name}_step3000.pt')))
            atomic(RUN/'ENDPOINTS_SEALED.json',dict(contract_digest=c['contract_sha256'],models=[read(RUN/f'{key(s,a)}_RESULT.json') for s,a in MODELS]))
            budget.tick(force=True);budget.stage='evaluation';counter=CountedUnits(budget);backend=CountedBackend(counter);rows=[]
            try:
                for reference in c['resets']:
                    for seed,arm in MODELS:
                        if runtime.stop_requested():raise runtime.common_pause('STOP at full episode boundary')
                        name=key(seed,arm);unit=f'{name}|{reference["seed"]}'
                        if unit in budget.state.setdefault('completed_episodes',[]):
                            rows.append(common.episode_unit(RUN,'geometry_development',unit)[0]);continue
                        counter.reserve(unit,dict(attempts=1,actions=1000,queries=167,physics=50000,renders=2004));backend.key=unit;chunks=[]
                        class Server:
                            def synchronize(self):torch.cuda.synchronize()
                            def chunk(self,window):
                                counter.count(unit,'queries');budget.tick()
                                with torch.inference_mode():
                                    image,state=servers[seed].prepare_window(window)
                                    coords=servers[seed].readout[0](servers[seed].backbone(image)).reshape(1,4,32,2)
                                    pred=models[name](features(coords,state.reshape(1,2,5),arm))
                                    value=servers[seed].stats.unnormalize(pred.cpu().numpy())[0]
                                chunks.append(value.copy());return value
                        guard=ResetGuard(backend,reference['initial_state_sha256'])
                        row,arrays=rollout.trajectory(guard,Server(),condition=common.condition_for_cell('home'),reset_seed=reference['seed'],inference_seed=reference['seed']+1000000,mode='h6',horizon=6,executed_length=6,max_steps=1000,record_images=False)
                        if not row['valid']:raise Incomplete('Invalid original development unit; no replacement')
                        expected=dict(attempts=1,actions=row['steps'],queries=row['generations'],physics=row['steps']*50,renders=row['steps']*2+4)
                        if counter.actual[unit]!=expected:raise ValueError('Actual native/control/query counters differ')
                        arrays['raw_chunks6']=np.asarray(chunks)
                        if not np.array_equal(arrays['raw_chunks6'].reshape(-1,2)[:row['steps']],arrays['action_xy']):raise ValueError('Served/executed H6 lanes differ')
                        row.update(model=name,seed=seed,arm=arm,initial_state_sha256=guard.fingerprint)
                        common.episode_unit(RUN,'geometry_development',unit,row=row,arrays=arrays);budget.state['completed_episodes'].append(unit);counter.commit(unit);rows.append(row)
                        print(json.dumps(dict(done=len(rows),model=name,success=row['success'])),flush=True)
            finally:backend.close()
            for row in rows:
                budget.tick();saved,trace=common.episode_unit(RUN,'geometry_development',f'{row["model"]}|{row["reset_seed"]}')
                d=np.linalg.norm(trace['block_xy']-trace['target_xy'],axis=1);hits=np.flatnonzero((d<=.015)&(trace['yaw_error_deg']<=5))
                if bool(len(hits))!=row['success'] or (len(hits) and hits[0]!=row['steps']) or (not len(hits) and row['steps']!=1000):raise ValueError('Saved first-hit/timeout mismatch')
                if not np.allclose(d,trace['dxy'],atol=1e-12,rtol=0) or not np.array_equal(trace['raw_chunks6'].reshape(-1,2)[:row['steps']],trace['action_xy']):raise ValueError('Saved geometry/action trace differs')
            comparisons={}
            previous={s:{} for s in (6101,6102)}
            with (ROOT/'reports/readout_endpoint_eval_rebuild_20261017/MODEL_ROOT_RESULTS.csv').open(newline='',encoding='utf8') as stream:
                for row in csv.DictReader(stream):
                    for seed in (6101,6102):
                        if row['model']==f'task_spatial_seed{seed}':previous[seed][int(row['root'])]=int(row['success']=='True')
            for seed in (6101,6102):
                base={r['reset_seed']:int(r['success']) for r in rows if r['model']==key(seed,'control')};candidate={r['reset_seed']:int(r['success']) for r in rows if r['model']==key(seed,'geometry')}
                comparisons[str(seed)]=dict(geometry_minus_plain=paired_reading(base,candidate),geometry_minus_saved_oldspatial=paired_reading(previous[seed],candidate),historical_comparison_is_practical_not_singlefactor_causal=True)
            budget.tick(force=True);budget.close('COMPLETE');budget.check_caps()
            positive=all(v['geometry_minus_plain']['difference_pp']>0 and v['geometry_minus_saved_oldspatial']['difference_pp']>=0 for v in comparisons.values())
            atomic(RUN/'RESULT.json',dict(status='COMPLETE',contract_digest=c['contract_sha256'],comparisons=comparisons,rows=rows,reading='development_package_gain_and_old_skill_retained' if positive else 'no_qualified_geometry_package_gain',not_independent_confirmation=True))
            atomic(RUN/'PIPELINE_STATE.json',dict(status='COMPLETE',contract_digest=c['contract_sha256']))
        except runtime.common_pause as error:
            if budget:budget.close('PAUSED')
            atomic(RUN/'PAUSE_RESULT.json',dict(reason=str(error),resume_requires_exact_saved_scope=True))
        except BaseException as error:
            if budget:budget.close('INCOMPLETE')
            atomic(RUN/'INCOMPLETE.json',dict(error_type=type(error).__name__,error=str(error),no_automatic_retry=True));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','resume','status','monitor','pause'])
    args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command in ('run','resume'):run(resume=args.command=='resume')
    elif args.command=='pause':atomic(RUN/'STOP',dict(source='explicit G3operator pause',utc=common.now_utc()))
    else:
        runtime.RUN=RUN;runtime.status(watch=args.command=='monitor')
