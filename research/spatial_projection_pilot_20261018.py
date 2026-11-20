"""Single-source rank4 projection plasticity; fixed data, one finite pilot."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research import same_source_learning_20261018 as old
from research import spatial_projection_model_20261018 as architecture
g,robust,runtime,common,dataio=old.g,old.robust,old.runtime,old.common,old.dataio
PLAN=ROOT/'plans/20261018_spatial_projection_pilot'
REPORT=ROOT/'reports/spatial_projection_pilot_20261018'
RUN=ROOT/'runs/spatial_projection_pilot_20261018'
atomic=robust.atomic
ARMS=('control','candidate')
CAPS=dict(updates=6000,train_windows=384000,train_projection_images=1536000,
    diagnostic_windows=2678,diagnostic_projection_images=10712,
    equivalence_windows=16,equivalence_projection_images=64,
    new_backbone_windows=173,new_backbone_images=692,constructor_backbone_forwards=7,constructor_image_units=7,initializations=7,
    attempts=40,actions=40000,queries=6680,physics=2000000,renders=80160,
    online_backbone_windows=6680,online_backbone_images=26720,online_projection_images=26720)


def read(p):return dataio.read(p)
def save(path,payload):old.prior.RUN=RUN;old.prior.save(path,payload)


def prepare():
    start=time.monotonic()
    if (PLAN/'CONTRACT.json').exists() or (RUN/'BUDGET.json').exists():raise FileExistsError('Preserve existing projection pilot')
    ticket=read(REPORT/'CPU_QUALIFICATION.json')
    if ticket['status']!='PASS' or ticket['model_sha256']!=dataio.sha(architecture.__file__):raise ValueError('Actual rank4 qualification missing')
    parent=read(old.PLAN/'CONTRACT.json');dispatch=ROOT/'scripts/run.ps1'
    g.verify_sources({p:h for p,h in parent['source_manifest'].items() if Path(p)!=dispatch})
    paths={Path(p) for p in parent['source_manifest']}
    paths.update([Path(__file__),Path(architecture.__file__),REPORT/'CPU_QUALIFICATION.json',REPORT/'qualify_cpu.py',REPORT/'audit_result.py',
        PLAN/'DESIGN.md',PLAN/'CPU_QUALIFICATION_CONTRACT_V2.json',ROOT/'operations/spatial_projection/control.py',
        ROOT/'webhelp/chatgpt_review/c040_data_learning_completed_decision_20261018_v2/LOCAL_REVIEW.md'])
    oldmaps={}
    for part in ('train','validation'):
        p=g.CACHE/f'task_{part}_backbone_cache.npz';identity=parent['source_manifest'].get(str(p))
        if not identity or dataio.sha(p)!=identity:raise ValueError('Qualified old maps unavailable; do not re-extract them')
        oldmaps[part]=dict(path=str(p),sha256=identity);paths.add(p)
    c=dict(schema='source6101-rank4-spatial-projection-plasticity-v1',authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; new finite Astra execution package after human continue',
        source_manifest={str(p.resolve()):dataio.sha(p) for p in sorted(paths)},old_map_assets=oldmaps,
        source=6101,arms=list(ARMS),resets=parent['resets'],head_seed=6101,adapter_seed=840101,rank=4,scaling=1.,
        A_initializer='Kaiming-uniform(a=sqrt5),isolated CPU RNG840101',B_initializer='zero',base_projection_frozen=True,base_bias_frozen=True,CNN_frozen=True,
        head_parameters=138252,adapter_parameters=2176,candidate_trainable=140428,
        stage_caps_s=dict(preparation=900,training=1200,evaluation=1500),total_activity_cap_s=3600,
        persistent_bytes=2*1024**3,free_floor_bytes=1024**3,counter_caps=CAPS,
        inputs_json=str(old.PLAN/'INPUTS.json'),batch_indices=str(old.PLAN/'FIXED_BATCH_INDICES.npz'),
        indices='Botharms main48+candidate16 from completed fixed plan; same24old+5new data, no resampling or normalization refit',
        optimizer=dict(name='AdamW',lr=3e-4,weight_decay=0.,clip=10.,updates=3000,batch=64),
        loss='original normalized absoluteXY SmoothL1beta.02mean',precision='FP32;cudnnTF32True/matmulTF32False/deterministicTrue',
        final_diagnostics=dict(old_train=945,validation=223,new_train=171,total=2678),
        new_map_windows=171,new_map_rechecks=[0,170],CPU_qualification=ticket,
        equivalence_cases=[dict(arm=a,split=s,index=i) for a in ARMS for s,i in [('old_train',0),('old_train',31),('new_train',0),('new_train',170)]],
        equivalence='Eachcase unmerged vs merged exactly2calls,16policywindowsmax;physicalatol1e-7/rtol0;no retries',
        primary='all40valid AND candidate-control netgain>0 AND2losses<=rescues ANDcandidate>=12/20; otherwise close exact rank4 version',
        independent_confirmation=False,new_roots=0,teacher_calls=0,
        scope='Conditional opened-development source6101 spatial-readout plasticity baseline; not CNNinformation recovery, novelty or cross-source confirmation',
        pause='Full committed new-map window or optimizer update or complete episode; no pendingUNKNOWN replay; no arbitrary midphysics resume claim')
    c['contract_sha256']=runtime.digest(c);atomic(PLAN/'CONTRACT.json',c);RUN.mkdir(exist_ok=True)
    atomic(RUN/'BUDGET.json',dict(contract_digest=c['contract_sha256'],spent_s=dict(preparation=ticket['activity_s']+time.monotonic()-start,training=0.,evaluation=0.),
        actual={k:0 for k in CAPS},pending=None,session_open=None,completed_steps={a:0 for a in ARMS},new_cache_cursor=0,new_map_chain='0'*64,status='PREPARED'))
    atomic(PLAN/'LOCAL_ACCEPTANCE.json',dict(accepted=True,contract_digest=c['contract_sha256'],basis='Five bounded CPUwindowsPASS;oldmapidentity;Astra single execution definition'))
    print(json.dumps(dict(status='FROZEN',contract=c['contract_sha256'],cpu_policy_windows=ticket['used_policy_windows'])))


def make_server(budget):
    import lerobot.policies.diffusion.modeling_diffusion as module
    budget.reserve('initialize|'+str(budget.state['actual']['initializations']),dict(initializations=1,constructor_backbone_forwards=1,constructor_image_units=1))
    original=module.get_output_shape;seen=[]
    def counted(model,shape):
        if tuple(shape)!=(1,3,224,224):raise ValueError('Unexpectedconstructorprobe')
        seen.append(tuple(shape));return original(model,shape)
    module.get_output_shape=counted
    try:server=robust.aligned.AlignedServer('task','spatial',6101,read(g.assets.OUT/'BACKBONE_ASSET_MANIFEST.json'))
    finally:module.get_output_shape=original
    if len(seen)!=1:raise ValueError('Original one CPUconstructorprobe required')
    server.readout.eval();server.readout.requires_grad_(False)
    atomic(RUN/'ENCODER_IDENTITY.json',dict(**server.identity,constructor_probe_shapes=seen,source=6101))
    budget.commit();return server


def datasets(c,budget,server,meta):
    import torch
    path=RUN/'NEW_MAPS.npy';aux=RUN/'NEW_MAP_AUX.npz';cursor=budget.state['new_cache_cursor']
    runtime.require_storage([RUN],c['persistent_bytes'],c['free_floor_bytes'],80*1024**2 if not path.exists() else 1024**2)
    maps=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=np.float32,shape=(171,4,512,7,7))
    states=np.zeros((171,2,5),np.float32);labels=np.zeros((171,6,2),np.float32);chain='0'*64
    if cursor:
        if not aux.exists() or dataio.sha(aux)!=budget.state['new_aux_sha256']:raise ValueError('Missingqualifiedcacheprefix')
        with np.load(aux,allow_pickle=False) as z:
            if int(z['cursor'])!=cursor:raise ValueError('Cachecursoridentity')
            states[:]=z['states'];labels[:]=z['labels']
        for i in range(cursor):chain=hashlib.sha256(chain.encode('ascii')+np.ascontiguousarray(maps[i]).tobytes()).hexdigest()
        if chain!=budget.state['new_map_chain']:raise ValueError('Prefixmaphashdrift')
    current=None;raw=None
    for i,w in enumerate(meta['new_train']):
        if i<cursor:continue
        if runtime.stop_requested():raise runtime.common_pause('Committednew-mapwindowboundary')
        budget.reserve('newmaps|'+str(i),dict(new_backbone_windows=1,new_backbone_images=4))
        if current!=w['folder']:raw=dataio.collection_arrays(ROOT/w['folder']);current=w['folder']
        with torch.inference_mode():images,state=server.prepare_window(dataio.window(raw,w['anchor']));value=server.backbone(images)
        maps[i]=value.cpu().numpy();states[i]=state.cpu().numpy();labels[i]=raw['action_xy'][w['anchor']:w['anchor']+6]
        if not np.isfinite(maps[i]).all():raise ValueError('Nonfinitenewmaps')
        maps.flush();chain=hashlib.sha256(chain.encode('ascii')+np.ascontiguousarray(maps[i]).tobytes()).hexdigest()
        old.arrays_save(aux,states=states,labels=labels,cursor=np.array(i+1))
        budget.state.update(new_cache_cursor=i+1,new_map_chain=chain,new_aux_sha256=dataio.sha(aux));budget.commit()
    if not (RUN/'NEW_MAP_PARITY.json').exists():
        checks=[]
        for i in c['new_map_rechecks']:
            w=meta['new_train'][i];raw=dataio.collection_arrays(ROOT/w['folder'])
            budget.reserve('maprecheck|'+str(i),dict(new_backbone_windows=1,new_backbone_images=4))
            with torch.inference_mode():images,state=server.prepare_window(dataio.window(raw,w['anchor']));live=server.backbone(images).cpu().numpy()
            difference=float(abs(live-maps[i]).max())
            if not np.allclose(live,maps[i],atol=1e-6,rtol=0) or not np.array_equal(state.cpu().numpy(),states[i]):raise ValueError('Newmap/liveinputparity')
            checks.append(dict(index=i,backbone_maxabs=difference));budget.commit()
        atomic(RUN/'NEW_MAP_PARITY.json',dict(status='PASS',checks=checks,maps_sha256=dataio.sha(path),aux_sha256=dataio.sha(aux)))
    data={'new_train':dict(maps=torch.from_numpy(np.array(maps,copy=True)).cuda(),states=torch.from_numpy(states).cuda(),labels=torch.from_numpy(server.stats.normalize(labels).astype(np.float32)).cuda())}
    del maps
    for split,key in [('old_train','train'),('validation','validation')]:
        with np.load(c['old_map_assets'][key]['path'],allow_pickle=False) as z:
            data[split]=dict(maps=torch.from_numpy(z['maps'].copy()).cuda(),states=torch.from_numpy(z['states'].copy()).cuda(),labels=torch.from_numpy(server.stats.normalize(z['labels']).astype(np.float32)).cuda())
    return data


def diagnostics(model,batch,windows,arm,part,budget):
    import torch
    n=len(windows);budget.reserve(arm+'|diagnostic|'+part,dict(diagnostic_windows=n,diagnostic_projection_images=n*4))
    with torch.inference_mode():value=model(batch['maps'],batch['states']);loss=torch.nn.functional.smooth_l1_loss(value,batch['labels'],beta=.02)
    p=RUN/f'{arm}_{part}_diagnostic.npz'
    old.arrays_save(p,action_normalized=value.cpu().numpy(),action_target_normalized=batch['labels'].cpu().numpy(),episode_id=np.array([w['episode_id'] for w in windows]),anchor=np.array([w['anchor'] for w in windows]))
    pred=value.cpu().numpy();target=batch['labels'].cpu().numpy();per=[]
    for eid in sorted({w['episode_id'] for w in windows}):
        mask=np.array([w['episode_id']==eid for w in windows]);d=abs(pred[mask].astype(np.float64)-target[mask])
        per.append(dict(episode_id=eid,windows=int(mask.sum()),action_loss=float(np.where(d<.02,.5*d*d/.02,d-.01).mean())))
    budget.commit();return dict(action_loss=float(loss),per_trajectory=per,arrays_sha256=dataio.sha(p))


def train(c,budget,data,meta,server,indices,resume):
    import torch
    models={};pair={a:architecture.build(server.readout[0],a=='candidate',6101) for a in ARMS}
    hashes={a:runtime.smoke.recursive_hash(v.state_dict()) for a,v in pair.items()}
    if hashes['control']!=hashes['candidate']:raise ValueError('Unpairedinitialstate')
    atomic(RUN/'INITIALIZATION.json',dict(hashes=hashes,head_seed=6101,adapter_seed=840101,B_zero=True))
    for arm,model in pair.items():
        model=model.cuda();optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-4,weight_decay=0.)
        if (RUN/f'{arm}_RESULT.json').exists():
            r=read(RUN/f'{arm}_RESULT.json');path=RUN/f'{arm}_step3000.pt'
            if dataio.sha(path)!=r['checkpoint_sha256']:raise ValueError('Completedmodeldrift')
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['policy']);model.eval();models[arm]=model;continue
        first=0;paused=RUN/f'{arm}_paused.pt'
        if resume and paused.exists():
            p=torch.load(paused,map_location='cpu',weights_only=False)
            if p['contract_digest']!=c['contract_sha256'] or p['step']!=budget.state['completed_steps'][arm]:raise ValueError('Pauseidentity')
            model.load_state_dict(p['policy']);optimizer.load_state_dict(p['optimizer']);runtime.model.restore_rng(p['rng']);first=p['step']
        elif budget.state['completed_steps'][arm]:raise ValueError('No full recovery state')
        for step in range(first+1,3001):
            if runtime.stop_requested():
                if paused.exists():
                    history=RUN/'pause_history';history.mkdir(exist_ok=True);os.replace(paused,history/f'{time.time_ns()}_{paused.name}')
                save(paused,dict(step=step-1,policy=model.state_dict(),optimizer=optimizer.state_dict(),rng=runtime.model.rng_state(),contract_digest=c['contract_sha256']))
                raise runtime.common_pause('Completepolicy/AdamW/RNGupdateboundary')
            budget.reserve(arm+'|'+str(step),dict(updates=1,train_windows=64,train_projection_images=256))
            a=torch.from_numpy(indices['main48'][step-1].copy()).long().cuda();b=torch.from_numpy(indices['candidate16'][step-1].copy()).long().cuda()
            oldbatch,newbatch=data['old_train'],data['new_train']
            maps=torch.cat([oldbatch['maps'][a],newbatch['maps'][b]]);states=torch.cat([oldbatch['states'][a],newbatch['states'][b]])
            labels=torch.cat([oldbatch['labels'][a],newbatch['labels'][b]])
            prediction=model(maps,states);loss=torch.nn.functional.smooth_l1_loss(prediction,labels,beta=.02)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfiniteactionloss')
            optimizer.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True);optimizer.step()
            budget.state['completed_steps'][arm]=step;runtime.append(RUN/f'{arm}_TRAINING.jsonl',dict(step=step,loss=float(loss.detach()),gradient_norm=float(norm)))
            budget.commit()
            if step%500==0:save(RUN/f'{arm}_step{step}.pt',dict(step=step,policy=model.state_dict(),optimizer=optimizer.state_dict(),rng=runtime.model.rng_state(),contract_digest=c['contract_sha256']))
        model.eval();metric={part:diagnostics(model,data[part],meta[part],arm,part,budget) for part in meta}
        atomic(RUN/f'{arm}_RESULT.json',dict(status='COMPLETE_FIXED3000',arm=arm,metrics=metric,checkpoint_sha256=dataio.sha(RUN/f'{arm}_step3000.pt')))
        models[arm]=model
    atomic(RUN/'ENDPOINTS_SEALED.json',dict(contract_digest=c['contract_sha256'],models={a:read(RUN/f'{a}_RESULT.json') for a in ARMS}))
    return models


def qualify_exports(c,budget,models,data,server):
    import torch
    merged={a:v.merged().cuda().eval() for a,v in models.items()}
    if (RUN/'EXPORT_EQUIVALENCE.json').exists():
        record=read(RUN/'EXPORT_EQUIVALENCE.json')
        for arm in ARMS:
            if dataio.sha(RUN/f'{arm}_deployment.pt')!=record['exports'][arm]['sha256']:raise ValueError('Exportdrift')
        return merged
    checks=[]
    for case in c['equivalence_cases']:
        a,s,i=case['arm'],case['split'],case['index'];batch=data[s]
        budget.reserve(f'equivalence|{a}|{s}|{i}',dict(equivalence_windows=2,equivalence_projection_images=8))
        with torch.inference_mode():
            x=models[a](batch['maps'][i:i+1],batch['states'][i:i+1]);y=merged[a](batch['maps'][i:i+1],batch['states'][i:i+1])
        error=float(abs(server.stats.unnormalize(x.cpu().numpy())-server.stats.unnormalize(y.cpu().numpy())).max())
        if error>1e-7:raise ValueError('Merged serving equivalence failed')
        checks.append(dict(**case,physical_maxabs_m=error));budget.commit()
    exports={}
    for arm,model in merged.items():
        path=RUN/f'{arm}_deployment.pt'
        save(path,dict(step=3000,spatial=model.spatial.state_dict(),head=model.head.state_dict(),contract_digest=c['contract_sha256'],source=6101,
            merged=True,training_adapter_parameters=2176 if arm=='candidate' else 0,deployed_adapter_parameters=0))
        exports[arm]=dict(sha256=dataio.sha(path),merged=True)
    atomic(RUN/'EXPORT_EQUIVALENCE.json',dict(status='PASS',checks=checks,exports=exports,policy_windows=16,no_physics=True))
    return merged


def evaluate(c,budget,models,server):
    import torch
    from research.readout_endpoint_eval_20261017 import CountedBackend
    from research.short01_act_evaluation_20261017 import CountedUnits
    from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
    from research.skill_recovery import rollout
    counter=CountedUnits(budget);backend=CountedBackend(counter);rows=[]
    try:
        for reference in c['resets']:
            for arm in ARMS:
                if runtime.stop_requested():raise runtime.common_pause('Completephysicalepisodeboundary')
                unit=arm+'|'+str(reference['seed'])
                if unit in budget.state.get('completed_episodes',[]):rows.append(common.episode_unit(RUN,'projection_development',unit)[0]);continue
                counter.reserve(unit,dict(attempts=1,actions=1000,queries=167,physics=50000,renders=2004,online_backbone_windows=167,online_backbone_images=668,online_projection_images=668))
                backend.key=unit;chunks=[];normalized=[];features=[];receipts=[];native=[];snapshots=[];selected=[]
                class Server:
                    def synchronize(self):torch.cuda.synchronize()
                    def chunk(self,window):
                        for key,n in dict(queries=1,online_backbone_windows=1,online_backbone_images=4,online_projection_images=4).items():counter.count(unit,key,n)
                        budget.tick()
                        with torch.inference_mode():
                            images,state=server.prepare_window(window);maps=server.backbone(images)
                            coordinates=models[arm].spatial(maps).reshape(1,4,32,2);x=g.features(coordinates,state.reshape(1,2,5),'control');value=models[arm].head(x)
                            physical=server.stats.unnormalize(value.cpu().numpy())[0]
                        q=len(chunks);identity,fields=physical_initial_state(backend);native.append(fields)
                        receipts.append(dict(query=q,step=q*6,native_fingerprint=identity,
                            raw_rgb_sha256=[{cam:hashlib.sha256(np.ascontiguousarray(frame[cam]).tobytes()).hexdigest() for cam in ('cam_top','cam_side')} for frame in window],
                            processed_images_sha256=hashlib.sha256(images.cpu().numpy().tobytes()).hexdigest()))
                        if q in (0,1,20):selected.append(q);snapshots.append(np.stack([window[-1][cam] for cam in ('cam_top','cam_side')]))
                        chunks.append(physical.copy());normalized.append(value.cpu().numpy()[0]);features.append(x.cpu().numpy()[0]);return physical
                guard=ResetGuard(backend,reference['initial_state_sha256'])
                row,arrays=rollout.trajectory(guard,Server(),condition=common.condition_for_cell('home'),reset_seed=reference['seed'],inference_seed=reference['seed']+1000000,mode='h6',horizon=6,executed_length=6,max_steps=1000,record_images=False)
                n,q=row['steps'],row['generations'];expected=dict(attempts=1,actions=n,queries=q,physics=n*50,renders=n*2+4,online_backbone_windows=q,online_backbone_images=q*4,online_projection_images=q*4)
                if not row['valid'] or counter.actual[unit]!=expected:raise g.Incomplete('Invalidregisteredunit/counters')
                arrays.update(raw_chunks6=np.asarray(chunks),normalized_chunks6=np.asarray(normalized),head_inputs266=np.asarray(features),query_observation_receipts=np.array(json.dumps(receipts)),
                    snapshot_query_indices=np.array(selected),snapshot_current_rgb=np.asarray(snapshots),**{'initial_'+k:v for k,v in guard.initial.items()},
                    **{'native_query_'+k:np.asarray([v[k] for v in native]) for k in native[0]})
                if not np.array_equal(arrays['raw_chunks6'].reshape(-1,2)[:n],arrays['action_xy']):raise ValueError('ActualH6lanesdiffer')
                row.update(model=arm,source=6101,arm=arm,initial_state_sha256=guard.fingerprint,checkpoint_sha256=read(RUN/f'{arm}_RESULT.json')['checkpoint_sha256'])
                common.episode_unit(RUN,'projection_development',unit,row=row,arrays=arrays)
                budget.state.setdefault('completed_episodes',[]).append(unit);counter.commit(unit);rows.append(row)
                print(json.dumps(dict(done=len(rows),arm=arm,success=row['success'])),flush=True)
    finally:backend.close()
    return rows


def run(resume=False):
    import torch
    c=read(PLAN/'CONTRACT.json');state=read(RUN/'BUDGET.json');accept=read(PLAN/'LOCAL_ACCEPTANCE.json')
    if not accept['accepted'] or accept['contract_digest']!=c['contract_sha256']:raise ValueError('Qualificationmissing')
    if (RUN/'RESULT.json').exists() or (RUN/'INCOMPLETE.json').exists():raise FileExistsError('Closedrun')
    if common.owner_alive(RUN):raise ValueError('Liveowner')
    if state['pending'] or state['session_open'] or state['status']!=('PAUSED' if resume else 'PREPARED'):raise ValueError('Cleanexplicitlaunch/resumeonly')
    if resume and (RUN/'STOP').exists():
        history=RUN/'control_history';history.mkdir(exist_ok=True);os.replace(RUN/'STOP',history/f'{time.time_ns()}_STOP.json')
    runtime.RUN=RUN;runtime.atomic=atomic;old.prior.RUN=RUN
    runtime.require_storage=robust.ORIGINAL_STORAGE
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
    budget=None;server=None
    with common.worker_session(RUN,stage='source6101-rank4-spatial-projection-pilot',device='cuda'):
        try:
            budget=runtime.Budget(c,'preparation');g.verify_sources(c['source_manifest']);atomic(RUN/'MANIFEST.json',dict(contract_digest=c['contract_sha256'],scope=c['scope']))
            inputs=read(c['inputs_json']);meta=dict(old_train=inputs['old_train'],validation=inputs['old_validation'],new_train=inputs['new_windows'])
            server=make_server(budget);data=datasets(c,budget,server,meta)
            with np.load(c['batch_indices'],allow_pickle=False) as z:indices={k:z[k].copy() for k in ('main48','candidate16')}
            budget.tick(force=True);budget.stage='training';models=train(c,budget,data,meta,server,indices,resume)
            budget.tick(force=True);budget.stage='preparation';merged=qualify_exports(c,budget,models,data,server)
            budget.tick(force=True);budget.stage='evaluation';rows=evaluate(c,budget,merged,server)
            values={a:{r['reset_seed']:int(r['success']) for r in rows if r['arm']==a} for a in ARMS};v=g.paired_reading(values['control'],values['candidate'])
            promotion=v['difference_pp']>0 and 2*v['losses']<=v['rescues'] and v['candidate_successes']>=12
            server.close();server=None;budget.tick(force=True);budget.close('COMPLETE');budget.check_caps()
            atomic(RUN/'RESULT.json',dict(status='COMPLETE',contract_digest=c['contract_sha256'],contrast=v,promotion=promotion,rows=rows,
                reading='development_spatial_projection_plasticity_signal' if promotion else 'no_qualified_rank4_spatial_projection_gain',
                independent_confirmation=False,CNN_adaptation=False,novelty_established=False))
            atomic(RUN/'PIPELINE_STATE.json',dict(status='COMPLETE',contract_digest=c['contract_sha256']))
        except runtime.common_pause as exc:
            if budget:budget.close('PAUSED')
            atomic(RUN/'PAUSE_RESULT.json',dict(reason=str(exc),explicit_clean_resume_required=True))
        except BaseException as exc:
            if budget:
                try:budget.close('INCOMPLETE')
                except BaseException as secondary:atomic(RUN/'CLOSE_SECONDARY_ERROR.json',dict(primary=repr(exc),secondary=repr(secondary)))
            atomic(RUN/'INCOMPLETE.json',dict(error=repr(exc),no_automatic_retry=True));raise
        finally:
            if server is not None:
                try:server.close()
                except BaseException as secondary:atomic(RUN/'RESOURCE_CLOSE_ERROR.json',dict(error=repr(secondary),original_exception_preserved=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','resume','pause','status','monitor']);a=p.parse_args()
    if a.command=='prepare':prepare()
    elif a.command in ('run','resume'):run(a.command=='resume')
    elif a.command=='pause':atomic(RUN/'STOP',dict(source='explicitrank4operator',utc=common.now_utc()))
    else:runtime.RUN=RUN;runtime.status(watch=a.command=='monitor')
