"""One fixed48+16 same-DDPM demonstration-package learning comparison."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research import geometry_auxiliary_20261018 as prior
from research import same_source_learning_data_20261018 as dataio
g,robust,runtime,common=prior.g,prior.robust,prior.runtime,prior.common
PLAN=dataio.PLAN;REPORT=dataio.REPORT
RUN=ROOT/'runs/same_source_data_learning_20261018'
atomic=robust.atomic
MODELS=[(s,a) for s in (6101,6102) for a in ('control','candidate')]
COUNTS=dict(updates=12000,train_windows=768000,diagnostic_windows=5356,
    new_backbone_windows=173,new_backbone_images=692,new_spatial_windows=346,new_spatial_images=1384,
    constructor_backbone_forwards=14,constructor_image_units=14,initializations=7,
    attempts=80,actions=80000,queries=13360,physics=4000000,renders=160320,
    online_backbone_windows=13360,online_backbone_images=53440,
    online_spatial_windows=13360,online_spatial_images=53440)


def read(p):return dataio.read(p)
def name(s,a):return f'{a}_{s}'
def build(seed):return g.build('control',seed)


def configure():
    runtime.RUN=RUN;runtime.atomic=atomic;prior.RUN=RUN
    runtime.require_storage=lambda roots,cap,floor,temporary: robust.ORIGINAL_STORAGE(roots,cap,floor,temporary)


def save(path,payload):
    prior.RUN=RUN;prior.save(path,payload)


def arrays_save(path,**values):
    from research.skill_recovery.common import atomic_replace
    temp=path.with_name(path.name+'.tmp')
    with temp.open('xb') as f:np.savez_compressed(f,**values);f.flush();os.fsync(f.fileno())
    atomic_replace(temp,path)


def prepare():
    start=time.monotonic()
    if (PLAN/'CONTRACT.json').exists() or (RUN/'BUDGET.json').exists():raise FileExistsError('Preserve prior learning package')
    inputs=read(PLAN/'INPUTS.json');ticket=read(REPORT/'SAMPLER_AND_TARGET_PARITY.json')
    if ticket['status']!='PASS' or ticket['implementation_sha256']!=dataio.sha(__file__):raise ValueError('Current qualification missing')
    old=read(prior.PLAN/'CONTRACT.json');files={Path(p) for p in old['source_manifest']}
    g.verify_sources({p:h for p,h in old['source_manifest'].items() if Path(p)!=ROOT/'scripts/run.ps1'})
    files.update(Path(p) for p in inputs['source_sha256'])
    g.verify_sources(inputs['source_sha256'])
    for source in (6101,6102):
        files.update(prior.PARENT/f'coordinates_{source}_{part}.npz' for part in ('train','validation'))
    files.update([Path(__file__),Path(dataio.__file__),PLAN/'INPUTS.json',PLAN/'FIXED_BATCH_INDICES.npz',
        REPORT/'SAMPLER_AND_TARGET_PARITY.json',REPORT/'qualify_cpu.py',REPORT/'audit_result.py',REPORT/'PREEXECUTION_ACTIVITY.json',
        PLAN/'DESIGN.md',ROOT/'operations/same_source_learning/control.py',
        ROOT/'webhelp/chatgpt_review/c039_same_source_data_learning_20261018_v2/LOCAL_REVIEW.md'])
    c=dict(schema='same-DDPM-fixed48plus16-data-package-v1',authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; Astra/c039 scientific disposition',
        source_manifest={str(p.resolve()):dataio.sha(p) for p in sorted(files)},
        models=[dict(seed=s,arm=a,id=name(s,a)) for s,a in MODELS],resets=old['resets'],
        stage_caps_s=dict(preparation=1200,training=2400,evaluation=2400),total_activity_cap_s=6000,
        persistent_bytes=2*1024**3,free_floor_bytes=1024**3,counter_caps=COUNTS,
        batch_indices_sha256=inputs['batch_indices_sha256'],supplement_seeds=dataio.SUPPLEMENT_SEEDS,
        trainable_head_parameters=138252,head_initialization='Fresh original plain builder per source; pair tensors identical; empty AdamW state',
        action_stats='Original old24train min/max, no refit/clipping; normalizedSmoothL1beta.02mean',
        optimizer=dict(lr=3e-4,weight_decay=0.,clip=10.,updates=3000,batch=64),
        main='Original945anchor batch plan first48indices, identical in every source/arm',
        supplement='16draws episodeuniform then legalwindowuniform:controlold24,candidatenew5; no main RNG perturbation',
        final_diagnostics=dict(old_train=945,validation=223,new_train=171,total=5356),
        new_representation=inputs['feature_extraction'],unique_new_control_frames=337,
        new_check_indices=[0,170],constructor='Two originalCPUbackbone shape probes per lawful initialization; max7sessions,14probes,14imageunits; no uncharged warmup',
        primary='EACH source netgain>0 AND2*losses<=rescues ANDcandidate>=historicalspatial11or5; all80valid; else close exact25percent supplement recipe',
        scope='Success-selected same-source home data-package effect on opened development roots; not purecoverage,completevsfragment,independentconfirmation or novelmethod',
        teacher_calls=0,new_roots=0,training_episodes_new=5,new_action_targets=171,
        pause='Committed featurewindow or fulloptimizerupdate or fullphysicalepisode only; pendingUNKNOWN never automatically replayed',
        science_qualification='c039ADOPT plus actual sampler/time/label CPU qualification; first/last new cache windows rechecked before updates')
    c['contract_sha256']=runtime.digest(c);atomic(PLAN/'CONTRACT.json',c);RUN.mkdir(exist_ok=True)
    activity=read(REPORT/'PREEXECUTION_ACTIVITY.json')
    atomic(RUN/'BUDGET.json',dict(contract_digest=c['contract_sha256'],spent_s=dict(preparation=ticket.get('cumulative_activity_s',ticket['activity_s'])+activity['input_preparation_tool_wall_s']+time.monotonic()-start,training=0.,evaluation=0.),
        actual={k:0 for k in COUNTS},pending=None,session_open=None,completed_steps={name(s,a):0 for s,a in MODELS},new_cache_cursor=0,status='PREPARED'))
    atomic(PLAN/'LOCAL_ACCEPTANCE.json',dict(accepted=True,contract_digest=c['contract_sha256'],standing_authority=True,
        basis='Exact source-qualified171targets andsampler parity; CPU head/optimizer checks; c039 local disposition; no additional physicalsmoke'))
    print(json.dumps(dict(status='FROZEN',contract=c['contract_sha256'],models=4,updates=12000,diagnostics=5356)))


def make_servers(budget):
    import torch
    import lerobot.policies.diffusion.modeling_diffusion as module
    from research.readout_recovery_20261017 import tensor_hash
    budget.reserve('initialize|'+str(budget.state['actual']['initializations']),dict(initializations=1,constructor_backbone_forwards=2,constructor_image_units=2))
    original=module.get_output_shape;observed=[]
    def counted(backbone,shape):
        if tuple(shape)!=(1,3,224,224):raise ValueError('Originalconstructorprobe shape differs')
        observed.append(tuple(shape));return original(backbone,shape)
    module.get_output_shape=counted
    try:servers={s:robust.aligned.AlignedServer('task','spatial',s,read(g.assets.OUT/'BACKBONE_ASSET_MANIFEST.json')) for s in (6101,6102)}
    finally:module.get_output_shape=original
    if len(observed)!=2:raise ValueError('Expectedexact2CPUconstructor probes')
    identity={str(s):dict(backbone=tensor_hash(v.backbone.state_dict()),camera_order=v.camera_order,
        configuration=dataio.sha(g.assets.ART/'config.json'),features=dataio.sha(g.assets.ART/'features.json'),
        preprocessor=dataio.sha(g.assets.ART/'policy_preprocessor.json'),normalizer=dataio.sha(g.assets.ART/'policy_preprocessor_step_3_normalizer_processor.safetensors')) for s,v in servers.items()}
    if identity['6101']!=identity['6102']:raise ValueError('Cannot share differing frozen backbones or input paths')
    for server in servers.values():server.readout.eval();server.readout.requires_grad_(False)
    atomic(RUN/'SHARED_ENCODER_IDENTITY.json',dict(verified_same=True,sources=identity,constructor_probes=observed))
    budget.commit();return servers


def extract(c,budget,servers,metadata):
    import torch
    count=171;path=RUN/'NEW_COORDINATES.npz';cursor=budget.state['new_cache_cursor']
    coords=np.zeros((2,count,4,32,2),np.float32);states=np.zeros((count,2,5),np.float32);labels=np.zeros((count,6,2),np.float32)
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            coords[:]=z['coords'];states[:]=z['states'];labels[:]=z['labels']
            if int(z['cursor'])!=cursor:raise ValueError('Savedcachecursor differs')
    elif cursor:raise ValueError('No savedcacheprefix')
    current=None;raw=None
    for i,item in enumerate(metadata['new_train']):
        if i<cursor:continue
        if runtime.stop_requested():raise runtime.common_pause('STOP after committed featurewindow')
        budget.reserve('newfeatures|'+str(i),dict(new_backbone_windows=1,new_backbone_images=4,new_spatial_windows=2,new_spatial_images=8))
        if current!=item['folder']:raw=dataio.collection_arrays(ROOT/item['folder']);current=item['folder']
        window=dataio.window(raw,item['anchor'])
        with torch.inference_mode():
            images,state=servers[6101].prepare_window(window);maps=servers[6101].backbone(images)
            for slot,s in enumerate((6101,6102)):coords[slot,i]=servers[s].readout[0](maps).reshape(4,32,2).cpu().numpy()
        states[i]=state.cpu().numpy();labels[i]=raw['action_xy'][item['anchor']:item['anchor']+6]
        if not np.isfinite(coords[:,i]).all() or abs(coords[:,i]).max()>1.000001:raise ValueError('Invalidnewcoordinates')
        arrays_save(path,coords=coords,states=states,labels=labels,cursor=np.array(i+1))
        budget.state['new_cache_cursor']=i+1;budget.commit()
    if not (RUN/'NEW_CACHE_PARITY.json').exists():
        rows=[]
        for i in c['new_check_indices']:
            item=metadata['new_train'][i];raw=dataio.collection_arrays(ROOT/item['folder']);window=dataio.window(raw,item['anchor'])
            budget.reserve('newrecheck|'+str(i),dict(new_backbone_windows=1,new_backbone_images=4,new_spatial_windows=2,new_spatial_images=8))
            with torch.inference_mode():
                images,state=servers[6101].prepare_window(window);maps=servers[6101].backbone(images)
                for slot,s in enumerate((6101,6102)):
                    live=servers[s].readout[0](maps).reshape(4,32,2).cpu().numpy()
                    if not np.allclose(live,coords[slot,i],atol=1e-6,rtol=0):raise ValueError('Newcache/livecoordinate mismatch')
            if not np.array_equal(state.cpu().numpy(),states[i]) or not np.array_equal(labels[i],raw['action_xy'][item['anchor']:item['anchor']+6]):raise ValueError('Newstate/target parity differs')
            rows.append(dict(index=i,episode=item['episode_id'],anchor=item['anchor'],passed=True));budget.commit()
        atomic(RUN/'NEW_CACHE_PARITY.json',dict(status='PASS',rows=rows,arrays_sha256=dataio.sha(path),no_extra_physics=True))
    result={};stats=servers[6101].stats
    for slot,s in enumerate((6101,6102)):
        result[s,'new_train']=dict(x=g.features(torch.from_numpy(coords[slot].copy()).cuda(),torch.from_numpy(states.copy()).cuda(),'control'),
            labels=torch.from_numpy(stats.normalize(labels).astype(np.float32)).cuda())
        for split,part in (('old_train','train'),('validation','validation')):
            with np.load(prior.PARENT/f'coordinates_{s}_{part}.npz',allow_pickle=False) as z:
                result[s,split]=dict(x=g.features(torch.from_numpy(z['coords'].copy()).cuda(),torch.from_numpy(z['states'].copy()).cuda(),'control'),
                    labels=torch.from_numpy(stats.normalize(z['labels']).astype(np.float32)).cuda())
    return result


def diagnostics(head,batch,windows,model_id,split,budget):
    import torch
    budget.reserve(model_id+'|diagnostic|'+split,dict(diagnostic_windows=len(windows)))
    with torch.inference_mode():action=head(batch['x']);loss=torch.nn.functional.smooth_l1_loss(action,batch['labels'],beta=.02)
    values=dict(action_normalized=action.cpu().numpy(),action_target_normalized=batch['labels'].cpu().numpy(),
        episode_id=np.array([w['episode_id'] for w in windows]),anchor=np.array([w['anchor'] for w in windows]))
    path=RUN/f'{model_id}_{split}_diagnostic.npz';arrays_save(path,**values)
    per=[]
    for eid in sorted(set(values['episode_id'])):
        mask=values['episode_id']==eid;delta=abs(values['action_normalized'][mask].astype(np.float64)-values['action_target_normalized'][mask])
        per.append(dict(episode_id=eid,windows=int(mask.sum()),action_loss=float(np.where(delta<.02,.5*delta**2/.02,delta-.01).mean())))
    budget.commit();return dict(action_loss=float(loss),per_trajectory=per,arrays_sha256=dataio.sha(path))


def run(resume=False):
    import torch
    from research.readout_endpoint_eval_20261017 import CountedBackend
    from research.short01_act_evaluation_20261017 import CountedUnits
    from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
    from research.skill_recovery import rollout
    c=read(PLAN/'CONTRACT.json');state=read(RUN/'BUDGET.json');accept=read(PLAN/'LOCAL_ACCEPTANCE.json')
    if not accept['accepted'] or accept['contract_digest']!=c['contract_sha256']:raise ValueError('Missingqualification')
    if (RUN/'RESULT.json').exists() or (RUN/'INCOMPLETE.json').exists():raise FileExistsError('Closedrun, no replay')
    if common.owner_alive(RUN):raise ValueError('Liveowner')
    if state['pending'] or state['session_open'] or state['status']!=('PAUSED' if resume else 'PREPARED'):raise ValueError('Explicit clean launch/resume only')
    if resume and (RUN/'STOP').exists():
        folder=RUN/'control_history';folder.mkdir(exist_ok=True);os.replace(RUN/'STOP',folder/f'{time.time_ns()}_STOP.json')
    configure();torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
    budget=None;servers={}
    with common.worker_session(RUN,stage='same-source-fixed25percent-learning',device='cuda'):
        try:
            budget=runtime.Budget(c,'preparation');g.verify_sources(c['source_manifest'])
            atomic(RUN/'MANIFEST.json',dict(contract_digest=c['contract_sha256'],scope=c['scope']))
            inputs=read(PLAN/'INPUTS.json');metadata=dict(old_train=inputs['old_train'],validation=inputs['old_validation'],new_train=inputs['new_windows'])
            servers=make_servers(budget);data=extract(c,budget,servers,metadata)
            with np.load(PLAN/'FIXED_BATCH_INDICES.npz',allow_pickle=False) as z:indices={k:z[k].copy() for k in z.files}
            models={};budget.tick(force=True);budget.stage='training'
            for source in (6101,6102):
                pair={arm:build(source) for arm in ('control','candidate')}
                hashes={arm:runtime.smoke.recursive_hash(head.state_dict()) for arm,head in pair.items()}
                if hashes['control']!=hashes['candidate']:raise ValueError('Unpairedheadinitialization')
                atomic(RUN/f'INITIALIZATION_{source}.json',dict(hashes=hashes,source=source,head_parameters=138252,optimizer_starts_empty=True))
                for arm,head in pair.items():
                    model_id=name(source,arm);head=head.cuda();optimizer=torch.optim.AdamW(head.parameters(),lr=3e-4,weight_decay=0.)
                    if (RUN/f'{model_id}_RESULT.json').exists():
                        prior_result=read(RUN/f'{model_id}_RESULT.json');file=RUN/f'{model_id}_step3000.pt'
                        if dataio.sha(file)!=prior_result['checkpoint_sha256']:raise ValueError('Completedendpointdrift')
                        head.load_state_dict(torch.load(file,map_location='cpu',weights_only=False)['head']);head.eval();models[model_id]=head;continue
                    first=0
                    if resume and (RUN/f'{model_id}_paused.pt').exists():
                        payload=torch.load(RUN/f'{model_id}_paused.pt',map_location='cpu',weights_only=False)
                        if payload['step']!=budget.state['completed_steps'][model_id] or payload['contract_digest']!=c['contract_sha256']:raise ValueError('Pauseidentitydiffers')
                        head.load_state_dict(payload['head']);optimizer.load_state_dict(payload['optimizer']);runtime.model.restore_rng(payload['rng']);first=payload['step']
                    elif budget.state['completed_steps'][model_id]:raise ValueError('Missingcompletecheckpoint')
                    for step in range(first+1,3001):
                        if runtime.stop_requested():
                            path=RUN/f'{model_id}_paused.pt'
                            if path.exists():
                                history=RUN/'pause_history';history.mkdir(exist_ok=True);os.replace(path,history/f'{time.time_ns()}_{path.name}')
                            save(path,dict(step=step-1,head=head.state_dict(),optimizer=optimizer.state_dict(),rng=runtime.model.rng_state(),contract_digest=c['contract_sha256']))
                            raise runtime.common_pause('Completeoptimizer/RNGupdateboundary')
                        budget.reserve(model_id+'|'+str(step),dict(updates=1,train_windows=64))
                        main=torch.from_numpy(indices['main48'][step-1].copy()).long().cuda()
                        supp=torch.from_numpy(indices[arm+'16'][step-1].copy()).long().cuda()
                        supplement=data[source,'old_train' if arm=='control' else 'new_train']
                        x=torch.cat([data[source,'old_train']['x'][main],supplement['x'][supp]])
                        y=torch.cat([data[source,'old_train']['labels'][main],supplement['labels'][supp]])
                        prediction=head(x);loss=torch.nn.functional.smooth_l1_loss(prediction,y,beta=.02)
                        if not torch.isfinite(loss):raise FloatingPointError('Nonfiniteactionloss')
                        optimizer.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True);optimizer.step()
                        budget.state['completed_steps'][model_id]=step
                        runtime.append(RUN/f'{model_id}_TRAINING.jsonl',dict(step=step,loss=float(loss.detach()),gradient_norm=float(norm)))
                        budget.commit()
                        if step%500==0:save(RUN/f'{model_id}_step{step}.pt',dict(step=step,head=head.state_dict(),optimizer=optimizer.state_dict(),rng=runtime.model.rng_state(),contract_digest=c['contract_sha256']))
                    head.eval();metric={part:diagnostics(head,data[source,part],metadata[part],model_id,part,budget) for part in metadata}
                    export=RUN/f'{model_id}_deployment.pt';save(export,dict(step=3000,head=head.state_dict(),source=source,parameters=138252,contract_digest=c['contract_sha256']))
                    atomic(RUN/f'{model_id}_RESULT.json',dict(status='COMPLETE_FIXED3000',source=source,arm=arm,metrics=metric,
                        checkpoint_sha256=dataio.sha(RUN/f'{model_id}_step3000.pt'),deployment_sha256=dataio.sha(export)))
                    models[model_id]=head
            atomic(RUN/'ENDPOINTS_SEALED.json',dict(contract_digest=c['contract_sha256'],models={m:read(RUN/f'{m}_RESULT.json') for m in models}))
            atomic(RUN/'ACTUAL_RUNTIME_FLAGS.json',dict(conv_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),cuda=torch.version.cuda,torch=torch.__version__,precision='float32'))
            budget.tick(force=True);budget.stage='evaluation';counter=CountedUnits(budget);backend=CountedBackend(counter);rows=[]
            try:
                for reference in c['resets']:
                    for source,arm in MODELS:
                        if runtime.stop_requested():raise runtime.common_pause('Completeevaluationepisodeboundary')
                        model_id=name(source,arm);unit=model_id+'|'+str(reference['seed'])
                        if unit in budget.state.get('completed_episodes',[]):rows.append(common.episode_unit(RUN,'data_development',unit)[0]);continue
                        counter.reserve(unit,dict(attempts=1,actions=1000,queries=167,physics=50000,renders=2004,
                            online_backbone_windows=167,online_backbone_images=668,online_spatial_windows=167,online_spatial_images=668))
                        backend.key=unit;chunks=[];features=[];normalized=[];receipts=[];snapshots=[];snapshot_indices=[]
                        natives=[]
                        class Server:
                            def synchronize(self):torch.cuda.synchronize()
                            def chunk(self,window):
                                counter.count(unit,'queries');budget.tick()
                                for key,n in dict(online_backbone_windows=1,online_backbone_images=4,online_spatial_windows=1,online_spatial_images=4).items():counter.count(unit,key,n)
                                with torch.inference_mode():
                                    images,state=servers[source].prepare_window(window);coords=servers[source].readout[0](servers[source].backbone(images)).reshape(1,4,32,2)
                                    x=g.features(coords,state.reshape(1,2,5),'control');value=models[model_id](x)
                                    physical=servers[source].stats.unnormalize(value.cpu().numpy())[0]
                                import hashlib
                                native_id,native_fields=physical_initial_state(backend);natives.append(native_fields)
                                q=len(chunks);receipts.append(dict(query=q,step=q*6,native_fingerprint=native_id,
                                    raw_rgb_sha256=[{cam:hashlib.sha256(np.ascontiguousarray(frame[cam]).tobytes()).hexdigest() for cam in ('cam_top','cam_side')} for frame in window],
                                    processed_images_sha256=hashlib.sha256(images.cpu().numpy().tobytes()).hexdigest()))
                                if q in (0,1,20):snapshots.append(np.stack([window[-1][cam] for cam in ('cam_top','cam_side')]));snapshot_indices.append(q)
                                chunks.append(physical.copy());features.append(x.cpu().numpy()[0]);normalized.append(value.cpu().numpy()[0]);return physical
                        guard=ResetGuard(backend,reference['initial_state_sha256'])
                        row,arrays=rollout.trajectory(guard,Server(),condition=common.condition_for_cell('home'),reset_seed=reference['seed'],inference_seed=reference['seed']+1000000,
                            mode='h6',horizon=6,executed_length=6,max_steps=1000,record_images=False)
                        n,q=row['steps'],row['generations'];expected=dict(attempts=1,actions=n,queries=q,physics=n*50,renders=n*2+4,
                            online_backbone_windows=q,online_backbone_images=q*4,online_spatial_windows=q,online_spatial_images=q*4)
                        if not row['valid'] or counter.actual[unit]!=expected:raise g.Incomplete('Invalidregisteredunit or counter disagreement')
                        arrays.update(raw_chunks6=np.asarray(chunks),head_inputs266=np.asarray(features),normalized_chunks6=np.asarray(normalized),
                            query_observation_receipts=np.array(json.dumps(receipts)),snapshot_query_indices=np.array(snapshot_indices),snapshot_current_rgb=np.asarray(snapshots),
                            **{'initial_'+k:v for k,v in guard.initial.items()},
                            **{'native_query_'+k:np.asarray([v[k] for v in natives]) for k in natives[0]})
                        if not np.array_equal(arrays['raw_chunks6'].reshape(-1,2)[:n],arrays['action_xy']):raise ValueError('AppliedH6lanesdiffer')
                        row.update(model=model_id,source=source,arm=arm,initial_state_sha256=guard.fingerprint,checkpoint_sha256=read(RUN/f'{model_id}_RESULT.json')['checkpoint_sha256'])
                        common.episode_unit(RUN,'data_development',unit,row=row,arrays=arrays)
                        budget.state.setdefault('completed_episodes',[]).append(unit);counter.commit(unit);rows.append(row)
                        print(json.dumps(dict(done=len(rows),model=model_id,success=row['success'])),flush=True)
            finally:backend.close()
            comparisons={}
            for source,old in ((6101,11),(6102,5)):
                vectors={arm:{r['reset_seed']:int(r['success']) for r in rows if r['model']==name(source,arm)} for arm in ('control','candidate')}
                contrast=g.paired_reading(vectors['control'],vectors['candidate'])
                comparisons[str(source)]=dict(contrast=contrast,historical_spatial_successes=old,
                    promotion=contrast['difference_pp']>0 and 2*contrast['losses']<=contrast['rescues'] and contrast['candidate_successes']>=old)
            for server in servers.values():server.close()
            servers={}
            budget.tick(force=True);budget.close('COMPLETE');budget.check_caps()
            atomic(RUN/'RESULT.json',dict(status='COMPLETE',contract_digest=c['contract_sha256'],comparisons=comparisons,rows=rows,
                reading='development_data_package_signal_with_retention' if all(x['promotion'] for x in comparisons.values()) else 'no_qualified_same_source_data_package_gain',
                independent_confirmation=False,novelty_established=False))
            atomic(RUN/'PIPELINE_STATE.json',dict(status='COMPLETE',contract_digest=c['contract_sha256']))
        except runtime.common_pause as error:
            if budget:budget.close('PAUSED')
            atomic(RUN/'PAUSE_RESULT.json',dict(reason=str(error),requires_explicit_clean_resume=True))
        except BaseException as error:
            if budget:
                try:budget.close('INCOMPLETE')
                except BaseException as secondary:atomic(RUN/'CLOSE_SECONDARY_ERROR.json',dict(primary=repr(error),secondary=repr(secondary)))
            atomic(RUN/'INCOMPLETE.json',dict(type=type(error).__name__,error=str(error),no_automatic_retry=True));raise
        finally:
            cleanup=[]
            for server in servers.values():
                try:server.close()
                except BaseException as secondary:cleanup.append(repr(secondary))
            if cleanup:atomic(RUN/'RESOURCE_CLEANUP_ERRORS.json',dict(errors=cleanup,original_exception_preserved=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','resume','pause','status','monitor']);args=p.parse_args()
    if args.command=='prepare':prepare()
    elif args.command in ('run','resume'):run(resume=args.command=='resume')
    elif args.command=='pause':atomic(RUN/'STOP',dict(source='explicit data-learning operator',utc=common.now_utc()))
    else:runtime.RUN=RUN;runtime.status(watch=args.command=='monitor')
