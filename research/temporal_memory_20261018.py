"""Finite8frame history versus repeated-short information at matched capacity."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
import uuid
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research import geometry_auxiliary_20261018 as previous
from research import temporal_memory_model_20261018 as memory
from research import temporal_history_parity_20261018 as history_parity
g,robust,runtime,common=previous.g,previous.robust,previous.runtime,previous.common
PLAN=ROOT/'plans/20261018_temporal_memory_pilot'
REPORT=ROOT/'reports/temporal_memory_pilot_20261018'
RUN=ROOT/'runs/temporal_memory_pilot_20261018'
PREPARATION=ROOT/'reports/temporal_memory_preparation_20261018'
atomic=robust.atomic
MODELS=[(s,a) for s in (6101,6102) for a in ('control','history')]
COUNTS=dict(updates=12000,train_windows=768000,diagnostic_windows=4672,
    cache_frames=6868,cache_images=13736,cache_spatial_calls=13736,cache_spatial_images=27472,
    attempts=80,actions=80000,queries=13360,physics=4000000,renders=160320,
    encoder_frames=79760,encoder_images=159520,spatial_calls=79760,spatial_images=159520)
build=memory.build


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def name(seed,arm):return f'{arm}_{seed}'
def model_input(x,arm):return memory.restrict_to_short_history(x) if arm=='control' else x


def save(path,payload):
    import torch
    runtime.require_storage([RUN],2*1024**3,1024**3,16*1024**2)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('xb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
    check=torch.load(temp,map_location='cpu',weights_only=False)
    if runtime.smoke.recursive_hash(check)!=runtime.smoke.recursive_hash(payload):raise ValueError('Full history checkpoint readback differs')
    del check;robust.replace(temp,path)
    atomic(path.with_suffix('.json'),dict(step=payload['step'],sha256=runtime.data.sha(path)))


def npz(path,**arrays):
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('xb') as f:np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    robust.replace(temp,path)


def prepare():
    start=time.monotonic()
    if (PLAN/'CONTRACT.json').exists() or (RUN/'BUDGET.json').exists():raise FileExistsError('Preserve existing history pilot')
    prep=read(PREPARATION/'PREPARATION.json');check=read(PREPARATION/'CPU_ACCEPTANCE.json')
    parity=read(PREPARATION/'HISTORY_INDEX_PARITY.json')
    if parity['status']!='PASS_HISTORY_INDEX_PARITY':raise ValueError('History index qualification absent')
    if prep['status']!='PREPARATION_COMPLETE_NO_MODEL_COMPUTATION' or check['status']!='PASS_CPU_HISTORY_INTERFACE':raise ValueError('Missing exact preparation/CPU checks')
    prior=read(previous.PLAN/'CONTRACT.json')
    files={Path(p) for p in prior['source_manifest']}
    files.update([Path(__file__),Path(memory.__file__),Path(history_parity.__file__),PREPARATION/'PREPARATION.json',PREPARATION/'CPU_ACCEPTANCE.json',PREPARATION/'HISTORY_INDEX_PARITY.json',
        ROOT/'plans/20261018_temporal_memory_preparation/DESIGN.md',
        ROOT/'webhelp/chatgpt_review/c037_finite_history_direction_20261018_v1/LOCAL_REVIEW.md',
        ROOT/'operations/temporal_memory/control.py'])
    # Dense image identity was already recorded by the original cache contract.
    original=read(ROOT/'plans/20261017_readout_pilot_preparation/FULL_CACHE_CONTRACT.json')
    g.verify_sources(original['input_hashes_before'])
    files.update(Path(p) for p in original['input_hashes_before'])
    frames,windows=memory.index_windows(prep)
    for split in ('train','validation'):
        if [(w['episode_id'],w['anchor']) for w in windows[split]]!=[(w['episode_id'],w['anchor']) for w in original[f'{split}_windows']]:raise ValueError('Original anchor order differs')
    c=dict(schema='finite-history8-information-pilot-v1',authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; Astra fixed history package; c037 local disposition',
        scope='Finite8realcontrolhistory vs same8GRUsteps with repeated2frameinformation; opened development study, no novelty or confirmation claim',
        models=[dict(seed=s,arm=a,id=name(s,a)) for s,a in MODELS],resets=prior['resets'],
        source_manifest={str(p):runtime.data.sha(p) for p in sorted(files)},
        frame_mapping=frames,window_mapping=windows,history_frames=8,input_dim=133,gru_hidden=64,
        parameters=158796,control_tokens='[t-1]*7+[t]',candidate_tokens='t-7..t; causal earliestframe padding',
        batchplan=str(g.OLD/'BATCH_PLAN.npy'),stage_caps_s=dict(preparation=1200,training=2400,evaluation=2400),
        total_activity_cap_s=6000,counter_caps=COUNTS,persistent_bytes=2*1024**3,free_floor_bytes=1024**3,
        training_frame_token_exposures=6144000,head_updates_each=3000,diagnostic_windows=4672,
        loss='Original actionstats normalized absoluteXY SmoothL1beta.02mean; AdamW3e-4wd0clip10FP32',
        primary='Eachsource netgain>0 AND2*losses<=rescues ANDcandidate>=historicalspatial11or5; otherwiseclosefixed8historyversion',
        physics_smoke_episodes=0,teacher_calls=0,new_roots=0,query_cadence='0,6,..996; onlineuniqueencoderframes<=997perepisode',
        cache_resume='Frame-level cleanSTOP saves complete committed feature prefix; no UNKNOWN replay. Training completeupdate and evaluation completeepisode boundaries only.')
    c['contract_sha256']=runtime.digest(c)
    PLAN.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    atomic(PLAN/'CONTRACT.json',c)
    atomic(PLAN/'LOCAL_ACCEPTANCE.json',dict(accepted=True,contract_digest=c['contract_sha256'],basis='CPU causalhistory/model/cadence checks and bounded scientific review; realCUDA extraction/training not yet measured'))
    atomic(RUN/'BUDGET.json',dict(contract_digest=c['contract_sha256'],spent_s=dict(preparation=check['measured_wall_s']+prep['activity_s']+parity['activity_s']+time.monotonic()-start,training=0.,evaluation=0.),
        actual={k:0 for k in COUNTS},pending=None,session_open=None,completed_steps={name(s,a):0 for s,a in MODELS},cache_cursor=0,status='PREPARED'))
    print(json.dumps(dict(prepared=True,contract_digest=c['contract_sha256'],unique_frames=len(frames),parameters=158796)))


def make_servers(c):
    from research.readout_recovery_20261017 import tensor_hash
    servers={s:robust.aligned.AlignedServer('task','spatial',s,read(g.assets.OUT/'BACKBONE_ASSET_MANIFEST.json')) for s in (6101,6102)}
    for server in servers.values():server.readout.eval();server.readout.requires_grad_(False)
    if any(v.camera_order!=['observation.images.cam_top','observation.images.cam_side'] for v in servers.values()):raise ValueError('Pinned camera order differs')
    identities={str(s):dict(backbone=tensor_hash(v.backbone.state_dict()),camera_order=v.camera_order,
        configuration=runtime.data.sha(ROOT/'data/standalone_fte_20261017/config.json'),
        input_features=runtime.data.sha(ROOT/'data/standalone_fte_20261017/features.json'),
        preprocessor=runtime.data.sha(ROOT/'data/standalone_fte_20261017/policy_preprocessor.json'),
        normalization=runtime.data.sha(ROOT/'data/standalone_fte_20261017/policy_preprocessor_step_3_normalizer_processor.safetensors')) for s,v in servers.items()}
    if identities['6101']!=identities['6102']:raise ValueError('Shared backbone/preprocessor identity differs; cannot borrow extraction budget')
    atomic(RUN/'SHARED_ENCODER_IDENTITY.json',dict(verified_same=True,sources=identities,shape='2cameraimages per controlframe'))
    return servers


def extract_and_datasets(c,budget,servers):
    import torch
    from research.readout_full_cost_20261017 import load_arrays
    complete=RUN/'FRAME_FEATURES.json';arrays_path=RUN/'FRAME_FEATURES.npz'
    cursor=budget.state.get('cache_cursor',0);features=np.zeros((2,6868,133),dtype=np.float32)
    if complete.exists():
        rec=read(complete)
        if rec['contract_digest']!=c['contract_sha256'] or runtime.data.sha(arrays_path)!=rec['sha256']:raise ValueError('Completed framecache drift')
        with np.load(arrays_path,allow_pickle=False) as z:features=z['features']
        if cursor!=6868:raise ValueError('Cache cursor differs from completecache')
    else:
        partial=RUN/'FRAME_FEATURES_PAUSED.npz'
        if cursor:
            rec=read(partial.with_suffix('.json'))
            if rec['cursor']!=cursor or runtime.data.sha(partial)!=rec['sha256']:raise ValueError('Paused feature prefix differs')
            with np.load(partial,allow_pickle=False) as z:features=z['features']
        folder=None;raw=None
        for i in range(cursor,6868):
            if runtime.stop_requested():
                npz(partial,features=features);atomic(partial.with_suffix('.json'),dict(cursor=i,sha256=runtime.data.sha(partial),contract_digest=c['contract_sha256']))
                raise runtime.common_pause('STOP at committed frame; saved full featureprefix without replay')
            item=c['frame_mapping'][i]
            path=ROOT/item['folder']
            if folder!=path:raw=load_arrays(path);folder=path
            t=item['frame'];frame={camera:raw[camera][t] for camera in ('cam_top','cam_side')}
            frame.update({k:float(raw['joint_state'][t,j]) for j,k in enumerate(common.STATE_NAMES)})
            budget.reserve(f'cacheframe|{i}',dict(cache_frames=1,cache_images=2,cache_spatial_calls=2,cache_spatial_images=4))
            with torch.inference_mode():
                image,state=servers[6101].prepare_window([frame]);maps=servers[6101].backbone(image)
                if tuple(maps.shape)!=(2,512,7,7):raise ValueError('Denseframe batch shape differs')
                for si,source in enumerate((6101,6102)):
                    coords=servers[source].readout[0](maps).reshape(128)
                    features[si,i]=torch.cat([coords,state.reshape(5)]).cpu().numpy()
            if not np.isfinite(features[:,i]).all():raise FloatingPointError('Nonfinite framefeatures')
            budget.state['cache_cursor']=i+1;budget.commit()
        npz(arrays_path,features=features)
        atomic(complete,dict(contract_digest=c['contract_sha256'],sha256=runtime.data.sha(arrays_path),frames=6868,sources=[6101,6102],shape=list(features.shape)))
    data={};metadata={};original=read(ROOT/'plans/20261017_readout_pilot_preparation/FULL_CACHE_CONTRACT.json')
    stats=g.bridge.ActionStats(read(g.assets.ART/'action_stats_6101.json'))
    if not (RUN/'FRAME_CACHE_PARITY.json').exists():
        parity=history_parity.verify(c['frame_mapping'],c['window_mapping'],features)
        atomic(RUN/'FRAME_CACHE_PARITY.json',parity)
    elif read(RUN/'FRAME_CACHE_PARITY.json')['status']!='PASS_ACTUAL_FRAME_CACHE_ASSEMBLY_PARITY':raise ValueError('Cached numeric history qualification failed')
    for split in ('train','validation'):
        items=c['window_mapping'][split];labels=[];folder=None
        for w in original[f'{split}_windows']:
            if folder!=w['folder']:raw=load_arrays(w['folder']);folder=w['folder']
            labels.append(raw['action_xy'][w['anchor']:w['anchor']+6].copy())
        labels=stats.normalize(np.asarray(labels,dtype=np.float32)).astype(np.float32)
        indices=np.array([w['indices'] for w in items]);metadata[split]=items
        for si,source in enumerate((6101,6102)):
            x=features[si,indices]
            if x.shape!=(len(items),8,133):raise ValueError('Dense historywindow shape differs')
            data[source,split]=dict(x=torch.from_numpy(x.copy()).cuda(),labels=torch.from_numpy(labels.copy()).cuda())
    return data,metadata


def diagnostics(head,batch,windows,arm,model_id,split,budget):
    import torch
    budget.reserve(f'{model_id}|final_{split}',dict(diagnostic_windows=len(windows)))
    with torch.inference_mode():
        action=head(model_input(batch['x'],arm))
        loss=torch.nn.functional.smooth_l1_loss(action,batch['labels'],beta=.02)
        raw=dict(action_normalized=action.cpu().numpy(),action_target_normalized=batch['labels'].cpu().numpy(),
            episode_id=np.array([w['episode_id'] for w in windows]),anchor=np.array([w['anchor'] for w in windows]))
    path=RUN/f'{model_id}_{split}_diagnostic.npz';npz(path,**raw)
    per=[]
    for eid in sorted(set(raw['episode_id'])):
        m=raw['episode_id']==eid;error=abs(raw['action_normalized'][m].astype(np.float64)-raw['action_target_normalized'][m])
        v=np.where(error<.02,.5*error**2/.02,error-.01).mean()
        per.append(dict(episode_id=eid,windows=int(m.sum()),action_loss=float(v)))
    budget.commit();return dict(action_loss=float(loss),per_trajectory=per,arrays_sha256=runtime.data.sha(path))


class HistoryServer:
    def __init__(self,source,arm,head,server,counter,unit,budget,buffer,chunks):
        self.source=source;self.arm=arm;self.head=head;self.server=server;self.counter=counter;self.unit=unit
        self.budget=budget;self.buffer=buffer;self.chunks=chunks;self.encoded=0;self.inputs=[];self.normalized=[];self.indices=[];self.receipts=[];self.images=[];self.snapshots=[];self.native=[]
    def synchronize(self):
        import torch
        torch.cuda.synchronize()
    def chunk(self,ignored_original_twoframe_window):
        import torch,hashlib
        self.counter.count(self.unit,'queries');self.budget.tick();available=self.buffer.available();indices=self.buffer.indices()
        from research.fte_followup.recovery_validation import physical_initial_state
        native_identity,native_fields=physical_initial_state(self.backend)
        self.native.append(native_fields)
        receipts=[]
        for i in sorted(set(indices)):
            if i not in self.buffer.features:
                frame=available[i]
                self.counter.count(self.unit,'encoder_frames');self.counter.count(self.unit,'encoder_images',2)
                self.counter.count(self.unit,'spatial_calls');self.counter.count(self.unit,'spatial_images',2)
                with torch.inference_mode():
                    image,state=self.server.prepare_window([frame]);maps=self.server.backbone(image)
                    coords=self.server.readout[0](maps).reshape(128)
                    token=torch.cat([coords,state.reshape(5)])
                identity={cam:hashlib.sha256(np.ascontiguousarray(frame[cam]).tobytes()).hexdigest() for cam in ('cam_top','cam_side')}
                identity['processed_images']=hashlib.sha256(image.cpu().numpy().tobytes()).hexdigest()
                self.buffer.features[i]=(token,identity);self.encoded+=1
            receipts.append(dict(frame=i,sha256=self.buffer.features[i][1]))
        with torch.inference_mode():
            x=torch.stack([self.buffer.features[i][0] for i in indices]).unsqueeze(0)
            used=model_input(x,self.arm);action=self.head(used)
            physical=self.server.stats.unnormalize(action.cpu().numpy())[0]
        self.inputs.append(used.cpu().numpy()[0]);self.normalized.append(action.cpu().numpy()[0]);self.indices.append(indices)
        self.receipts.append(dict(query=len(self.chunks),control_frame=self.buffer.current,frames=receipts,native_fingerprint=native_identity))
        if len(self.chunks) in (0,1,20):
            current=available[self.buffer.current];self.images.append(np.stack([current['cam_top'],current['cam_side']]))
            self.snapshots.append(len(self.chunks))
        self.chunks.append(physical.copy());return physical
    def archive(self):
        # JSON in a Unicode ndarray, not pickle; includes actual raw/preprocessed identities.
        native={f'native_query_{k}':np.asarray([row[k] for row in self.native]) for k in self.native[0]}
        return dict(history_head_inputs=np.asarray(self.inputs),normalized_chunks6=np.asarray(self.normalized),
            history_frame_indices=np.asarray(self.indices),query_observation_receipts=np.array(json.dumps(self.receipts)),
            snapshot_query_indices=np.asarray(self.snapshots),snapshot_current_rgb=np.asarray(self.images),**native)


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
    with common.worker_session(RUN,stage='finite-history8-controlled-pilot',device='cuda'):
        try:
            budget=runtime.Budget(c,'preparation');g.verify_sources(c['source_manifest'])
            atomic(RUN/'MANIFEST.json',dict(contract_digest=c['contract_sha256'],scope=c['scope']))
            servers=make_servers(c)
            data,metadata=extract_and_datasets(c,budget,servers);plan=np.load(c['batchplan'],allow_pickle=False)
            assert plan.shape==(3000,64) and plan.min()>=0 and plan.max()<945
            models={};budget.tick(force=True);budget.stage='training'
            for source in (6101,6102):
                pair={arm:build(source) for arm in ('control','history')}
                hashes={arm:runtime.smoke.recursive_hash(head.state_dict()) for arm,head in pair.items()}
                assert hashes['control']==hashes['history']
                atomic(RUN/f'INITIALIZATION_{source}.json',dict(paired_sha256=hashes,source=source,
                    action_seed=source,deployed_parameters=158796,train_parameters=158796))
                for arm,head in pair.items():
                    model_id=name(source,arm)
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
                        action=head(model_input(batch['x'][idx],arm))
                        total=torch.nn.functional.smooth_l1_loss(action,batch['labels'][idx],beta=.02)
                        if not torch.isfinite(total):raise FloatingPointError('Nonfinite history pilot loss')
                        optimizer.zero_grad(set_to_none=True);total.backward()
                        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True);optimizer.step()
                        budget.state['completed_steps'][model_id]=step
                        runtime.append(RUN/f'{model_id}_TRAINING.jsonl',dict(step=step,loss=float(total.detach()),action_loss=float(total.detach()),gradient_norm=float(norm)))
                        budget.commit()
                        if step%500==0:save(RUN/f'{model_id}_step{step}.pt',dict(step=step,head=head.state_dict(),optimizer=optimizer.state_dict(),rng=runtime.model.rng_state(),contract_digest=c['contract_sha256']))
                    head.eval();metric={split:diagnostics(head,data[source,split],metadata[split],arm,model_id,split,budget) for split in ('train','validation')}
                    # Export the exact finite-history action model; no simulator targets are inputs.
                    export=RUN/f'{model_id}_deployment.pt'
                    save(export,dict(step=3000,head=head.state_dict(),source=source,contract_digest=c['contract_sha256'],parameters=158796))
                    atomic(RUN/f'{model_id}_RESULT.json',dict(status='COMPLETE_FIXED3000',source=source,arm=arm,information_history_frames=2 if arm=='control' else 8,metrics=metric,
                        checkpoint_sha256=runtime.data.sha(RUN/f'{model_id}_step3000.pt'),deployment_sha256=runtime.data.sha(export)))
                    models[model_id]=head
            atomic(RUN/'ENDPOINTS_SEALED.json',dict(contract_digest=c['contract_sha256'],models={m:read(RUN/f'{m}_RESULT.json') for m in models}))
            budget.tick(force=True);budget.stage='preparation'
            # Existing frozen servers used during extraction remain unchanged for serving.
            for server in servers.values():server.readout.eval();server.readout.requires_grad_(False)
            atomic(RUN/'ACTUAL_RUNTIME_FLAGS.json',dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                conv_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,benchmark=torch.backends.cudnn.benchmark,
                deterministic=torch.backends.cudnn.deterministic,deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                qualification='6868denseframe extraction at batch2cameraimages/frame; same per-frame serving shape'))
            if not torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32:raise ValueError('Numerical path drift')
            budget.tick(force=True);budget.stage='evaluation';counter=CountedUnits(budget);backend=CountedBackend(counter);rows=[]
            observer=None
            original_reset=backend.backend.reset
            original_step=backend.env.step
            def observe_reset(condition,seed):
                observation=original_reset(condition,seed)
                observer.reset();observer.observe(observation)
                return observation
            def observe_step(action):
                outcome=original_step(action);observer.observe(outcome[0]);return outcome
            backend.backend.reset=observe_reset;backend.env.step=observe_step
            try:
                for reference in c['resets']:
                    for source,arm in MODELS:
                        if runtime.stop_requested():raise runtime.common_pause('STOP at complete episode boundary')
                        model_id=name(source,arm);unit=f'{model_id}|{reference["seed"]}'
                        if unit in budget.state.setdefault('completed_episodes',[]):
                            rows.append(common.episode_unit(RUN,'history_development',unit)[0]);continue
                        counter.reserve(unit,dict(attempts=1,actions=1000,queries=167,physics=50000,renders=2004,
                            encoder_frames=997,encoder_images=1994,spatial_calls=997,spatial_images=1994))
                        backend.key=unit;observer=memory.ObservationBuffer();chunks=[]
                        online=HistoryServer(source,arm,models[model_id],servers[source],counter,unit,budget,observer,chunks)
                        online.backend=backend
                        guard=ResetGuard(backend,reference['initial_state_sha256'])
                        row,arrays=rollout.trajectory(guard,online,condition=common.condition_for_cell('home'),reset_seed=reference['seed'],
                            inference_seed=reference['seed']+1000000,mode='h6',horizon=6,executed_length=6,max_steps=1000,record_images=False)
                        if not row['valid']:raise g.Incomplete('Invalid registered development unit, no replacement')
                        expected=dict(attempts=1,actions=row['steps'],queries=row['generations'],physics=row['steps']*50,renders=row['steps']*2+4,
                            encoder_frames=online.encoded,encoder_images=online.encoded*2,spatial_calls=online.encoded,spatial_images=online.encoded*2)
                        if counter.actual[unit]!=expected:raise ValueError('Raw control/native counters differ')
                        arrays['raw_chunks6']=np.asarray(chunks);arrays.update(online.archive())
                        for k,value in guard.initial.items():arrays['initial_'+k]=value
                        if not np.array_equal(arrays['raw_chunks6'].reshape(-1,2)[:row['steps']],arrays['action_xy']):raise ValueError('Action lanes differ')
                        row.update(model=model_id,source=source,arm=arm,initial_state_sha256=guard.fingerprint,
                            checkpoint_sha256=read(RUN/f'{model_id}_RESULT.json')['checkpoint_sha256'])
                        common.episode_unit(RUN,'history_development',unit,row=row,arrays=arrays)
                        budget.state['completed_episodes'].append(unit);counter.commit(unit);rows.append(row)
                        print(json.dumps(dict(done=len(rows),model=model_id,success=row['success'])),flush=True)
            finally:backend.close()
            for row in rows:
                saved,z=common.episode_unit(RUN,'history_development',f'{row["model"]}|{row["reset_seed"]}')
                if saved!=row:raise ValueError('Saved row differs')
                d=np.linalg.norm(z['block_xy']-z['target_xy'],axis=1)
                hits=np.flatnonzero((d<=.015)&(z['yaw_error_deg']<=5))
                if bool(len(hits))!=row['success'] or (len(hits) and hits[0]!=row['steps']) or (not len(hits) and row['steps']!=1000):raise ValueError('First-hit mismatch')
                if not np.allclose(d,z['dxy'],atol=1e-12,rtol=0) or not np.array_equal(z['raw_chunks6'].reshape(-1,2)[:row['steps']],z['action_xy']):raise ValueError('Saved geometry/action mismatch')
            comparisons={}
            for source,old in ((6101,11),(6102,5)):
                vectors={arm:{r['reset_seed']:int(r['success']) for r in rows if r['model']==name(source,arm)} for arm in ('control','history')}
                contrast=g.paired_reading(vectors['control'],vectors['history'])
                comparisons[str(source)]=dict(contrast=contrast,historical_spatial_successes=old,
                    promotion=contrast['difference_pp']>0 and 2*contrast['losses']<=contrast['rescues'] and contrast['candidate_successes']>=old)
            reading='development_history_information_signal_with_retention' if all(v['promotion'] for v in comparisons.values()) else 'no_qualified_finite_history_gain'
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
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','resume','pause','status','monitor']);args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command in ('run','resume'):run(resume=args.command=='resume')
    elif args.command=='pause':atomic(RUN/'STOP',dict(source='explicit finitehistory operator pause',utc=common.now_utc()))
    else:runtime.RUN=RUN;runtime.status(watch=args.command=='monitor')
