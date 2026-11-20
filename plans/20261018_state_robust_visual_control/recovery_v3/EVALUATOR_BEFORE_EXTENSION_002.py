"""P2 evaluation implementation; freeze and qualify only AFTER training closes.

No model/environment is constructed by importing, testing pure contracts, or
reading training state. This file is outside the active training source seal.
"""
from pathlib import Path
from contextlib import contextmanager
import gc
import hashlib
import json
import os
import ctypes
import random
import time
import uuid

import numpy as np
import torch

from research import short01_act_model_20261017 as act
from research.skill_recovery import rollout
from . import recovery_runtime as rt
from .analysis import evaluate as analyse_source
from .evaluation_commit import install_seal, recover_seal, commit_completion

PROTOCOL=rt.PLAN/'EVALUATION_PROTOCOL.json'


def _host_awake(enable):
    """Keep this evaluation process awake on Windows; restore on exit."""
    if os.name != 'nt':
        return
    flags = 0x80000000
    if enable:
        flags |= 0x00000001 | 0x00000002
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


class InitialSuccess(RuntimeError):
    pass


def conditions():
    return [dict(id='home',kind='home',delta=[0.,0.]),
            dict(id='target_x_m030',kind='target',delta=[-.03,0.]),
            dict(id='target_x_p030',kind='target',delta=[.03,0.]),
            dict(id='target_y_m030',kind='target',delta=[0.,-.03]),
            dict(id='target_y_p030',kind='target',delta=[0.,.03])]


def unit_key(source,arm,seed,root,cell):
    return f'{source}|{arm}|{seed}|{root}|{cell}'


def validate_action_receipts(row, arrays, chunks):
    n=row['steps'];actions=arrays['action_xy'];replans=arrays['replan_steps']
    if actions.shape!=(n,2) or not np.isfinite(actions).all():raise ValueError('Served action shape/value')
    if list(replans)!=list(range(0,n,6)) or len(chunks)!=len(replans):raise ValueError('H6 replan cadence changed')
    if n:
        expected=np.concatenate(chunks)[:n]
        if not np.array_equal(actions,expected):raise ValueError('Actual action is not own queued prediction lane')
    first=np.flatnonzero((arrays['dxy']<=.015)&(arrays['yaw_error_deg']<=5))
    if first.size and int(first[0])==0:raise ValueError('Initial success counted as a valid controlled trajectory')
    if row['success']!=bool(len(first)) or (len(first) and int(first[0])!=n):
        raise ValueError('First simultaneous success differs from saved result')


class NativeRecorder:
    """Count original calls, record native integration state, and reject bad resets before inference."""
    def __init__(self, backend, budget, paired_initials):
        self.backend=backend;self.b=budget;self.pairs=paired_initials;self.key=None
        self.unit_counts={};self.states=[];self.camera_receipts=[];self.first_obs=None;self.last_obs=None
        self.raw_step=backend.env.step;self.raw_render=backend.env.renderer.render;self.raw_mjstep=backend.mj.mj_step
        if int(.1/backend.env.model.opt.timestep)!=50:raise ValueError('Native substep count changed')
        def render(*args,**kwargs):
            self.count('renders');return self.raw_render(*args,**kwargs)
        def mjstep(model,data,*args,**kwargs):
            if model is not backend.env.model or data is not backend.env.data:raise ValueError('Unaccounted native simulator')
            self.count('physics');return self.raw_mjstep(model,data,*args,**kwargs)
        def step(action):
            self.count('controls')
            value=self.raw_step(action)
            self.last_obs=value[0]
            self.record_cameras(value[0])
            return value
        backend.env.renderer.render=render;backend.mj.mj_step=mjstep;backend.env.step=step
    def __getattr__(self,name):return getattr(self.backend,name)
    def count(self,field):
        if self.key is None:raise ValueError('Unassigned evaluation call')
        self.unit_counts[field]=self.unit_counts.get(field,0)+1
        self.b.s['actual'][field]=self.b.s['actual'].get(field,0)+1
        self.b.tick()
    def snapshot(self):
        mj=self.backend.mj;model=self.backend.env.model;data=self.backend.env.data
        spec=mj.mjtState.mjSTATE_INTEGRATION
        state=np.empty(mj.mj_stateSize(model,spec));mj.mj_getState(model,data,state,spec)
        if not np.isfinite(state).all():raise ValueError('Nonfinite native integration state')
        return state
    def record_cameras(self,obs):
        record={}
        for camera in ('cam_top','cam_side'):
            a=np.asarray(obs[camera])
            if a.shape!=(224,224,3) or a.dtype!=np.uint8 or float(a.std())<1:
                raise ValueError('Black/constant/invalid actual RGB camera')
            record[camera]=dict(sha256=rt.sha_array(a),std=float(a.std()))
        self.camera_receipts.append(record)
    def reset(self,condition,seed):
        obs=self.backend.reset(condition,seed)
        self.states=[];self.camera_receipts=[];self.first_obs=obs;self.last_obs=obs
        self.record_cameras(obs)
        initial=self.backend.truth(obs);self.initial=initial
        if not all(np.isfinite(v).all() for v in initial.values()):raise ValueError('Nonfinite initial task state')
        native=self.snapshot();self.initial_native=native
        # Task marker is a model field; it is NOT covered by mjSTATE_INTEGRATION.
        payload=np.concatenate([native,np.asarray(initial['target_xy']),
                                np.asarray([initial['target_yaw']]),np.asarray([self.backend.env.current_step])])
        fingerprint=rt.sha_array(payload);pair=f'{seed}|{condition["id"]}'
        if pair in self.pairs and self.pairs[pair]!=fingerprint:raise ValueError('Paired full initial state/goal differs')
        self.pairs[pair]=fingerprint;self.initial_fingerprint=fingerprint
        if initial['dxy']<=.015 and initial['yaw_error_deg']<=5:
            self.states=[native];raise InitialSuccess('Registered initially successful reset')
        return obs
    def truth(self,obs):
        value=self.backend.truth(obs)
        if not all(np.isfinite(v).all() for v in value.values()):raise ValueError('Nonfinite actual task state')
        self.states.append(self.snapshot());return value
    def close(self):
        self.backend.env.step=self.raw_step;self.backend.env.renderer.render=self.raw_render
        self.backend.mj.mj_step=self.raw_mjstep;self.backend.close()


class CountedServer:
    def __init__(self,server,native):self.server=server;self.native=native
    def chunk(self,window):
        self.native.count('queries');return self.server.chunk(window)
    def synchronize(self):self.server.synchronize()


class PredictionReceipt(torch.nn.Module):
    """Evaluation-only tap; the frozen shared serving/preprocessing stays intact."""
    def __init__(self,policy):
        super().__init__();self.policy=policy;self.predictions=[]
    def predict_action_chunk(self,batch):
        pred=self.policy.predict_action_chunk(batch)
        if tuple(pred.shape)!=(1,16,2) or not torch.isfinite(pred).all():
            raise ValueError('Invalid complete ACT prediction')
        self.predictions.append(pred[0].detach().cpu().numpy().copy())
        return pred


def validate_predictions(predictions,chunks,stats):
    if len(predictions)!=len(chunks):raise ValueError('Prediction receipt coverage differs')
    for prediction,chunk in zip(predictions,chunks):
        expected=rt.source_adapter.unnormalize(prediction[:6],stats['action']).astype(np.float32)
        if not np.array_equal(expected,chunk):raise ValueError('ACT16 to served6 transformation differs')


def episode(b,native,policy,stats,source,arm,seed,root,condition,max_controls=1000,engineering=False):
    key=unit_key(source,arm,seed,root,condition['id'])
    if engineering:key='qualification|'+key
    native.key=key;native.unit_counts={};b.storage(2*1024**2)
    if b.stopping():raise rt.Pause('STOP at complete evaluation-unit boundary')
    b.reserve(key,dict(attempts=1))
    probe=PredictionReceipt(policy)
    server=rt.Server(probe,stats,arm,guard=b.tick)
    try:
        row,arrays=rollout.trajectory(native,CountedServer(server,native),condition=condition,
            reset_seed=root,inference_seed=root+1000000+seed,mode='h6',horizon=6,
            executed_length=6,max_steps=max_controls,record_images=False)
        validate_action_receipts(row,arrays,server.chunks)
        validate_predictions(probe.predictions,server.chunks,stats)
    except InitialSuccess:
        row=dict(steps=0,success=False,initial_success=True,valid=False,timeout=False,
                 final_dxy=float(native.initial['dxy']),final_yaw_error_deg=float(native.initial['yaw_error_deg']))
        arrays=dict(dxy=np.asarray([native.initial['dxy']]),yaw_error_deg=np.asarray([native.initial['yaw_error_deg']]),
                    action_xy=np.zeros((0,2)),replan_steps=np.zeros(0,dtype=int))
    n=row['steps']
    expected=dict(controls=n,physics=50*n,renders=4+2*n,queries=(n+5)//6)
    if any(native.unit_counts.get(k,0)!=v for k,v in expected.items()):raise ValueError('Native/serving counters differ')
    if len(native.states)!=n+1:raise ValueError('Native state rows differ from controls')
    row.update(key=key,source_id=source,arm=arm,seed=seed,root=root,condition=condition['id'],
               initial_fingerprint=native.initial_fingerprint,contract_digest=b.c['digest'],
               actual_native_counts=native.unit_counts,engineering_only=engineering,
               served_predictions=6,native_ACT_predictions=16)
    arrays['native_state']=np.asarray(native.states)
    arrays['physical_chunks']=np.asarray(server.chunks,dtype=np.float32).reshape(-1,6,2)
    arrays['normalized_ACT16']=np.asarray(probe.predictions,dtype=np.float32).reshape(-1,16,2)
    arrays['cam_top_initial']=np.asarray(native.first_obs['cam_top'])
    arrays['cam_side_initial']=np.asarray(native.first_obs['cam_side'])
    arrays['cam_top_final']=np.asarray(native.last_obs['cam_top'])
    arrays['cam_side_final']=np.asarray(native.last_obs['cam_side'])
    folder=b.run/('evaluation_qualification' if engineering else 'evaluation_units')
    folder.mkdir(exist_ok=True,parents=True);name=hashlib.sha256(key.encode()).hexdigest();path=folder/(name+'.npz')
    if path.exists() or path.with_suffix('.json').exists():raise FileExistsError('Unresolved or already-committed unit; no replay')
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('xb') as f:np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
    rt.atomic(path.with_suffix('.json'),dict(row=row,arrays_sha256=rt.sha(path),input_hashes=server.inputs,
                camera_hashes=native.camera_receipts,sparse_pixels_only=True,
                prediction_provenance=dict(normalized_ACT16_sha256=rt.sha_array(arrays['normalized_ACT16']),
                    physical_chunks_sha256=rt.sha_array(arrays['physical_chunks']),
                    lanes=list(range(6)),replan_steps=arrays['replan_steps'].tolist())))
    b.s['evaluation_completed'][key]=dict(receipt=str(path.with_suffix('.json')),sha256=rt.sha(path.with_suffix('.json')))
    b.commit();return row


def training_seal():
    if not (rt.RUN/'TRAINING_RESULT.json').exists():raise RuntimeError('All8finaltrainingendpointsrequired')
    result=rt.read(rt.RUN/'TRAINING_RESULT.json');budget=rt.read(rt.RUN/'BUDGET.json')
    c=rt.load_contract(verify=False)
    expected=set(c['model_order'])
    if set(result['endpoints'])!=expected or set(budget['completed'])!=expected:raise ValueError('Fixed8-model training coverage incomplete')
    if budget['pending'] or budget['session_open'] or budget['status']!='TRAINING_COMPLETE':raise RuntimeError('Training owner not cleanly complete')
    assets={}
    for key,record in result['endpoints'].items():
        p=Path(record['path']);p.resolve().relative_to(rt.RUN)
        if record['step']!=5000 or rt.sha(p)!=record['sha256']:raise ValueError('Final endpoint hash/step drift')
        assets[key]=dict(path=str(p),sha256=record['sha256'],step=5000)
    return assets


def freeze():
    """After completed training: one independent evaluation source seal, no rollout."""
    if PROTOCOL.exists():raise FileExistsError('Evaluation protocol already frozen')
    assets=training_seal();c=rt.load_contract(verify=True)
    # The shared dispatcher is edited only after the training owner has closed.
    # Retain exact before/after identity; all existing routes stay untouched.
    dispatcher=rt.ROOT/'scripts/run.ps1';before=dispatcher.read_bytes()
    route='research.state_robust_visual_control_20261018.recovery_evaluation'
    addition=("  $Allowed += '"+route+"'\r\n").encode();anchor=b'  if ($Module -notin $Allowed)'
    if before.count(anchor)!=1 or route.encode() in before:raise ValueError('Dispatcher route ambiguous/already changed')
    after=before.replace(anchor,addition+anchor,1)
    inputs=[Path(__file__),rt.ROOT/'research/skill_recovery/rollout.py',
            rt.ROOT/'src/spatial/backend.py',rt.ROOT/'src/spatial/core.py',
            rt.ROOT/'research/state_robust_visual_control_20261018/recovery_runtime.py',
            rt.ROOT/'research/state_robust_visual_control_20261018/analysis.py',
            rt.ROOT/'operations/state_robust_visual_control/evaluation_control.py',
            rt.ROOT/'research/state_robust_visual_control_20261018/evaluation_commit.py',
            rt.ROOT/'operations/artifact_lifecycle/control.py',
            rt.ROOT/'operations/artifact_lifecycle/closure_hook.py',
            rt.ROOT/'.agents/skills/evidence-research-workflow/scripts/storage.py']
    # Freeze the actual environment/assets/metadata consulted by RealBackend,
    # not a guessed path or only the XML filename.
    from spatial.core import source_files
    external=source_files()
    inputs.extend([external['env_source']/'env_gym_ee.py',external['env_source']/'helper.py'])
    inputs.extend(p for p in external['xml'].parent.rglob('*') if p.is_file() and p.suffix.lower() in {'.xml','.stl','.obj','.png'})
    inputs.extend(p for p in (external['dataset']/'meta').rglob('*') if p.is_file() and p.suffix.lower() in {'.json','.jsonl','.parquet'})
    protocol=dict(schema='P2-after-complete-training-evaluation-v1',training_digest=c['digest'],
        conditions=conditions(),roots=c['evaluation']['roots'],seeds=c['seeds'],sources=c['sources'],
        arms=['FULL','MASK'],registered_units=800,source_gates=c['gates'],statistics=c['statistics'],
        assets=assets,source_hashes={**{str(p):rt.sha(p) for p in inputs},str(dispatcher):hashlib.sha256(after).hexdigest()},
        dispatcher_revision=dict(before_sha256=hashlib.sha256(before).hexdigest(),after_sha256=hashlib.sha256(after).hexdigest(),added_only=route),
        status='FROZEN_NO_EVALUATION_EXECUTED',qualification='exactfirstregisteredroot/home6controlsperFULLandMASKusingcorrespondingfixedSourceA7101endpoints; no reward/outcome selection',
        qualification_controls_cap=12,qualification_attempts_cap=2,
        counters_and_all_costs='Same original inherited ledger; no counter/time reset or stage borrowing',
        initial_success='zero neural queries/controls; keep registeredunitinvalid; no replacement',
        paired_initials='complete native integration state+target model field+wrapperstep across8models',
        prediction='nativeACT16,served6,executed6,onecurrentframepercamera',
        scientific_inference='Per-source analysis on20openedrootclusters; all400valid/source; nosmallerdenominator or independentconfirmationclaim',
        deferred=['P3independentroots','P4prefixstudy','P5manuscript'])
    protocol['digest']=hashlib.sha256(rt.canonical(protocol).encode()).hexdigest()
    install_seal(dispatcher,PROTOCOL,before,after,protocol)
    return protocol


def protocol():
    transaction=rt.PLAN/'EVALUATION_SEAL_TRANSACTION.json'
    committed=rt.read(rt.PLAN/'EVALUATION_SEAL_COMMITTED.json')
    if committed['status']!='COMMITTED' or committed['transaction_sha256']!=rt.sha(transaction):
        raise ValueError('Evaluation seal transaction is not committed')
    if rt.sha(PROTOCOL)!=rt.read(transaction)['protocol_sha256']:raise ValueError('Committed protocol bytes differ')
    p=rt.read(PROTOCOL)
    if hashlib.sha256(rt.canonical({k:v for k,v in p.items() if k!='digest'}).encode()).hexdigest()!=p['digest']:
        raise ValueError('Evaluation protocol drift')
    c=rt.load_contract(verify=False)
    if c['digest']!=p['training_digest']:raise ValueError('Training/evaluation contract differs')
    # All original frozen inputs remain required. Only the explicitly bound
    # dispatcher append may differ from the training source identity.
    resolved=dict(c['source_hashes']);revision=rt.read(rt.PLAN/'RUNTIME_REVISION_001.json')
    for path,item in revision['replacements'].items():resolved[path]=item['sha256']
    resolved[str(rt.ROOT/'scripts/run.ps1')]=p['dispatcher_revision']['after_sha256']
    resolved.update(p['source_hashes'])
    from .evaluation_budget_extension import apply_extension
    c,resolved=apply_extension(c,p,resolved)
    for path,h in resolved.items():
        if rt.sha(path)!=h:raise ValueError('Evaluation source/asset identity drift: '+path)
    return p,c


def saved_row(record):
    if rt.sha(record['receipt'])!=record['sha256']:raise ValueError('Committed evaluation receipt changed')
    rec=rt.read(record['receipt']);arrays=Path(record['receipt']).with_suffix('.npz')
    if rt.sha(arrays)!=rec['arrays_sha256']:raise ValueError('Committed evaluation payload changed')
    return rec['row']


def restored_pairs(completed):
    pairs={}
    for item in completed.values():
        row=saved_row(item);key=f'{row["root"]}|{row["condition"]}'
        value=row['initial_fingerprint']
        if key in pairs and pairs[key]!=value:raise ValueError('Saved initial pairing already differs')
        pairs[key]=value
    return pairs


@contextmanager
def installed_hooks(replacements):
    installed=[]
    try:
        for target,name,value in replacements:
            original=getattr(target,name)
            setattr(target,name,value);installed.append((target,name,original))
        yield
    finally:
        failures=[]
        for target,name,original in reversed(installed):
            try:setattr(target,name,original)
            except BaseException as exc:failures.append(repr(exc))
        if failures:raise RuntimeError('Hook restoration failed: '+repr(failures))


def validate_qualification(row):
    if not row['valid']:raise RuntimeError('Fixed native qualification root invalid; no replacement')
    expected=dict(controls=6,physics=300,renders=16,queries=1)
    if row['steps']!=6 or any(row['actual_native_counts'].get(k,0)!=v for k,v in expected.items()):
        raise RuntimeError('Native qualification did not execute the fixed six-control prefix; no replacement')


def metered_constructor(name,factory,b):
    """Count calls during setup before per-episode recorder hooks exist."""
    import mujoco
    counters=dict(physics=0,renders=0,cnn_conv2d=0)
    original_step=mujoco.mj_step;original_render=mujoco.Renderer.render
    original_conv=torch.nn.Conv2d.forward;started=time.monotonic()
    def step(*args,**kw):
        counters['physics']+=1;b.s['actual']['physics']+=1;b.tick()
        return original_step(*args,**kw)
    def render(*args,**kw):
        counters['renders']+=1;b.s['actual']['renders']+=1;b.tick()
        return original_render(*args,**kw)
    def conv(*args,**kw):
        counters['cnn_conv2d']+=1;b.tick();return original_conv(*args,**kw)
    outcome='FAILED'
    try:
        with installed_hooks([(mujoco,'mj_step',step),(mujoco.Renderer,'render',render),
                              (torch.nn.Conv2d,'forward',conv)]):
            value=factory();outcome='RETURNED';return value
    finally:
        try:b.tick(True)
        finally:
            folder=b.run/'constructor_receipts';folder.mkdir(exist_ok=True)
            rt.atomic(folder/(name+'_'+uuid.uuid4().hex+'.json'),dict(name=name,outcome=outcome,
                wall_s=time.monotonic()-started,actual_calls=counters,contract_digest=b.c['digest'],
                scope='mj_step,MuJoCo Renderer.render,torch Conv2d.forward during this constructor only; not every possible operator'))


def run(resume=False):
    """Qualification and all registered units share one native/cost owner."""
    import psutil
    from spatial.backend import RealBackend
    from spatial.runtime import ProjectLock
    from research.deployment_efficiency.g05_train import admit_or_wait
    p,c=protocol();b=rt.Budget(c)
    if '_evaluation_budget_extension_sha256' in c:
        b.s['evaluation_budget_extension_sha256']=c['_evaluation_budget_extension_sha256']
    allowed=('PAUSED','INCOMPLETE') if resume else ('TRAINING_COMPLETE',)
    if b.s['status'] not in allowed or b.s['pending'] or b.s['session_open']:raise RuntimeError('Exact clean completed-training/evaluation-pause/incomplete-recovery required')
    if resume and not b.s.get('evaluation_started'):raise RuntimeError('Not an evaluation pause')
    if (rt.ROOT/'STOP').exists():raise RuntimeError('Project STOP remains active')
    if resume and (rt.RUN/'STOP').exists():(rt.RUN/'STOP').unlink()
    _host_awake(True)
    with ProjectLock(rt.RUN):
        admission=admit_or_wait(0)
        if admission.get('admission')!='capacity_available' or admission.get('telemetry',{}).get('free_memory_bytes',0)<6000*1024**2:
            raise RuntimeError('MeasuredGPUheadroomrequired')
        proc=psutil.Process();owner=dict(pid=proc.pid,created=proc.create_time(),run=str(rt.RUN),phase='evaluation')
        rt.atomic(rt.RUN/'owner.json',owner)
        b.s.update(status='RUNNING',session_open=owner,evaluation_started=True,evaluation_protocol_digest=p['digest'])
        b.s.pop('error',None)
        b.s.setdefault('evaluation_completed',{});b.persist();native=None;policy=None;final_result=None
        try:
            b.enter('evaluation');b.storage()
            b.reserve('evaluation:constructACT',dict(constructors=1))
            # All8endpoints have the exact same architecture. Reuse one object,
            # loading every tensor/buffer strictly and resetting each policy.
            policy=metered_constructor('ACT',lambda:act.make_model(7101),b);b.commit()
            b.reserve('evaluation:constructNative',dict(constructors=1))
            backend=metered_constructor('RealBackend',lambda:RealBackend('cuda'),b);b.commit()
            native=NativeRecorder(backend,b,restored_pairs(b.s['evaluation_completed']))
            def load_endpoint(source,arm,seed):
                key=f'{source}__{arm}__{seed}';asset=p['assets'][key]
                if rt.sha(asset['path'])!=asset['sha256']:raise ValueError('Endpoint drift')
                state=torch.load(asset['path'],map_location='cpu',weights_only=False)
                if state['step']!=5000 or state['key']!=key or state['contract_digest']!=c['digest']:
                    raise ValueError('Wrong fixed endpoint identity')
                policy.load_state_dict(state['model'],strict=True);policy.eval();policy.reset();del state
                b.tick()
            for source in c['sources']:
                bundle=rt.read(rt.ROOT/c['source_bundles'][source]['path'])
                for seed in c['seeds']:
                    for arm in ('FULL','MASK'):
                        if b.stopping():raise rt.Pause('Evaluation boundary STOP')
                        load_endpoint(source,arm,seed)
                        if source==c['sources'][0] and seed==c['seeds'][0] and arm=='FULL':
                            qrows=[]
                            for qa in ('FULL','MASK'):
                                load_endpoint(source,qa,seed)
                                qkey='qualification|'+unit_key(source,qa,seed,p['roots'][0],'home')
                                if qkey in b.s['evaluation_completed']:row=saved_row(b.s['evaluation_completed'][qkey])
                                else:row=episode(b,native,policy,bundle['stats'],source,qa,seed,p['roots'][0],conditions()[0],max_controls=6,engineering=True)
                                validate_qualification(row)
                                qrows.append(row)
                            load_endpoint(source,'FULL',seed)
                            rt.atomic(rt.RUN/'NATIVE_EVALUATOR_QUALIFICATION.json',dict(status='PASS_TWO_SIX_CONTROL_PREFIXES',rows=qrows,
                                endpoint_assets={qa:p['assets'][f'{source}__{qa}__{seed}'] for qa in ('FULL','MASK')},
                                scope='Actual corresponding FULL/MASK six-control prefixes and ACT16-to6 evidence only; not method efficacy'))
                        for root in p['roots']:
                            for cond in p['conditions']:
                                key=unit_key(source,arm,seed,root,cond['id'])
                                if key in b.s['evaluation_completed']:saved_row(b.s['evaluation_completed'][key]);continue
                                row=episode(b,native,policy,bundle['stats'],source,arm,seed,root,cond)
                                rt.atomic(rt.RUN/'heartbeat.json',dict(stage='evaluation',case_key=key,
                                    episodes_done=sum(not k.startswith('qualification|') for k in b.s['evaluation_completed']),
                                    episodes_planned=800,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
                                print(json.dumps(dict(unit=key,steps=row['steps'],success=row['success'])),flush=True)
            b.enter('audit')
            rows=[saved_row(v) for k,v in b.s['evaluation_completed'].items() if not k.startswith('qualification|')]
            design=dict(roots=p['roots'],seeds=p['seeds'],conditions=[v['id'] for v in p['conditions']],statistics=p['statistics'])
            results={source:analyse_source([row for row in rows if row['source_id']==source],design) for source in c['sources']}
            if len(rows)!=800:raise ValueError('Registered800unitcoverageincomplete')
            if any(v['status']=='INCOMPLETE' for v in results.values()):reading='INCOMPLETE'
            elif all(v['promotion'] for v in results.values()):reading='PASS_DEVELOPMENT_ONLY'
            else:reading='FAIL_ROUTE_CLOSED'
            rt.atomic(rt.RUN/'PAIRED_INITIAL_IDENTITIES.json',native.pairs)
            final_result=dict(status='COMPLETE',contract_digest=c['digest'],evaluation_protocol_digest=p['digest'],
                scientific_reading=reading,per_source=results,registered=800,rows=rows,
                source_averaged_point_estimates={k:float(np.mean([v[k] for v in results.values()])) for k in ('id_difference_pp','ood_difference_pp')} if reading!='INCOMPLETE' else {},
                independently_validated=False,long_term_goal_achieved=False)
        except BaseException as exc:
            b.s['status']='PAUSED' if isinstance(exc,rt.Pause) else 'INCOMPLETE'
            b.s['error']=repr(exc);b.s['session_open']=None
            now=time.monotonic();b.s['spent_s'][b.stage]+=max(0,now-b.anchor);b.anchor=now;b.persist()
            rt.atomic(rt.RUN/'EVALUATION_ERROR.json',dict(status=b.s['status'],error=repr(exc),contract_digest=c['digest']))
            if not isinstance(exc,rt.Pause):raise
        finally:
            try:
                if native is not None:native.close()
                if policy is not None:policy.cpu()
                gc.collect();torch.cuda.empty_cache()
                if (rt.RUN/'owner.json').exists() and rt.read(rt.RUN/'owner.json')==owner:(rt.RUN/'owner.json').unlink()
                if final_result is not None:
                    b.tick(True)
                    commit_completion(rt.RUN,final_result,b,dict(status='SUCCESS',contract_digest=c['digest'],
                        native_closed=True,policy_moved_to_cpu=True,cuda_cache_released=True,owner_removed=True))
                else:
                    b.tick(True)
            except BaseException as exc:
                b.s.update(status='INCOMPLETE',error='Finalization:'+repr(exc),session_open=None)
                rt.atomic(rt.RUN/'EVALUATION_FINALIZATION_ERROR.json',dict(error=repr(exc),contract_digest=c['digest']))
                now=time.monotonic();b.s['spent_s'][b.stage]+=max(0,now-b.anchor);b.anchor=now;b.persist()
            if (rt.RUN/'owner.json').exists() and rt.read(rt.RUN/'owner.json')==owner:(rt.RUN/'owner.json').unlink()
            _host_awake(False)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','run','resume']);args=parser.parse_args()
    if args.action=='freeze':print(json.dumps(freeze(),indent=2))
    else:run(args.action=='resume')
