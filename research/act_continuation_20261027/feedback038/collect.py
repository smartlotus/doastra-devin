"""Finite H6 collection with non-applied fresh-action probes on real observations.

Root restores original assets and invokes the owned Linux CLI with its original
notebook start clock. No provider operation, optimizer, teacher or old-run resume.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
from .prepare import ROOT,OUT,read,sha,save,CASES

JOINTS=('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll')


def verify_plan(path,expected_sha):
    path=Path(path)
    if sha(path)!=expected_sha:raise ValueError('Frozen038 plan SHA differs')
    p=read(path)
    if p['schema']!='ACT_FEEDBACK038_V1' or tuple(c['historical_unit'] for c in p['cases'])!=CASES:
        raise ValueError('Fixed six-case scope required')
    for name,digest in p['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Frozen source changed: '+name)
    if p['budget']['controls']!=1080 or p['budget']['model_forwards']!=1080 or any(c['max_controls']!=180 for c in p['cases']):
        raise ValueError('Original finite diagnostic caps required')
    return p


class Writer:
    def __init__(self,root,cap):self.root=Path(root);self.cap=cap;self.bytes=0
    def account(self,n):
        if self.bytes+n>self.cap:raise RuntimeError('OUTPUT_CAP')
        self.bytes+=n
    def json(self,path,value):
        raw=(json.dumps(value,allow_nan=False)+'\n').encode();self.account(len(raw))
        with Path(path).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    def append(self,path,value):
        raw=(json.dumps(value,allow_nan=False)+'\n').encode();self.account(len(raw))
        with Path(path).open('ab') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    def sample(self,path,obs):
        arrays={k:np.asarray(obs[k]).copy() for k in ('cam_top','cam_side')}
        if any(v.shape!=(224,224,3) or v.dtype!=np.uint8 for v in arrays.values()):raise ValueError('Real RGB224 uint8 required')
        arrays['joint_state']=np.asarray([obs[k] for k in JOINTS],np.float32)
        if arrays['joint_state'].shape!=(5,) or not np.isfinite(arrays['joint_state']).all():raise ValueError('Actual five joints required')
        # Reserve the uncompressed ceiling before writing; compression may save
        # space but never permits additional observations or work.
        ceiling=sum(a.nbytes for a in arrays.values())+2048;self.account(ceiling)
        with Path(path).open('xb') as f:np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
        if Path(path).stat().st_size>ceiling:raise ValueError('Unexpected NPZ expansion')
        return dict(path=Path(path).relative_to(self.root).as_posix(),bytes=Path(path).stat().st_size,sha256=sha(path),
            pixels_sha256=hashlib.sha256(arrays['cam_top'].tobytes()+arrays['cam_side'].tobytes()).hexdigest())


def application(executed,state):
    actual=np.asarray(state['mocap_xy'],dtype=float);sent=np.asarray(executed,np.float32)
    if not np.array_equal(actual,sent.astype(float)):
        raise ValueError('Actual post-step mocap differs from sent float32 command')
    return float(np.linalg.norm(actual-sent.astype(float)))


def decoded(normalized,stats):
    return np.asarray([float(normalized[d])*stats['std'][d]+stats['mean'][d] for d in range(2)],np.float32)


def shadow(serving,batch,guard,event):
    """Do not call select_action: its queue must remain untouched."""
    import torch
    from research.pusht_act_pool_20261021.portable_unit.state import fingerprint,rng,restore_rng
    before=fingerprint(serving.state());random_state=rng()
    guard();event('shadow_query_entered',dict(t=serving.t-1))
    try:
        with torch.inference_mode():value=serving.original_predict(batch)
        guard()
        if tuple(value.shape)!=(1,16,2) or not torch.isfinite(value).all():raise ValueError('Finite shadow H16 required')
        result=value.detach().cpu().tolist()[0]
    finally:restore_rng(random_state)
    if fingerprint(serving.state())!=before:raise ValueError('Shadow changed native serving queue/state')
    event('shadow_query_returned',dict(t=serving.t-1));return result


def case_run(case,model_tuple,native_factory,output,writer,global_guard,per_case_seconds):
    import torch
    from research.act_time_20261021.serving import Serving,observation_hash
    from research.pusht_act_pool_20261021.portable_unit.vendor_data import observation_numpy
    from research.pusht_act_pool_20261021.portable_unit.vendor_act import seed_all
    from research.pusht_act_pool_20261021.portable_unit.state import fingerprint
    from research.pusht_formal_eval_20261024.ledger import digest
    directory=Path(output)/f"case{case['index']:02d}";directory.mkdir();(directory/'observations').mkdir()
    counts={};native=serving=None;started=time.monotonic()
    def guard():
        global_guard()
        if time.monotonic()-started>=per_case_seconds:raise TimeoutError('PER_CASE_WALL_CAP')
    caps=dict(environment_construct_entered=1,reset_entered=1,control_entered=180,physics_reserved=9000,
              query_entered=30,shadow_query_entered=150)
    def event(kind,value):
        guard()
        if kind in caps and counts.get(kind,0)>=caps[kind]:raise RuntimeError('PRECALL_CAP_'+kind)
        if kind=='native_reservation' and value['charged']['renders']>362:raise RuntimeError('RENDER_CAP')
        counts[kind]=counts.get(kind,0)+1
        if kind not in ('physics_reserved','physics_returned'):
            writer.append(directory/'EVENTS.jsonl',dict(kind=kind,value=value,counts=dict(counts)))
    writer.json(directory/'OPEN.json',dict(case=case,no_resume=True))
    model,stats,identity=model_tuple;before_weights=fingerprint(model.state_dict())
    try:
        guard();native=native_factory(event);seed_all(case['seed'])
        obs=native.reset(case['root'],case['condition']);initial=native.snapshot()
        sample=writer.sample(directory/'observations/000000.npz',obs)
        writer.json(directory/'INITIAL.json',initial)
        if digest(initial)!=case['initial_sha256'] or sample['pixels_sha256']!=case['initial_pixels_sha256']:
            raise ValueError('Actual historical initial state or pixels differ; preserve mismatch, no replacement')
        serving=Serving(model,'ACT_H6',identity,stats['action'],event_sink=event)
        # Keep the original1000-step native serving horizon;180 is only this
        # diagnostic's collection cap, not a changed H16 validity convention.
        serving.reset('feedback038:'+case['historical_unit'],1000)
        state=initial;n=0;done=False
        if state['dxy']<=.015 and state['yaw_error_deg']<=5:raise ValueError('Unexpected successful initial')
        for t in range(180):
            guard()
            arrays=observation_numpy({k:obs[k] for k in ('cam_top','cam_side')},np.asarray([obs[k] for k in JOINTS],np.float32),stats)
            device=next(model.parameters()).device
            batch={k:torch.from_numpy(v[None]).to(device) for k,v in arrays.items()}
            before_observation_hash=observation_hash(batch)
            served=serving.step(batch);guard()
            if served['observation_sha256']!=before_observation_hash:raise ValueError('Observation changed in serving')
            if t%6==0:
                fresh=serving.predictions[-1]['chunk'];fresh_kind='REUSED_ACTUAL_H6_QUERY'
            else:
                fresh=shadow(serving,batch,guard,event);fresh_kind='NON_APPLIED_SHADOW'
            executed=np.asarray(served['action_xy_m'],np.float32)
            fresh_action=decoded(fresh[0],stats['action'])
            guard();obs,_,terminated,truncated,_=native.step(executed);after=native.snapshot();guard()
            residual=application(executed,after)
            if bool(terminated)!=(after['dxy']<=.015 and after['yaw_error_deg']<=5) or truncated:
                raise ValueError('Original native termination semantics differ')
            next_sample=writer.sample(directory/f'observations/{t+1:06d}.npz',obs)
            writer.append(directory/'STEPS.jsonl',dict(t=t,observation=sample,next_observation=next_sample,
                state_before=state,state_after=after,served=served,applied_float32_xy_m=executed.tolist(),
                fresh_kind=fresh_kind,fresh_chunk_normalized=fresh,fresh_offset0_float32_xy_m=fresh_action.tolist(),
                fresh_minus_queued_l2_mm=float(np.linalg.norm(fresh_action.astype(float)-executed.astype(float))*1000),
                application_residual_m=residual,shadow_applied=False,expert_label=None))
            state=after;sample=next_sample;n=t+1;done=bool(terminated)
            if done:break
        if fingerprint(model.state_dict())!=before_weights:raise ValueError('Measurement changed model tensors')
        expected=dict(control_entered=n,control_returned=n,physics_reserved=50*n,physics_returned=50*n,
            query_entered=(n+5)//6,query_returned=(n+5)//6,shadow_query_entered=n-(n+5)//6,shadow_query_returned=n-(n+5)//6)
        if any(counts.get(k,0)!=v for k,v in expected.items()):raise ValueError('Charged/returned counts differ')
        serving.close();serving=None;native.close();native=None
        result=dict(status='CASE_COMPLETE',index=case['index'],historical_unit=case['historical_unit'],
            controls=n,observed_success=done,stop_reason='FIRST_SUCCESS' if done else 'DIAGNOSTIC_180_CAP_NOT_FAILURE',counts=counts,
            actual_initial_matches=True,historical_full_outcome_not_reused=True)
        writer.json(directory/'RESULT.json',result);return result
    except BaseException as error:
        writer.json(directory/'ERROR.json',dict(error_type=type(error).__name__,counts=counts,automatic_replay=False));raise
    finally:
        if serving is not None:serving.close()
        if native is not None:native.close()


def worker(args):
    import torch
    from research.pusht_formal_eval_20261024.models import load
    from research.act_time_20261021.formal_native import Native
    from research.pusht_act_pool_20261021.portable_unit.state import fingerprint
    plan=verify_plan(args.plan,args.plan_sha256);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    writer=Writer(out,plan['budget']['output_bytes']);models={};completed=[];phase='SETUP'
    if not math.isfinite(args.started) or args.started>time.monotonic():raise ValueError('Original same-VM start clock required')
    def ensure(deadline):
        if Path(args.stop).exists() or (ROOT/'STOP').exists():raise RuntimeError('STOP_REQUESTED')
        if time.monotonic()>=deadline:raise TimeoutError('ORIGINAL_WALL_BUDGET')
    try:
        ensure(args.started+900)
        if sha(args.training)!=plan['training']['sha256'] or sha(args.native_manifest)!=plan['native_manifest']['sha256']:
            raise ValueError('Original training/native manifest differs')
        bindings=read(args.bindings)
        if set(bindings)!=set(plan['model_order']):raise ValueError('Exact four relocated model bindings required')
        cache=Path(args.cache).resolve()
        if cache==out.resolve() or out.resolve() in cache.parents:raise ValueError('Model cache must be outside evidence output')
        # Cache is scratch outside the deliverable directory; never archive it.
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['TORCH_HOME']=str(cache)
        for model_id in plan['model_order']:
            ensure(args.started+900)
            def event(kind,value):writer.append(out/'LOAD_EVENTS.jsonl',dict(kind=kind,value=value))
            model=load(args.assets_root,bindings[model_id],read(args.training),model_id,event)
            expected=plan['model_contract'][model_id]
            if any(model[2].get(k)!=expected[k] for k in ('model_id','dose','seed','step','checkpoint_sha256','normalization_sha256')) or fingerprint(model[0].state_dict())!=expected['tensor_fingerprint']:
                raise ValueError('Exact original model identity required')
            models[model_id]=model
        ensure(args.started+900);phase='MEASUREMENT';measurement_started=time.monotonic()
        deadline=min(args.started+1788,measurement_started+900)
        writer.json(out/'INTENT.json',dict(plan_sha256=args.plan_sha256,started_monotonic=args.started,
            measurement_started_monotonic=measurement_started,measurement_deadline=deadline,no_resume=True))
        for case in plan['cases']:
            ensure(deadline)
            completed.append(case_run(case,models[case['model']],lambda event:Native(args.native_manifest,event),out,writer,
                lambda:ensure(deadline),plan['budget']['per_case_seconds']))
        status='COMPLETE_FIXED_SIX_CASE_WINDOWS'
    except BaseException as error:
        status='PARTIAL_OR_ERROR';writer.json(out/'ERROR.json',dict(error_type=type(error).__name__,phase=phase,automatic_replay=False))
    finally:models.clear()
    writer.json(out/'TERMINAL.json',dict(status=status,completed_cases=len(completed),results=completed,
        plan_sha256=args.plan_sha256,phase=phase,provider_release_verified=False,scientific_aggregate_emitted=False,automatic_replay=False))
    files=[dict(path=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.rglob('*')) if p.is_file()]
    save(out/'INVENTORY.json',dict(files=files,raw_observations_included=True,model_payloads_included=False))
    return status


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker',action='store_true')
    for name in ('plan','plan-sha256','assets-root','bindings','training','native-manifest','cache','output','stop'):p.add_argument('--'+name,required=True)
    p.add_argument('--started',required=True,type=float);a=p.parse_args()
    if a.worker:return worker(a)
    if sys.platform!='linux':raise ValueError('Owned process-group wrapper requires native Linux')
    verify_plan(a.plan,a.plan_sha256)
    output=Path(a.output);output.mkdir(parents=True,exist_ok=False)
    from research.act_continuation_20261027.cloud026.entry import bounded
    argv=[sys.executable,'-B','-m',__spec__.name,'--worker']
    for key,value in vars(a).items():
        if key=='worker':continue
        argv+=['--'+key.replace('_','-'),str(output/'measurement') if key=='output' else str(value)]
    rc=bounded(argv,ROOT,dict(os.environ),a.started+1792,a.stop,output/'WORKER.log')
    save(output/'OWNED_RETURN.json',dict(returncode=rc,provider_release_verified=False,automatic_replay=False))
    return 'WORKER_RETURNED'


if __name__=='__main__':
    result=main();print(result);raise SystemExit(0 if result in ('COMPLETE_FIXED_SIX_CASE_WINDOWS','WORKER_RETURNED') else 2)
