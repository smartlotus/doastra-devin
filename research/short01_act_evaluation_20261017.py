"""Sealed ACT endpoints: fresh-process serving and exact retained-root follow-up."""
from pathlib import Path
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research import short01_act_formal_20261017 as f
from research import short01_act_recovery_20261017 as recovery

RUN=recovery.RUN
PLAN=ROOT/'plans/20261017_short01_act_evaluation'
REPORT=f.REPORT
TRAIN_PLAN=recovery.PLAN
REFERENCE=REPORT/'ACT_RETAINED_PHYSICAL_REFERENCES.json'
OLD_OUTCOMES=REPORT/'v1_recalculation/outcomes.csv'


def paired(reference,candidate):
    ids=sorted(candidate)
    if ids!=sorted(reference) or not ids:
        raise ValueError('Exactly paired nonempty outcomes required')
    diff=np.array([candidate[k]-reference[k] for k in ids])
    wins=int((diff==1).sum());losses=int((diff==-1).sum());n=wins+losses
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n) if n else 1.
    rng=np.random.default_rng(7301)
    samples=diff[rng.integers(0,len(ids),(10000,len(ids)))].mean(1)*100
    return dict(pairs=len(ids),wins=wins,losses=losses,difference_pp=float(diff.mean()*100),
                exact_mcnemar_p=p,pointwise_paired_bootstrap_95_pp=np.percentile(samples,[2.5,97.5]).tolist())


def holm(rows):
    previous=0.
    for i,key in enumerate(sorted(rows,key=lambda k:rows[k]['exact_mcnemar_p'])):
        previous=max(previous,min(1.,(len(rows)-i)*rows[key]['exact_mcnemar_p']))
        rows[key].update(holm_family='new_six_ACT_retained_contrasts',holm_p=previous)
    return rows


def sealed(require_closed_budget=True):
    seal=f.read(RUN/'ENDPOINTS_SEALED.json')
    contract=f.read(TRAIN_PLAN/'CONTRACT.json')
    budget=f.read(RUN/'BUDGET.json')
    if seal['contract_digest']!=contract['contract_sha256']:
        raise ValueError('Endpoint contract differs')
    if require_closed_budget and (budget['status'] not in ('TRAINING_COMPLETE_BOTH_ENDPOINTS_SEALED','PAUSED_EVALUATION') or budget['pending'] or budget['session_open']):
        raise ValueError('Both complete fixed endpoints are required before any test/profile')
    if {v['seed'] for v in seal['endpoints']}!={7101,7102}:
        raise ValueError('Both optimizer seeds must be sealed')
    for v in seal['endpoints']:
        if v['step']!=5000 or f.data.sha(RUN/str(v['seed'])/'final.pt')!=v['final_sha256']:
            raise ValueError('Final endpoint checksum/step differs')
    return contract,seal


def prepare():
    # Legal before training finishes: freeze protocol/source, but not endpoints.
    if (PLAN/'PROTOCOL.json').exists():raise FileExistsError('Existing evaluation protocol')
    reference=f.read(REFERENCE)
    ids=f.read(REPORT/'FTE_DATA_AND_RETAINED_IDS.json')['evaluation_reset_ids']
    if len(ids)!=100 or [v['seed'] for v in reference['ordered_resets']]!=ids:
        raise ValueError('Exact retained order differs')
    inputs=[Path(__file__),ROOT/'research/readout_endpoint_eval_20261017.py',
            ROOT/'research/fte_followup/recovery_validation.py',ROOT/'research/skill_recovery/rollout.py',
            ROOT/'research/short01_act_smoke_20261017.py',ROOT/'research/short01_act_model_20261017.py',
            ROOT/'research/short01_act_data_20261017.py',REFERENCE,OLD_OUTCOMES,
            REPORT/'ACT_DATA_MANIFEST.json',TRAIN_PLAN/'CONTRACT.json']
    inputs += [ROOT/'research/short01_act_recovery_20261017.py',TRAIN_PLAN/'LOCAL_ACCEPTANCE.json']
    inputs += list((TRAIN_PLAN/'source_revisions').glob('*.json'))
    protocol=dict(schema='short01-sealed-ACT-evaluation-v1',training_contract=f.data.sha(TRAIN_PLAN/'CONTRACT.json'),
                  source_manifest={str(p):f.data.sha(p) for p in inputs},reset_order=ids,
                  seeds=[7101,7102],controls_each=1000,execution_horizon=6,profile_repeats=2,
                  calls_each_profile=dict(first=1,warmup=10,timed=100),profile_queries_total=444,
                  counter_caps=dict(attempts=200,actions=200000,queries=33400,physics=10000000,renders=400800),
                  profile_input='first sorted training trajectory, anchor0; no retained observation',
                  profile_scope='server construction/first query/full ACTServer.chunk, synchronized batch1; predicts16/serves6; no physics',
                  statistics='six new contrasts,exact two-sided McNemar,paired bootstrap10000seed7301,new Holm familyalpha.05',
                  no_test_selection=True,no_technical_retries=True,retained_not_independent_confirmation=True)
    protocol['digest']=f.digest(protocol)
    PLAN.mkdir(exist_ok=True,parents=True);f.atomic(PLAN/'PROTOCOL.json',protocol)
    print(json.dumps(dict(status='SOURCE_PROTOCOL_FROZEN_NO_TEST',digest=protocol['digest'])))


def verify_protocol():
    p=f.read(PLAN/'PROTOCOL.json')
    raw={k:v for k,v in p.items() if k!='digest'}
    if f.digest(raw)!=p['digest']:raise ValueError('Evaluation protocol changed')
    f.verify_sources(p['source_manifest'])
    a=f.read(PLAN/'LOCAL_ACCEPTANCE.json')
    if not a.get('accepted') or a['protocol_digest']!=p['digest']:
        raise ValueError('Focused evaluator acceptance missing')
    return p


def profile_window():
    manifest=f.read(REPORT/'ACT_DATA_MANIFEST.json')
    row=next(r for r in manifest['rows'] if r['split']=='train')
    folder=Path(row['folder']);obs={}
    for camera in ('cam_top','cam_side'):
        obs[camera]=np.asarray(np.load(folder/(camera+'.npy'),mmap_mode='r',allow_pickle=False)[0]).copy()
    joints=np.load(folder/'joint_state.npy',mmap_mode='r',allow_pickle=False)[0]
    obs.update({key:float(value) for key,value in zip(('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll'),joints)})
    return [obs,obs]


def verify_export(seed):
    """CPU preflight: independently tie exported tensors to the sealed state."""
    import torch
    seal=f.read(RUN/'ENDPOINTS_SEALED.json')
    endpoint=next(v for v in seal['endpoints'] if v['seed']==seed)
    parent=RUN/str(seed)/'final.pt';weights=RUN/str(seed)/'deployment_weights.pt'
    receipt=f.read(weights.with_suffix('.json'))
    if f.data.sha(parent)!=endpoint['final_sha256'] or receipt['sealed_checkpoint_sha256']!=endpoint['final_sha256']:
        raise ValueError('Export parent is not the sealed endpoint')
    parent_payload=torch.load(parent,map_location='cpu',weights_only=False)
    expected=f.smoke.recursive_hash(parent_payload['model'])
    if parent_payload['step']!=5000 or parent_payload['training_identity']['model']!=expected:
        raise ValueError('Sealed model-tensor identity differs')
    del parent_payload
    if f.data.sha(weights)!=receipt['sha256']:raise ValueError('Export checksum differs')
    payload=torch.load(weights,map_location='cpu',weights_only=False)
    if f.smoke.recursive_hash(payload['model'])!=expected or receipt['model_state_identity']!=expected:
        raise ValueError('Export tensors differ from sealed model')
    if payload['step']!=5000 or payload['seed']!=seed or payload['stats']!=f.read(REPORT/'ACT_DATA_MANIFEST.json')['stats'] or f.digest(payload['stats'])!=receipt['normalizer_identity']:
        raise ValueError('Export step/seed/normalizer differs')
    del payload
    return receipt


def profile_child(seed,repeat):
    import torch
    verify_protocol()
    # Parent endpoint seal is checked again without changing the parent writer.
    contract,seal=sealed(require_closed_budget=False)
    parent_budget=f.read(RUN/'BUDGET.json')
    pending=parent_budget.get('pending') or {}
    if not f.common.owner_alive(RUN) or pending.get('key')!=f'profile|{seed}|{repeat}' or pending.get('reserved')!={'serving_queries':111}:
        raise ValueError('Fresh child requires the exact live parent111-query reservation')
    folder=RUN/'serving_profile'/f'{seed}_{repeat}'
    if (folder/'RESULT.json').exists():raise FileExistsError('No profile replay')
    started=time.monotonic();count=0;window=profile_window()
    with f.common.worker_session(folder,stage='ACT-fresh-serving-profile',device='cuda'):
        try:
            # Source/parent tensor audit precedes the measured constructor.
            # It is CPU-only and remains charged as preparation activity.
            preflight_start=time.perf_counter();export_receipt=verify_export(seed)
            preflight_ms=(time.perf_counter()-preflight_start)*1000
            torch.set_num_threads(2);torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            policy=f.model.make_model(seed)
            weights=RUN/str(seed)/'deployment_weights.pt'
            payload=torch.load(weights,map_location='cpu',weights_only=False)
            policy.load_state_dict(payload['model']);policy.eval();policy.requires_grad_(False)
            server=f.smoke.ACTServer(policy,payload['stats']);del payload
            torch.cuda.synchronize();construction_ms=(time.perf_counter()-start)*1000
            after_construction=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
            values=[];first=None
            for i in range(111):
                if time.monotonic()-started>=300:raise f.Incomplete('Profile child300s bound')
                torch.cuda.synchronize();start=time.perf_counter()
                action=server.chunk(window);torch.cuda.synchronize()
                ms=(time.perf_counter()-start)*1000;count+=1
                if action.shape!=(6,2) or not np.isfinite(action).all():raise ValueError('Invalid served six-control chunk')
                if i==0:first=ms
                elif i>=11:values.append(ms)
            result=dict(status='COMPLETE',scope='FRESH_SERVER_PROFILE_NOT_OS_PROCESS_STARTUP',seed=seed,repeat=repeat,
                        serving_queries=count,warmup_queries=10,timed_queries=100,warm_ms=values,
                        query_p50_ms=float(np.median(values)),query_p95_ms=float(np.percentile(values,95)),
                        amortized_per_executed_control_p50_ms=float(np.median(values)/6),
                        construction_ms=construction_ms,first_query_ms=first,after_construction=after_construction,
                        CPU_identity_preflight_ms=preflight_ms,preflight_excluded_from_constructor=True,
                        sealed_checkpoint_sha256=export_receipt['sealed_checkpoint_sha256'],
                        deployed_model_state_identity=export_receipt['model_state_identity'],
                        after_warm=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved()),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        deployed_parameters=sum(p.numel() for p in policy.parameters()),
                        includes_native_unused_training_VAE_parameters=True,
                        inference_active_parameter_count='not separately instrumented',
                        bundle_bytes=sum(p.stat().st_size for p in (weights,weights.with_suffix('.json'))),
                        profile_wall_s=time.monotonic()-started,physical_controls=0)
            f.atomic(folder/'RESULT.json',result)
        except BaseException as error:
            f.atomic(folder/'INCOMPLETE.json',dict(error_type=type(error).__name__,error=str(error),attempted_queries=count,no_retry=True))
            raise


class CountedUnits:
    def __init__(self,budget):self.budget=budget;self.actual={};self.reserved={};self.key=None
    def tick(self):self.budget.tick()
    def reserve(self,key,counts):
        self.reserved[key]=dict(counts);self.actual[key]={k:0 for k in counts}
        self.budget.reserve(key,counts)
    def count(self,key,field,n=1):
        if self.actual[key][field]+n>self.reserved[key][field]:raise f.Incomplete('Unit count exceeded: '+field)
        self.actual[key][field]+=n
    def commit(self,key):
        for k,n in self.reserved[key].items():self.budget.state['actual'][k]-=n-self.actual[key][k]
        self.budget.commit()


def export_and_profile(contract,budget):
    import torch
    budget.stage='preparation';profiles=[]
    for seed in (7101,7102):
        path=RUN/str(seed)/'deployment_weights.pt'
        recovery.combined_storage([RUN],contract['persistent_bytes'],contract['free_floor_bytes'],contract['serialized_checkpoint_reservation_bytes'])
        if path.exists():
            verify_export(seed)
        else:
            payload=torch.load(RUN/str(seed)/'final.pt',map_location='cpu',weights_only=False)
            stats=f.read(REPORT/'ACT_DATA_MANIFEST.json')['stats']
            source_hash=f.read(RUN/str(seed)/'RESULT.json')['final_sha256']
            if f.data.sha(RUN/str(seed)/'final.pt')!=source_hash:raise ValueError('Source endpoint changed')
            model_identity=f.smoke.recursive_hash(payload['model'])
            temp=path.with_suffix('.pt.tmp')
            with temp.open('xb') as stream:
                torch.save(dict(model=payload['model'],stats=stats,seed=seed,step=5000),stream);stream.flush();os.fsync(stream.fileno())
            restored=torch.load(temp,map_location='cpu',weights_only=False)
            if f.smoke.recursive_hash(restored['model'])!=model_identity or restored['stats']!=stats:
                raise ValueError('Export readback differs')
            del restored
            os.replace(temp,path)
            # Receipt is the atomic commit marker; absent receipt is unaccepted.
            f.atomic(path.with_suffix('.json'),dict(sha256=f.data.sha(path),seed=seed,step=5000,
                     sealed_checkpoint_sha256=source_hash,model_state_identity=model_identity,
                     normalizer_identity=f.digest(stats),
                     initialization='native ACT/ImageNet factory then load model-only state; no teacher or optimizer GPU state',
                     input='two RGB224 views and five joints; single currentframe',output='16predicted XY targets; first6served'))
            del payload
        budget.tick()
        for repeat in (1,2):
            if f.stop_requested():raise f.common_pause('STOP before fresh profile process')
            result_path=RUN/'serving_profile'/f'{seed}_{repeat}/RESULT.json'
            completed=budget.state.setdefault('completed_profiles',[])
            if f'{seed}_{repeat}' in completed:
                saved=f.read(result_path)
                if saved['serving_queries']!=111:raise ValueError('Saved profile invalid')
                profiles.append(saved);continue
            budget.reserve(f'profile|{seed}|{repeat}',dict(serving_queries=111))
            command=['powershell.exe','-WindowStyle','Hidden','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/run.ps1'),
                     'fte-module','research.short01_act_evaluation_20261017','profile-child','--seed',str(seed),'--repeat',str(repeat)]
            log=RUN/'serving_profile'/f'{seed}_{repeat}.log';log.parent.mkdir(exist_ok=True)
            with log.open('xb') as stream:
                process=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            budget.tick()
            if process.returncode:raise f.Incomplete('Profile child failed; reserved calls UNKNOWN, no retry')
            result=f.read(RUN/'serving_profile'/f'{seed}_{repeat}/RESULT.json')
            if result['serving_queries']!=111 or len(result['warm_ms'])!=100:raise ValueError('Incomplete profile')
            completed.append(f'{seed}_{repeat}');budget.commit();profiles.append(result)
    f.atomic(REPORT/'ACT_SERVING_COSTS.json',dict(protocol='four fresh native ACT server processes; historical timings not identical protocol',profiles=profiles))


def evaluate(contract,budget,protocol):
    import torch
    from spatial.runtime import ProjectLock
    from research.deployment_efficiency.g05_train import admit_or_wait
    from research.readout_endpoint_eval_20261017 import CountedBackend
    from research.fte_followup.recovery_validation import ResetGuard
    from research.skill_recovery import rollout
    refs=f.read(REFERENCE)['ordered_resets'];counter=CountedUnits(budget);rows=[]
    budget.stage='evaluation'
    with ProjectLock(RUN):
        admission=admit_or_wait(0)
        f.atomic(RUN/'EVALUATION_GPU_ADMISSION.json',admission)
        backend=CountedBackend(counter)
        try:
            for seed in protocol['seeds']:
                keys=[f'act_{seed}|{v["seed"]}' for v in refs]
                if all(k in budget.state.get('completed_evaluation_units',[]) for k in keys):
                    rows.extend(f.common.episode_unit(RUN,'ACT_retained',k)[0] for k in keys)
                    continue
                verify_export(seed)
                policy=f.model.make_model(seed);payload=torch.load(RUN/str(seed)/'deployment_weights.pt',map_location='cpu',weights_only=False)
                policy.load_state_dict(payload['model']);policy.eval();policy.requires_grad_(False)
                server=f.smoke.ACTServer(policy,payload['stats']);del payload
                for reference in refs:
                    if f.stop_requested():raise f.common_pause('STOP at complete retained-episode boundary')
                    sid=reference['seed'];key=f'act_{seed}|{sid}'
                    if key in budget.state.setdefault('completed_evaluation_units',[]):
                        saved=f.common.episode_unit(RUN,'ACT_retained',key)
                        if saved is None:raise ValueError('Committed episode missing')
                        rows.append(saved[0]);continue
                    counter.reserve(key,dict(attempts=1,actions=1000,queries=167,physics=50000,renders=2004));backend.key=key
                    guard=ResetGuard(backend,reference['initial_state_sha256']);chunks=[];cameras=[]
                    class Server:
                        def synchronize(self):server.synchronize()
                        def chunk(self,window):
                            counter.count(key,'queries');budget.tick()
                            value=server.chunk(window);chunks.append(value.copy())
                            cameras.append([{cam:dict(sha256=__import__('hashlib').sha256(np.asarray(v[cam]).tobytes()).hexdigest(),
                                  std=float(np.std(v[cam]))) for cam in ('cam_top','cam_side')} for v in window])
                            return value
                    row,arrays=rollout.trajectory(guard,Server(),condition=f.common.condition_for_cell('home'),
                              reset_seed=sid,inference_seed=sid+1000000,mode='h6',horizon=6,executed_length=6,max_steps=1000,record_images=False)
                    if not row['valid']:raise f.Incomplete('Technical/initial invalid unit retained; no replacement or failure score')
                    expected=dict(attempts=1,actions=row['steps'],queries=row['generations'],physics=row['steps']*50,renders=row['steps']*2+4)
                    if counter.actual[key]!=expected:raise ValueError('Native/reset/render/query counters disagree')
                    arrays['raw_chunks6']=np.asarray(chunks)
                    if not np.array_equal(arrays['raw_chunks6'].reshape(-1,2)[:row['steps']],arrays['action_xy']):raise ValueError('Executed lanes mismatch')
                    row.update(model=f'act_{seed}',initial_state_sha256=guard.fingerprint,camera_receipts=cameras,
                               checkpoint_sha256=f.read(RUN/str(seed)/'RESULT.json')['final_sha256'])
                    f.common.episode_unit(RUN,'ACT_retained',key,row=row,arrays=arrays)
                    budget.state['completed_evaluation_units'].append(key)
                    counter.commit(key);rows.append(row)
                    print(json.dumps(dict(model=row['model'],done=len(rows),success=row['success'],steps=row['steps'])),flush=True)
                policy.cpu();del policy,server;torch.cuda.empty_cache()
        finally:backend.close()
    if len(rows)!=200:raise ValueError('Incomplete retained membership')
    f.atomic(REPORT/'ACT_RAW_OUTCOMES.json',dict(rows=[{k:v for k,v in row.items() if k!='camera_receipts'} for row in rows],
             full_camera_receipts='run units/ACT_retained',retained_not_independent_confirmation=True))
    with (REPORT/'ACT_OUTCOMES.csv.tmp').open('x',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['model','reset_seed','success','steps','final_dxy','final_yaw_error_deg','stage'])
        writer.writeheader()
        writer.writerows({k:int(row[k]) if k=='success' else row[k] for k in writer.fieldnames} for row in rows)
    return rows


def saved_audit(rows,budget):
    expected={v['seed']:v['initial_state_sha256'] for v in f.read(REFERENCE)['ordered_resets']}
    checked=[];camera_stds=[]
    for row in rows:
        budget.tick()
        key=f'{row["model"]}|{row["reset_seed"]}'
        saved,arrays=f.common.episode_unit(RUN,'ACT_retained',key)
        n=saved['steps'];sid=saved['reset_seed']
        d=np.linalg.norm(arrays['block_xy']-arrays['target_xy'],axis=1)
        hits=np.flatnonzero((d<=.015)&(arrays['yaw_error_deg']<=5))
        if saved['initial_state_sha256']!=expected[sid] or bool(len(hits))!=bool(saved['success']):raise ValueError('Saved initial state/success mismatch')
        if (len(hits) and hits[0]!=n) or (not len(hits) and n!=1000):raise ValueError('First-hit/timeout mismatch')
        if not np.allclose(d,arrays['dxy'],rtol=0,atol=1e-12):raise ValueError('Saved positional metric mismatch')
        if not np.array_equal(arrays['replan_steps'],np.arange(0,n,6)):raise ValueError('Saved H6 cadence mismatch')
        if not np.array_equal(arrays['raw_chunks6'].reshape(-1,2)[:n],arrays['action_xy']):raise ValueError('Saved executed chunk mismatch')
        if not np.isclose(saved['final_dxy'],d[-1],rtol=0,atol=1e-12) or not np.isclose(saved['final_yaw_error_deg'],arrays['yaw_error_deg'][-1],rtol=0,atol=1e-12):raise ValueError('Terminal metrics mismatch')
        if len(saved['camera_receipts'])!=saved['generations']:raise ValueError('Camera receipt count mismatch')
        camera_stds.extend(v['std'] for frames in saved['camera_receipts'] for frame in frames for v in frame.values())
        if not np.isfinite(camera_stds).all():raise ValueError('Nonfinite diagnostic image statistics')
        checked.append(key)
    if len(set(checked))!=200:raise ValueError('Complete unique200 saved units required')
    f.atomic(REPORT/'ACT_SAVED_TRACE_AUDIT.json',dict(status='PASS_SAVED_TRACE_AUDIT',n=200,
             minimum_recorded_camera_std=float(min(camera_stds)),camera_variance_is_diagnostic_not_a_registered_validity_threshold=True,
             no_simulation_replay=True,scope='saved arrays/hash/firsthit/cadence/action/camera consistency, not independent scientific replication'))


def statistics(rows):
    old={}
    with OLD_OUTCOMES.open(newline='',encoding='utf8') as stream:
        for row in csv.DictReader(stream):old.setdefault(row['model'],{})[int(row['reset_seed'])]=int(row['success'])
    new={}
    for row in rows:
        sid=int(row['reset_seed']);group=new.setdefault(row['model'],{})
        if sid in group:raise ValueError('Duplicate ACT outcome')
        group[sid]=int(row['success'])
    contrasts={}
    for name,group in new.items():
        if len(group)!=100:raise ValueError('Complete registered contrast requires100 pairs')
        for baseline in ('fte_6101','fte_6102','ddim25'):
            contrasts[name+'_minus_'+baseline]=paired(old[baseline],group)
    result=dict(summary={k:dict(successes=sum(v.values()),n=len(v)) for k,v in new.items()},
                contrasts=holm(contrasts),scope='Two fixed training seeds; inspected retained roots; not independent method confirmation')
    f.atomic(REPORT/'ACT_PAIRED_STATISTICS.json',result)
    return result


def run(resume=False):
    protocol=verify_protocol();contract,seal=sealed();f.RUN=RUN
    if (RUN/'EVALUATION_INCOMPLETE.json').exists():raise f.Incomplete('Preserve failed evaluation; no automatic retry')
    if (RUN/'ACT_EVALUATION_RESULT.json').exists():raise FileExistsError('Evaluation already complete')
    state=f.read(RUN/'BUDGET.json')
    if resume:
        if state['status']!='PAUSED_EVALUATION':raise ValueError('Explicit evaluation resume requires clean PAUSED_EVALUATION')
        if (RUN/'STOP').exists():
            history=RUN/'control_history';history.mkdir(exist_ok=True)
            os.replace(RUN/'STOP',history/f'{time.time_ns()}_EVAL_STOP.json')
    elif state['status']!='TRAINING_COMPLETE_BOTH_ENDPOINTS_SEALED':raise ValueError('Existing evaluation needs clean explicit resume')
    budget=None
    with f.common.worker_session(RUN,stage='short01-profile-retained-evaluation',device='cpu'):
        try:
            f.require_storage=recovery.combined_storage
            budget=f.Budget(contract,'preparation')
            f.verify_sources(recovery.resolved_sources(contract));budget.tick()
            activity=REPORT/'ACT_EXTRA_PREPARATION_ACTIVITY.json'
            if activity.exists():
                charged=budget.state.setdefault('charged_external_activities',[])
                for record in f.read(activity)['records']:
                    if record['id'] not in charged:
                        if not math.isfinite(record['measured_wall_s']) or record['measured_wall_s']<0:raise ValueError('Invalid external activity cost')
                        budget.state['spent_s']['preparation']+=record['measured_wall_s'];charged.append(record['id'])
                budget.tick(force=True)
            export_and_profile(contract,budget)
            rows=evaluate(contract,budget,protocol);saved_audit(rows,budget);result=statistics(rows);budget.tick(force=True)
            f.atomic(RUN/'ACT_EVALUATION_PROVISIONAL.json',dict(status='COMPLETE',contract_digest=contract['contract_sha256'],protocol_digest=protocol['digest'],statistics=result))
            budget.tick(force=True);budget.close('ACT_PROFILE_EVALUATION_COMPLETE');budget.check_caps()
            os.replace(REPORT/'ACT_OUTCOMES.csv.tmp',REPORT/'ACT_OUTCOMES.csv')
            os.replace(RUN/'ACT_EVALUATION_PROVISIONAL.json',RUN/'ACT_EVALUATION_RESULT.json')
        except f.common_pause as error:
            budget.close('PAUSED_EVALUATION')
            f.atomic(RUN/'EVALUATION_PAUSE.json',dict(reason=str(error),contract_digest=contract['contract_sha256']))
        except BaseException as error:
            if budget:budget.close('INCOMPLETE_EVALUATION')
            if (RUN/'ACT_EVALUATION_RESULT.json').exists():os.replace(RUN/'ACT_EVALUATION_RESULT.json',RUN/'ACT_EVALUATION_PROVISIONAL.json')
            f.atomic(RUN/'EVALUATION_INCOMPLETE.json',dict(error_type=type(error).__name__,error=str(error),no_retry=True))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','resume','profile-child']);parser.add_argument('--seed',type=int,choices=[7101,7102]);parser.add_argument('--repeat',type=int,choices=[1,2])
    args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='profile-child':profile_child(args.seed,args.repeat)
    else:run(resume=args.command=='resume')
