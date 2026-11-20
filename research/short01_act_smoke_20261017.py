"""Finite ACT engineering:4continuous vs2+resume2 updates, then2x12controls."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import pickle
import random
import shutil
import sys
import time

ENTRY=time.monotonic()
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from research import short01_act_data_20261017 as data
from research import short01_act_model_20261017 as model
from research.readout_recovery_controls_20261017 import Ledger,Incomplete,PauseRequested,verify_sources
from research.skill_recovery import common

PLAN=ROOT/'plans/20261017_short01_act_smoke'
RUN=ROOT/'runs/short01_act_smoke_20261017'
REPORT=ROOT/'reports/fte_paper_act_baseline_20261017'


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):return data.sha(path)


def resolved_sources(c):
    sources=dict(c['source_manifest'])
    for path in sorted((PLAN/'source_revisions').glob('*.json')):
        revision=read(path)
        if revision['contract_digest']!=c['contract_sha256']:raise ValueError('Smokesourcerevisioncontract')
        for name,change in revision['changes'].items():
            if sources.get(name)!=change['old']:raise ValueError('Smokesourcerevisionparent')
            sources[name]=change['new']
    return sources


def recursive_hash(value):
    import torch
    h=hashlib.sha256()
    def visit(v):
        if isinstance(v,torch.Tensor):
            a=v.detach().cpu().contiguous().numpy();h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
        elif isinstance(v,np.ndarray):h.update(str(v.dtype).encode());h.update(str(v.shape).encode());h.update(v.tobytes())
        elif isinstance(v,dict):
            for key in sorted(v,key=repr):h.update(repr(key).encode());visit(v[key])
        elif isinstance(v,(list,tuple)):
            h.update(type(v).__name__.encode())
            for item in v:visit(item)
        else:h.update(repr(v).encode())
    visit(value);return h.hexdigest()


def state_identity(policy,optimizer,scheduler,sampler):
    return dict(model=recursive_hash(policy.state_dict()),optimizer=recursive_hash(optimizer.state_dict()),
                scheduler=recursive_hash(scheduler.state_dict()),sampler=recursive_hash(sampler.state()),
                rng=recursive_hash(model.rng_state()))


def prepare():
    start=time.monotonic();PLAN.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
    if (PLAN/'CONTRACT.json').exists():raise FileExistsError('Preserve originalsmokecontract')
    manifest=read(REPORT/'ACT_DATA_MANIFEST.json')
    retained=set(read(REPORT/'FTE_DATA_AND_RETAINED_IDS.json')['evaluation_reset_ids'])
    devfile=ROOT/'runs/rbc_dev_h6_5000_20261006/RESETS_MATERIALIZED.json'
    dev=read(devfile)['resets'][:2]
    if [v['seed'] for v in dev]!=[20261302,20261304] or any(v['seed'] in retained for v in dev):
        raise ValueError('Fixed openeddevIDs differ/overlap retained100')
    paths=[Path(__file__),ROOT/'research/short01_act_data_20261017.py',ROOT/'research/short01_act_model_20261017.py',
           REPORT/'ACT_DATA_MANIFEST.json',REPORT/'FTE_DATA_AND_RETAINED_IDS.json',devfile,
           ROOT/'src/spatial/backend.py',ROOT/'src/spatial/runtime.py',ROOT/'scripts/run.ps1',
           ROOT/'research/skill_recovery/rollout.py',ROOT/'research/skill_recovery/common.py',
           ROOT/'research/readout_endpoint_eval_20261017.py',ROOT/'research/readout_recovery_controls_20261017.py',
           model.CONFIG,Path('C:/Users/28389/Desktop/lerobot/so101-workspace/cache/torch/hub/checkpoints/resnet18-f37072fd.pth')]
    paths.extend(Path(p) for p in manifest['source_hashes'])
    # Read source identities without importing/constructing a GPU model.
    native_root=Path('C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/Lib/site-packages/lerobot/policies/act')
    paths.extend([native_root/'modeling_act.py',native_root/'configuration_act.py'])
    for p,expected in manifest['source_hashes'].items():
        if sha(p)!=expected:raise ValueError('FTEsourceasset drift')
    contract=dict(schema='short01-act-eight-update-smoke-v1',authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; human short01task; Astra boundedACTsmoke adjudication',
        source_manifest={str(p.resolve()):sha(p) for p in set(paths)},training_seed=7199,sampler_seed=17199,
        phases=dict(continuous=4,pause=2,resume=2),max_optimizer_updates=8,microbatch=4,accumulate=4,
        optimizer='AdamW',policy_lr=1e-4,backbone_lr=1e-5,weight_decay=1e-4,
        scheduler='warmup500/cosine5000optimizersteps; engineering8steps not formaltraining',
        precision='float32',deterministic=True,resume_tolerance='bitwise model/optimizer/scheduler/sampler/RNG; no posthoc relaxation',
        dev_resets=dev,controls_each=12,engineering_only=True,formal_endpoints_may_not_reuse_smoke_weights=True,
        counter_caps=dict(updates=8,attempts=2,actions=24,queries=4,physics=1200,renders=56),
        stage_caps_s=dict(smoke=1800),total_activity_cap_s=1800,
        prior_stage_charge_upper_s=dict(smoke=0.),prior_counter_charge_upper=dict(updates=0,attempts=0,actions=0,queries=0,physics=0,renders=0),
        persistent_bytes=2*1024**3,free_floor_bytes=1024**3,
        no_teacher_no_formal_test_roots=True,known_l1_must_be_closed_before_execution=True,
        pause='explicit internal engineeringrequest atcompleteupdate2, durablecheckpoint, process exits; resume in fresh process',
        mask_loss='nativeACTmaskedL1mean over batch16xchunk16xXY2 inclzero-padded denominator, plusKL10',
        preprocessing='adapter exactlyonce; nativeforward no processor; serving inverse uses same trainstats',
        no_model_or_environment_during_prepare=True)
    # The immutablecontract incorporates its canonicaldigest for the reusedledger.
    digest=hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    contract['contract_sha256']=digest
    common.write_json(PLAN/'CONTRACT.json',contract)
    common.write_json(PLAN/'PREPARATION_ACTIVITY.json',dict(measured_prepare_s=time.monotonic()-start,canonical_contract_digest=digest,
        definition='CPU import/sourcehash/configuration; no model or renderer construction'))
    print(json.dumps(dict(status='SMOKE_PREPARED',contract_digest=digest,devIDs=[v['seed'] for v in dev])))


class SmokeBudget:
    def __init__(self,c):
        self.c=c;self.ledger=Ledger(RUN/'budget_ledger.json',c);self.ledger.enter('smoke')
        self.key=None;self.unit_actual={};self.actual=self.ledger.state.setdefault('actual',dict(c['prior_counter_charge_upper']))
        if not self.ledger.state.get('preparation_added'):
            self.ledger.state['spent_s']['smoke']+=read(PLAN/'PREPARATION_ACTIVITY.json')['measured_prepare_s']
            self.ledger.state['preparation_added']=True
        if not self.ledger.state.get('preexecution_validation_added'):
            self.ledger.state['spent_s']['smoke']+=read(PLAN/'PREEXECUTION_VALIDATION.json')['measured_cpu_controls_s']
            self.ledger.state['preexecution_validation_added']=True
        self.ledger.state['spent_s']['smoke']+=max(0,time.monotonic()-ENTRY)
        self.ledger.tick();self.tick()
    def tick(self):
        self.ledger.tick();self.ledger.check_caps()
        used=sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())
        if used>self.c['persistent_bytes']:raise Incomplete('smoke2GiBoutputcap')
        if shutil.disk_usage(ROOT).free<self.c['free_floor_bytes']:raise Incomplete('smoke1GiBfreefloor')
        if (ROOT/'STOP').exists() or (RUN/'STOP').exists():raise PauseRequested('UserSTOP atsafeupdate/episode boundary')
    def reserve(self,key,counts):
        self.tick();self.ledger.reserve(key,counts);self.unit_actual[key]=dict(self.c['prior_counter_charge_upper'])
    def count(self,key,field,n=1):
        reservation=next(v for v in self.ledger.state['reservations'] if v['key']==key)
        if self.unit_actual[key][field]+n>reservation['counts'][field]:raise Incomplete('smokeunitcountercap '+field)
        self.unit_actual[key][field]+=n;self.actual[field]+=n
    def commit(self,key):self.ledger.commit(key,self.unit_actual[key])


def checkpoint(path,payload,c):
    import torch
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError('preserve engineeringcheckpoint')
    estimate=sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())
    # Actual ACT size measured before serialization; optimizerstate commonly2xparameters.
    tensorbytes=sum(v.numel()*v.element_size() for v in payload['model'].values())
    if estimate+tensorbytes*4>c['persistent_bytes']:raise Incomplete('Insufficientsmokecheckpointbudget')
    if shutil.disk_usage(ROOT).free<c['free_floor_bytes']+tensorbytes*4:
        raise Incomplete('Insufficientfreespaceforcheckpointandfloor')
    tmp=path.with_suffix('.pt.tmp')
    with tmp.open('xb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
    if sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())>c['persistent_bytes']:
        raise Incomplete('Actualserializedcheckpoint exceeds2GiBcap')
    os.replace(tmp,path)
    restored=torch.load(path,map_location='cpu',weights_only=False)
    if recursive_hash(restored)!=recursive_hash(payload):raise ValueError('Postsavecheckpointreadback differs')
    del restored
    return sha(path)


class ACTServer:
    def __init__(self,policy,stats):self.policy=policy;self.stats=stats
    def synchronize(self):
        import torch
        torch.cuda.synchronize()
    def chunk(self,window):
        import torch
        obs=window[-1]
        joint=np.array([obs[k] for k in ('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll')],dtype=np.float32)
        normalized=data.observation_numpy({camera:obs[camera] for camera in ('cam_top','cam_side')},joint,self.stats)
        batch={key:torch.from_numpy(value[None]).cuda() for key,value in normalized.items()}
        self.policy.eval()
        with torch.inference_mode():pred=self.policy.predict_action_chunk(batch)
        if pred.shape!=(1,16,2):raise ValueError('NativeACTinferencechunkshape')
        physical=data.unnormalize(pred[0,:6].cpu().numpy(),self.stats['action']).astype(np.float32)
        if not np.isfinite(physical).all() or np.abs(physical).max()>1:
            raise ValueError('InvalidabsoluteXYaction in[-1,1]space')
        return physical
    def close(self):pass


def phase(name):
    import torch
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8',':16:8'):
        raise RuntimeError('Deterministic cuBLAS environment absent before anyGPUwork')
    c=read(PLAN/'CONTRACT.json');verify_sources(resolved_sources(c))
    acceptance=read(PLAN/'LOCAL_ACCEPTANCE.json')
    source_bundle=hashlib.sha256(json.dumps(resolved_sources(c),sort_keys=True).encode()).hexdigest()
    if not acceptance['accepted'] or acceptance['resolved_source_digest']!=source_bundle:
        raise ValueError('CurrentACTsmokesourceacceptance missing')
    longrun=ROOT/'runs/readout_newid_replication_20261017'
    if (longrun/'owner.json').exists() or not (longrun/'RESULT.json').exists():
        raise RuntimeError('CurrentL1mustfinishandseal beforeACTGPU')
    audit_path=ROOT/'reports/readout_newid_replication_20261017/FINAL_AUDIT.json'
    if not audit_path.exists():
        raise RuntimeError('L1finalauditmissing; do not bypass humans seal-thenpause condition')
    l1result=read(longrun/'RESULT.json');audit=read(audit_path);l1budget=read(longrun/'BUDGET.json')
    if (l1result.get('status')!='COMPLETE' or audit.get('status')!='PASS_SAVED_NEWID_AUDIT' or
        audit.get('result_sha256')!=sha(longrun/'RESULT.json') or l1result.get('terminal_budget_sha256')!=sha(longrun/'BUDGET.json') or
        l1budget.get('session_open') is not None or audit.get('contract_sha256')!=l1result.get('contract_digest')):
        raise RuntimeError('L1 terminal/audit identity isnot qualified and sealed')
    if any(RUN.glob('*_INCOMPLETE.json')):raise RuntimeError('Priorfailedsmokeattempt retained; no automaticrepeat')
    if (RUN/(name+'_RESULT.json')).exists():raise FileExistsError('No automaticrepeat of smokephase')
    if name in ('pause','resume') and not (RUN/'continuous_RESULT.json').exists():
        raise ValueError('Continuousreference missing before split/resume')
    if name=='resume' and not (RUN/'pause_RESULT.json').exists():raise ValueError('Realcompletedpause missing')
    with common.worker_session(RUN,stage='short01-act-smoke-'+name,device='cuda'):
        budget=SmokeBudget(c)
        if budget.ledger.state['reservations']:raise Incomplete('Uncommittedsmokeattempt UNKNOWN; do not replay')
        manifest=read(REPORT/'ACT_DATA_MANIFEST.json')
        torch.set_num_threads(2);torch.cuda.reset_peak_memory_stats()
        policy=model.make_model(c['training_seed']);optimizer,scheduler=model.optimizer_and_scheduler(policy)
        dataset=data.Dataset(manifest,'train');sampler=model.Sampler([r['steps'] for r in dataset.rows],c['sampler_seed'])
        initial=model.tensor_digest(policy.state_dict());step0=0;times=[]
        if name=='resume':
            pause=read(RUN/'pause_RESULT.json');path=RUN/'checkpoint_pause.pt'
            if sha(path)!=pause['checkpoint_sha256']:raise ValueError('PausedcheckpointSHA mismatch')
            payload=torch.load(path,map_location='cpu',weights_only=False)
            if payload['contract_digest']!=c['contract_sha256'] or payload['step']!=2:
                raise ValueError('Smokeresumecontract/cursor mismatch')
            policy.load_state_dict(payload['model']);optimizer.load_state_dict(payload['optimizer']);scheduler.load_state_dict(payload['scheduler'])
            sampler.restore(payload['sampler']);model.restore_rng(payload['rng']);step0=2
            if state_identity(policy,optimizer,scheduler,sampler)!=pause['state_identity']:
                raise ValueError('Loadedresumeidentity differsbeforecontinuation')
        # Record actual parameter groups and verify that both group types change.
        representative={name_:next(p for n,p in policy.named_parameters() if n.startswith(prefix) and p.requires_grad).detach().cpu().clone()
                        for name_,prefix in [('backbone','model.backbone'),('policy','model.action_head')]}
        for offset in range(c['phases'][name]):
            budget.tick();key=f'{name}|optimizer_update{step0+offset+1}'
            counts=dict(c['prior_counter_charge_upper']);counts['updates']=1;budget.reserve(key,counts)
            result=model.update(policy,optimizer,scheduler,dataset,sampler,guard=budget.tick)
            budget.count(key,'updates');budget.commit(key);times.append(result)
        identity=state_identity(policy,optimizer,scheduler,sampler)
        changed={name_:not torch.equal(before,next(p for n,p in policy.named_parameters() if n.startswith(prefix) and p.requires_grad).detach().cpu())
                 for (name_,prefix),before in zip([('backbone','model.backbone'),('policy','model.action_head')],representative.values())}
        if not all(changed.values()):raise ValueError('Actualbackboneorpolicyparametersdidnotchange')
        cp_sha=None
        if name=='pause':
            common.write_json(RUN/'INTERNAL_ENGINEERING_PAUSE_REQUEST.json',dict(after_optimizer_step=2,source='frozen smoke contract, not a humanSTOP'))
            cp_sha=checkpoint(RUN/'checkpoint_pause.pt',dict(step=2,contract_digest=c['contract_sha256'],model=policy.state_dict(),
                optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),sampler=sampler.state(),rng=model.rng_state()),c)
        if name=='resume':
            continuous=read(RUN/'continuous_RESULT.json')
            if identity!=continuous['state_identity']:raise ValueError('Bitwisecontinuous/resumedmodel/stateidentity failed')
        report=dict(status='PAUSED_AT_REGISTERED_SAFE_UPDATE' if name=='pause' else 'COMPLETE',phase=name,
            contract_digest=c['contract_sha256'],initial_model_sha256=initial,state_identity=identity,
            actual_optimizer_updates=c['phases'][name],final_step=step0+c['phases'][name],
            checkpoint_sha256=cp_sha,backbone_and_policy_changed=changed,step_metrics=times,
            total_parameters=sum(p.numel() for p in policy.parameters()),trainable_parameters=sum(p.numel() for p in policy.parameters() if p.requires_grad),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            group_names=[g['name'] for g in optimizer.param_groups],group_lrs=[g['lr'] for g in optimizer.param_groups])
        common.write_json(RUN/(name+'_TRAINING_IDENTITY.json'),dict(report,status='TRAINING_STATE_CHECK_COMPLETE_OVERALL_ENGINEERING_NOT_YET_COMPLETE'))
        if name=='resume':
            from research import readout_endpoint_eval_20261017 as counts
            from research.skill_recovery import rollout
            backend=counts.CountedBackend(budget);server=ACTServer(policy,manifest['stats']);rows=[]
            try:
                for item in c['dev_resets']:
                    key='dev|'+str(item['seed']);caps=dict(c['prior_counter_charge_upper']);caps.update(attempts=1,actions=12,queries=2,physics=600,renders=28)
                    budget.reserve(key,caps);backend.key=key
                    class CountedACT:
                        def synchronize(self):server.synchronize()
                        def chunk(self,window):budget.count(key,'queries');return server.chunk(window)
                    row,arrays=rollout.trajectory(backend,CountedACT(),condition=common.condition_for_cell('home'),
                        reset_seed=item['seed'],inference_seed=item['seed']+1000000,mode='h6',horizon=6,executed_length=6,max_steps=12,record_images=False)
                    if budget.unit_actual[key]!=dict(updates=0,attempts=1,actions=row['steps'],queries=row['generations'],physics=row['steps']*50,renders=row['steps']*2+4):
                        raise ValueError('Devsmokecountersdiffer')
                    common.episode_unit(RUN,'dev_smoke',key,row=row,arrays=arrays);budget.commit(key);rows.append(row)
            finally:backend.close()
            common.write_json(RUN/'DEV_SMOKE.json',dict(status='COMPLETE_ENGINEERING_ONLY',rows=rows,not_method_or_convergence_evidence=True))
        policy.cpu();del policy,optimizer,scheduler;torch.cuda.empty_cache();budget.tick()
        budget.ledger.state['status']='PAUSED' if name=='pause' else 'COMPLETE_PHASE';budget.ledger.persist()
        common.write_json(RUN/(name+'_RESULT.json'),report)
        common.write_json(RUN/'STATUS.json',dict(status=budget.ledger.state['status'],phase=name,contract_digest=c['contract_sha256'],updates=budget.actual['updates']))
        print(json.dumps(dict(status=report['status'],phase=name,updates=budget.actual['updates'],spent_s=budget.ledger.state['spent_s'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','continuous','pause','resume'])
    args=parser.parse_args()
    try:prepare() if args.command=='prepare' else phase(args.command)
    except BaseException as error:
        if args.command!='prepare' and RUN.exists():
            common.write_json(RUN/(args.command+'_INCOMPLETE.json'),dict(status='INCOMPLETE',error_type=type(error).__name__,
                error=str(error),phase=args.command,partial_attempts_preserved=True,no_retry_or_refund=True))
            common.write_json(RUN/'STATUS.json',dict(status='INCOMPLETE',phase=args.command,error=str(error)))
        raise
