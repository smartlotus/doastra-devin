"""C009: change only the supplementary sampler; retain four original streams."""
from pathlib import Path
from copy import deepcopy
import argparse,json,random
import numpy as np
from research.skill_recovery import common,cycle_control,teacher_feature_bridge as bridge
from research.multiroot_correction import config,data,models,training,rollouts,evaluation,codec,storage,control
from research.multiroot_correction.runtime import Paused,Exhausted,state
from research import cohort_completion as prior,retention_parent as parent
from research.baseline_stability import training as base
from research.recovery_learning.training import initialize
from research.coupled_learning.training import feature_pool,optimizer_steps
from research.late_supervision.training import state_digest
from research.masked_terminal_v2.training import _masked_smooth_l1
from research.control_induced_transfer import native_entry
from research.p1_closeout.runtime import progress
from research.synchronized_visual_capture.worker import make_backend,release

ROOT=common.ROOT;PLAN=ROOT/'plans/20261016_supplement_schedule';RUN=ROOT/'runs/supplement_schedule_20261016'
PREPARED=PLAN/'CONTRACT_PREPARED.json';FROZEN=PLAN/'CONTRACT_FROZEN.json'
TASK='C009-supplement-schedule';LABEL='补充抽样流机制诊断'
REVIEW='webhelp/chatgpt_review/c009_supplement_schedule_review_20261016_v1'
CAPS=dict(optimizer_attempts=800,live_controls=520,live_substeps=26000,student_calls=88,native_restores=8,
    backends=16,encoder_loads=8,rendered_pairs=528,resets=0,conditioning_windows=0,expert_attempts=0)
PHASE_CAPS=dict(training=dict(optimizer_attempts=800),retention=dict(live_controls=520,student_calls=88))
PHASE_SECONDS=dict(training=600,retention=600)
FOUR=('original','late','angular','coupled')

class SwappedSamplers(training.SupplementSamplers):
    def __init__(self,seed):
        if seed not in (6101,6102):raise ValueError('only two prespecified parents')
        super().__init__(seed)
        self.supplement=np.random.default_rng((6102 if seed==6101 else 6101)+500000)

def four_state(rng):return {n:deepcopy(rng.state[n]) for n in FOUR}

def prepare():
    if PREPARED.exists() or FROZEN.exists():raise ValueError('retain C009 identity')
    old=common.read_json(ROOT/'plans/20261016_cohort_completion/CONTRACT_FROZEN.json')
    review=common.read_json(PLAN/'CONTRACT_REVIEW_V2.json')
    inputs=dict(old['inputs']);inputs.update(review['inputs'])
    def pin(p):
        p=Path(p);p=p if p.is_absolute() else ROOT/p
        inputs[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for n in ['plans/20261016_cohort_completion/CONTRACT_FROZEN.json','plans/20261016_retention_parent/CONTRACT_FROZEN.json',
              'plans/20261016_supplement_schedule/CONTRACT_REVIEW_V2.json',REVIEW+'/response.md',REVIEW+'/LOCAL_REVIEW.md',
              'reports/l1_coordination_20261016/C008_RESULT.md','reports/retention_parent_20261016/RESULT_RECOMPUTATION.json',
              'runs/cohort_completion_20261016/EVALUATION_RESULT.json','runs/cohort_completion_20261016/CORRECTIVE_GATE.json']:
        pin(n)
    correction_key='correction';_,pool=common.episode_unit(prior.RUN,'feature_pool',correction_key)
    if len(pool['z'])!=1005 or len(np.unique(pool['groups']))!=12:raise ValueError('reuse exact C007 twelve-root features')
    for p in prior.unit_files(prior.RUN,'feature_pool',correction_key):pin(p)
    diagonal={}
    for model in old['models']:
        folder=prior.RUN/'training'/model;r=common.read_json(folder/'RESULT.json')
        models.endpoint(folder,r['endpoint_sha256'],3800);diagonal[model]=r
        for p in (folder/'RESULT.json',folder/'CHECKPOINT.json',folder/common.read_json(folder/'CHECKPOINT.json')['current']['file']):pin(p)
    for spec in old['initial'].values():
        for p in (spec['checkpoint'],spec['run']+'/CHECKPOINT.json'):pin(p)
        models.endpoint(ROOT/spec['run'],spec['sha256'],3600)
    c=dict(schema='C009-supplement-stream-swap-v1',status='PREPARED',execution_enabled=False,
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',run=RUN.relative_to(ROOT).as_posix(),
        models=old['models'],initial=old['initial'],historical_training=old['historical_training'],ordinary_replay=old['ordinary_replay'],
        diagonal=diagonal,retention=old['retention'],retention_state=old['retention_state'],camera_health=old['camera_health'],
        caps=CAPS,phase_caps=PHASE_CAPS,phase_seconds=PHASE_SECONDS,seconds_cap=1200,
        optimizer_attempts_per_model=200,updates_per_model=200,initial_optimizer_steps=3600,final_optimizer_steps=3800,
        alternate_supplement_seeds={'6101':506102,'6102':506101},original_contexts=384,supplementary_contexts=96,
        primary_estimand=review['primary_estimand'],adjudication=review['adjudication'],decision_rules=review['decision_rules'],
        storage=deepcopy(old['storage']),storage_planning=dict(estimated_required_free_bytes=1280*1024**2),
        logical_storage_cap_bytes=512*1024**2,restore_array_cap=prior.RESTORE_ARRAY_CAP,
        inputs=inputs,native_resources=old['native_resources'],teacher_resources=old['teacher_resources'],
        scope='Four prespecified off-diagonal endpoints on one known sentinel. No new roots/home/data/teacher/features. No population or full-randomness claim.')
    names=set(old['sources'])|{'research/supplement_schedule.py','research/retention_parent.py','tests/test_supplement_schedule.py','operations/supplement_schedule/entry.ps1'}
    names.update(a+LABEL+b+'.bat' for a,b in [('发车',''),('暂停',''),('恢复',''),('监控',''),('查看','状态'),('检查','准备')])
    c['sources']={n:common.sha256_file(ROOT/n) for n in sorted(names)}
    c['digest']=config.digest(c);common.write_json(PREPARED,c)
    for n,h in c['sources'].items():
        p=PLAN/'source_snapshot'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/n).read_bytes())
        if common.sha256_file(p)!=h:raise ValueError('source snapshot drift')
    common.write_json(PLAN/'source_snapshot/MANIFEST.json',dict(contract_digest=c['digest'],sources=c['sources']))
    return c

def validate(c,execution=False):
    if c['digest']!=config.digest({k:v for k,v in c.items() if k!='digest'}):raise ValueError('C009 digest drift')
    fixed=dict(schema='C009-supplement-stream-swap-v1',caps=CAPS,phase_caps=PHASE_CAPS,phase_seconds=PHASE_SECONDS,seconds_cap=1200,
        updates_per_model=200,optimizer_attempts_per_model=200,initial_optimizer_steps=3600,final_optimizer_steps=3800,
        original_contexts=384,supplementary_contexts=96,alternate_supplement_seeds={'6101':506102,'6102':506101},
        models=['control_6101','candidate_6101','candidate_6102','control_6102'],logical_storage_cap_bytes=512*1024**2,
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',run=RUN.relative_to(ROOT).as_posix())
    if any(c.get(n)!=v for n,v in fixed.items()):raise ValueError('fixed C009 scope drift')
    for n,h in {**c['inputs'],**c['sources'],**c['native_resources'],**c['teacher_resources']}.items():
        if common.sha256_file(ROOT/n)!=h:raise ValueError('C009 input/source/resource changed: '+n)
    if execution and (not c['execution_enabled'] or c['status']!='FROZEN_EXECUTION_ENABLED'):raise ValueError('C009 disabled')
    return c

class Ledger(parent.Ledger):pass

def train_all(c,ledger,*,candidate_pool=None,compose_fn=None):
    complete={}
    for model in c['models']:
        folder=ledger.run/'training'/model
        if (folder/'RESULT.json').exists():
            r=common.read_json(folder/'RESULT.json');models.endpoint(folder,r['endpoint_sha256'],3800)
            if r['contract_digest']!=c['digest']:raise ValueError('foreign C009 endpoint')
            complete[model]=r
    if len(complete)==len(c['models']):return complete
    import torch
    ledger.phase('training');cfg=c['historical_training'];torch.set_num_threads(4)
    if not torch.cuda.is_available() or 'RTX 5060' not in torch.cuda.get_device_name(0):raise ValueError('required CUDA absent')
    torch.cuda.set_device(0);dense=base.load_pool(cfg['dense_cache'],'train')
    z=torch.as_tensor(dense['z'],device='cuda:0');y=torch.as_tensor(dense['labels'],device='cuda:0')
    def tensors(p):return {k:torch.as_tensor(v,device='cuda:0') if k in ('z','labels','masks') else v for k,v in p.items()}
    old=tensors(feature_pool(cfg['old_features']));angular=tensors(feature_pool(cfg['angular_features']));coupled=tensors(feature_pool(cfg['coupled_features']))
    corrective=tensors(candidate_pool if candidate_pool is not None else common.episode_unit(prior.RUN,'feature_pool','correction')[1])
    ordinary=dict(z=z.reshape(-1,266),labels=y.reshape(-1,6,2),masks=torch.ones_like(y.reshape(-1,6,2)),groups=training.ordinary_groups(c))
    if len(ordinary['groups'])!=len(ordinary['z']):raise ValueError('ordinary root order differs')
    for model in c['models']:
        if model in complete:continue
        ledger.state['active_training_model']=model;ledger.save()
        folder=ledger.run/'training'/model;seed=int(model.split('_')[1]);base.seed_all(seed,torch);ledger.boundary()
        head=bridge.build_head(266,{'head':cfg['head']}).to('cuda:0')
        opt=torch.optim.AdamW(head.parameters(),lr=cfg['train']['lr'],weight_decay=cfg['train']['weight_decay'])
        rng=SwappedSamplers(seed);source,pointer=models.endpoint(ROOT/c['initial'][str(seed)]['run'],c['initial'][str(seed)]['sha256'],3600)
        initialize(source,head,opt,rng,torch)
        if state_digest(four_state(rng))!=state_digest(source['sampler_rng']):raise ValueError('inherited four streams drift')
        global_rng=dict(python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
        if state_digest(global_rng)!=state_digest({n:source[n] for n in global_rng}):raise ValueError('initial global RNG differs from parent')
        init=dict(contract_digest=c['digest'],model=model,source_checkpoint_sha256=c['initial'][str(seed)]['sha256'],
            head_sha256=state_digest(head.state_dict()),optimizer_sha256=state_digest(opt.state_dict()),
            global_rng_sha256=state_digest(global_rng),original_four_stream_sha256=state_digest(four_state(rng)),
            supplement_initial_sha256=state_digest(rng.state['supplement']),supplement_rng_seed=c['alternate_supplement_seeds'][str(seed)])
        if init['head_sha256']!=state_digest(source['head']) or init['optimizer_sha256']!=state_digest(source['optimizer']):raise ValueError('parent head/optimizer initialization differs')
        if (folder/'INITIALIZATION.json').exists() and common.read_json(folder/'INITIALIZATION.json')!=init:raise ValueError('initial identity changed across resume')
        common.write_json(folder/'INITIALIZATION.json',init)
        identity=c['digest']+'|'+model;step=0;loss=None
        if (folder/'CHECKPOINT.json').exists():
            saved,_=base.load_checkpoint(folder);step=base.restore(saved,head,opt,rng,identity,torch)
        if ledger.state['model_attempts'][model]!=step or optimizer_steps(opt.state_dict())!=3600+step:
            raise ValueError('unknown/uncommitted optimizer work; do not repeat updates')
        pool=corrective if model.startswith('candidate_') else ordinary
        try:
            head.train()
            while step<200:
                ledger.update(model);bz,by,bm=(compose_fn or training.compose)(z,y,old,angular,coupled,pool,rng,cfg)
                opt.zero_grad(set_to_none=True);loss=_masked_smooth_l1(head(bz),by,bm,cfg['train']['beta'])
                if not torch.isfinite(loss):raise ValueError('nonfinite loss')
                loss.backward();opt.step();step+=1
                if step%25==0:base.save_checkpoint(folder,head,opt,step,rng,identity,ledger)
                progress(ledger.run,'C009 supplementary stream swap',model=model,updates=step,updates_planned=200,loss=float(loss.item()))
                ledger.boundary()
        except (Paused,Exhausted,storage.StorageLow):
            base.save_checkpoint(folder,head,opt,step,rng,identity,ledger);raise
        saved,pointer=base.load_checkpoint(folder)
        baseline,_=base.load_checkpoint(prior.RUN/'training'/model)
        original_four={n:baseline['sampler_rng'][n] for n in FOUR}
        if saved['step']!=200 or optimizer_steps(saved['optimizer'])!=3800 or state_digest(four_state(rng))!=state_digest(original_four):
            raise ValueError('endpoint or original four-stream sequence changed')
        if rng.supplement_cursor!=19200:raise ValueError('fixed supplementary exposure changed')
        r=dict(status='COMPLETE',contract_digest=c['digest'],model=model,seed=seed,updates=200,
            source_checkpoint_sha256=c['initial'][str(seed)]['sha256'],endpoint_sha256=pointer['sha256'],endpoint_optimizer_steps=3800,
            original_four_stream_sha256=state_digest(original_four),supplementary_rng_seed=c['alternate_supplement_seeds'][str(seed)],
            supplementary_draws=19200,sampler_sha256=state_digest(saved['sampler_rng']),original_four_streams_match_diagonal=True,
            initialization=init,final_global_rng_sha256=state_digest({n:saved[n] for n in ('python_rng','numpy_rng','torch_rng','cuda_rng')}),
            final_loss=float(loss.item()) if loss is not None else None)
        common.write_json(folder/'RESULT.json',r);complete[model]=r;del head,opt;torch.cuda.empty_cache()
    return complete

def measure(c,ledger,endpoints):
    ledger.phase('retention');packet=evaluation.retained_packet(c);rows={}
    for model in c['models']:
        spec=dict(key='retention|'+model+'|20292018',phase='retention',model=model,root_seed=20292018,start_step=870,limit=1000,
            endpoint_sha256=endpoints[model]['endpoint_sha256'],initial_state_sha256=c['retention_state']['initial_state_sha256'])
        done=common.episode_unit(ledger.run,'rollouts',spec['key'])
        if done:data.validate_rollout(c,spec,*done);rows[model]=done[0];continue
        backend=student=None
        try:
            ledger.boundary();ledger.reserve(backends=1);backend,gpu=make_backend();common.write_json(ledger.run/('GPU_'+model+'.json'),gpu)
            def get_student():
                nonlocal student
                if student is None:student=models.FixedStudent(c,ledger.run/'training'/model,spec['endpoint_sha256'],3800,ledger)
                return student
            row,_=rollouts.run(c,ledger,spec,packet,backend,get_student,restore_callback=prior.restorer(c,ledger,native_entry.restore));rows[model]=row
        finally:
            if student is not None:student.close()
            if backend is not None:release(backend)
    return rows

def audit(c,ledger,rows):
    if set(rows)!=set(c['models']):raise ValueError('all four terminal outcomes required')
    counts={}
    for stage in ('rollouts','roll_chunks','queries','restore_observations'):
        files=list((RUN/'units'/stage).glob('*.json'));counts[stage]=len(files)
        for p in files:
            r=common.read_json(p)
            if common.sha256_file(p.with_suffix('.npz'))!=r['arrays_sha256']:raise ValueError('saved unit checksum differs')
            if stage=='restore_observations' and r['row']['actual_input_sha256']!=r['row']['expected_input_sha256']:raise ValueError('actual restore differs')
    packet=evaluation.retained_packet(c)
    for model,r in rows.items():
        chunks,a=data.joined(RUN,r['case_key'],c);done=common.episode_unit(RUN,'rollouts',r['case_key'])
        spec=dict(key=r['case_key'],start_step=870,limit=1000,endpoint_sha256=r['endpoint_sha256'])
        data.validate_rollout(c,spec,*done)
        if not np.array_equal(a['integration'][0],packet['integration']):raise ValueError('initial native differs')
    if any(ledger.state[n] for n in ('pending_live','pending_forward','pending_external','pending_restore_observation','unknown_restore_observations')):raise ValueError('unknown work remains')
    return dict(status='PASS_ALL_FOUR_SAVED_UNITS',counts=counts)

def execute(c):
    validate(c,True)
    if control.read(RUN/'MANIFEST.json')!=dict(task=TASK,contract_digest=c['digest']):raise ValueError('exact dispatched C009 required')
    if (RUN/'RESULT.json').exists() or control.read(RUN/'PIPELINE_STATE.json').get('status') in ('COMPLETE','FAILED_TECHNICAL','BUDGET_EXHAUSTED'):raise ValueError('closed C009 retained')
    with common.worker_session(RUN,stage=TASK,device='cuda:0'):
        codec.anchor(RUN,c,force=True);ledger=Ledger(RUN,c)
        try:
            data.reconcile_live_index(ledger);ledger.reconcile()
            if ledger.state['pending_restore_observation'] or ledger.state['unknown_restore_observations']:raise prior.UnknownObservation('unknown restore cannot replay')
            ledger.boundary();state(RUN,'RUNNING',c);endpoints=train_all(c,ledger);rows=measure(c,ledger,endpoints)
            validate(c,True);ledger.boundary();saved=audit(c,ledger,rows);ledger.close();common.write_json(RUN/'SAVED_AUDIT.json',saved)
            common.write_json(RUN/'RESULT.json',dict(status='COMPLETE',contract_digest=c['digest'],training=endpoints,rows=rows,budget=ledger.state,
                independent_confirmation=False,method_validity_established=False,reading='ALL_FOUR_COMPLETE_PENDING_INDEPENDENT_COMPARISON'))
            state(RUN,'COMPLETE',c)
        except (Paused,Exhausted,storage.StorageLow) as exc:
            status='BUDGET_EXHAUSTED' if isinstance(exc,Exhausted) else 'PAUSED';state(RUN,status,c,reason=str(exc))
            common.write_json(RUN/('BUDGET_EXHAUSTED.json' if status=='BUDGET_EXHAUSTED' else 'PAUSE_REQUEST.json'),dict(reason=str(exc)))
        except BaseException as exc:
            prior.record_failure(RUN,c,ledger.state.get('active_rollout') or 'worker',exc,'C009 technical closure');state(RUN,'FAILED_TECHNICAL',c,reason=str(exc));raise
        finally:
            if ledger.state['session_open']:ledger.close()

def snapshot():
    b=control.read(RUN/'budget_ledger.json');s=control.read(RUN/'PIPELINE_STATE.json');h=control.read(RUN/'heartbeat.json')
    return '\n'.join([LABEL+' — Q closes observation only',str(RUN),
        f"Status: {s.get('status','NOT_LAUNCHED')} | owner: {common.owner_alive(RUN)} | phase: {b.get('phase','--')} | model: {h.get('model','--')} | step/update: {h.get('episode_step',h.get('updates','--'))}",
        f"Activity: {b.get('spent_seconds',0):.2f}/1200s | actual live: {b.get('actual_live_controls',0)}",
        *[f"{n}: {b.get('used',{}).get(n,0)}/{v}" for n,v in CAPS.items()],'Reason: '+str(s.get('reason','--'))])

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','freeze','check','launch','resume','pause','worker','status','monitor']);p.add_argument('--once',action='store_true');a=p.parse_args(argv)
    if a.action=='prepare':print(prepare()['digest']);return
    if a.action in ('status','monitor'):
        if a.action=='status':print(snapshot())
        else:
            from research.p1_closeout import monitor
            monitor.snapshot=lambda _:snapshot();monitor.main(['--run',str(RUN)]+(['--once'] if a.once else []))
        return
    if a.action=='freeze':
        if FROZEN.exists():raise ValueError('frozen C009 retained')
        c=validate(common.read_json(PREPARED));c.update(status='FROZEN_EXECUTION_ENABLED',execution_enabled=True)
        c['digest']=config.digest({k:v for k,v in c.items() if k!='digest'});validate(c,True);common.write_json(FROZEN,c);print(c['digest']);return
    c=validate(common.read_json(FROZEN if FROZEN.exists() else PREPARED),a.action!='check')
    if a.action=='check':print(json.dumps(dict(status='PASS_STATIC_C009',digest=c['digest'])));return
    if a.action=='worker':execute(c);return
    if a.action=='pause':
        if not (RUN/'MANIFEST.json').exists() or (RUN/'RESULT.json').exists():raise ValueError('no unfinished C009')
        print(json.dumps(cycle_control.request_pause(RUN,note='manual C009 pause')));return
    print(json.dumps(control.dispatch(c,a.action,RUN,validator=validate,module='research.supplement_schedule',task=TASK)))
if __name__=='__main__':main()
