"""C008: two untouched parents on the exact closed C007 native sentinel."""
from pathlib import Path
from copy import deepcopy
import argparse,json
import numpy as np
from research.skill_recovery import common,cycle_control
from research.multiroot_correction import config,data,models,rollouts,evaluation,codec,storage,control
from research.multiroot_correction.runtime import Ledger as BaseLedger,Paused,Exhausted,state
from research import cohort_completion as previous
from research.control_induced_transfer import native_entry
from research.synchronized_visual_capture.worker import make_backend,release

ROOT=common.ROOT;PLAN=ROOT/'plans/20261016_retention_parent';RUN=ROOT/'runs/retention_parent_20261016'
FROZEN=PLAN/'CONTRACT_FROZEN.json';PREPARED=PLAN/'CONTRACT_PREPARED.json'
TASK='C008-retention-parent';LABEL='父端点保持能力诊断'
DECISION='plans/20260922_long_term_generalization/coordination/C008_RETENTION_PARENT_DECISION_v1.md'
REVIEW='webhelp/chatgpt_review/c008_parent_counterfactual_review_20261016_v1'
CAPS=dict(live_controls=260,live_substeps=13000,student_calls=44,rendered_pairs=264,
          backends=8,encoder_loads=4,native_restores=4,resets=0,optimizer_attempts=0)
MAX_STORAGE=1024**3

def prepare():
    if PREPARED.exists() or FROZEN.exists():raise ValueError('retain C008 identity')
    old=common.read_json(ROOT/'plans/20261016_cohort_completion/CONTRACT_FROZEN.json')
    if common.read_json(previous.RUN/'RESULT.json')['status']!='COMPLETE':raise ValueError('C007 must stay closed')
    reuse=common.read_json(ROOT/'reports/retention_parent_20261016/REUSE_AUDIT.json')
    if reuse['missing_parent_arms']!=[6101,6102]:raise ValueError('only missing parent arms')
    inputs={}
    def pin(p):
        p=Path(p);p=p if p.is_absolute() else ROOT/p
        inputs[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for n in [DECISION,'plans/20261016_cohort_completion/CONTRACT_FROZEN.json',
              'runs/cohort_completion_20261016/EVALUATION_RESULT.json',
              'reports/l1_coordination_20261016/C007_RESULT.md','reports/retention_parent_20261016/REUSE_AUDIT.json',
              'reports/retention_parent_20261016/REVIEW_BRIEF.md',REVIEW+'/response.md',REVIEW+'/LOCAL_REVIEW.md']:
        pin(n)
    endpoints={}
    for seed in (6101,6102):
        spec=old['initial'][str(seed)];model='parent_'+str(seed);folder=ROOT/spec['run']
        models.endpoint(folder,spec['sha256'],3600)
        for n in (spec['checkpoint'],spec['run']+'/CHECKPOINT.json',spec['run']+'/RESULT.json'):pin(n)
        endpoints[model]=dict(folder=spec['run'],sha256=spec['sha256'],seed=seed)
    for suffix in ('.json','.npz'):pin(old['retention'][suffix]['path'])
    pin(old['historical_training']['action_stats'])
    c=dict(schema='C008-exact-native-parent-v1',status='PREPARED',execution_enabled=False,
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',run=RUN.relative_to(ROOT).as_posix(),
        models=list(endpoints),endpoints=endpoints,retention=old['retention'],retention_state=old['retention_state'],
        historical_training=old['historical_training'],camera_health=old['camera_health'],
        caps=CAPS,phase_caps=dict(retention=CAPS),phase_seconds=dict(retention=600),seconds_cap=600,
        start_step=870,limit=1000,optimizer_steps=3600,success_distance=.015,success_yaw=5.,substeps_per_control=50,
        restore_array_cap=previous.RESTORE_ARRAY_CAP,storage=deepcopy(old['storage']),
        storage_planning=dict(estimated_required_free_bytes=MAX_STORAGE+768*1024**2),
        logical_storage_cap_bytes=MAX_STORAGE,inputs=inputs,
        native_resources=old['native_resources'],teacher_resources=old['teacher_resources'],
        scientific_results_cap=2,scope='One already opened native sentinel, two optimizer parents; no broad retention/generalization/novelty.',
        interpretation='Per seed compare exact-native parent with existing C007 control/candidate. Do not pool seeds as independent physical states.',
        resume='At most four strict restores and four world/encoder pairs in total. Only durable H6 boundaries. Unknown uncommitted work closes technically, never replayed.')
    names=set(old['sources'])|{'research/retention_parent.py','tests/test_retention_parent.py','operations/retention_parent/entry.ps1'}
    names.update(a+LABEL+b+'.bat' for a,b in [('发车',''),('暂停',''),('恢复',''),('监控',''),('查看','状态'),('检查','准备')])
    c['sources']={n:common.sha256_file(ROOT/n) for n in sorted(names)}
    c['digest']=config.digest(c);common.write_json(PREPARED,c)
    for n,h in c['sources'].items():
        p=PLAN/'source_snapshot'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/n).read_bytes())
        if common.sha256_file(p)!=h:raise ValueError('source snapshot changed')
    common.write_json(PLAN/'source_snapshot/MANIFEST.json',dict(contract_digest=c['digest'],sources=c['sources']))
    return c

def validate(c,execution=False):
    if c['digest']!=config.digest({k:v for k,v in c.items() if k!='digest'}):raise ValueError('C008 digest changed')
    fixed=dict(schema='C008-exact-native-parent-v1',caps=CAPS,phase_caps=dict(retention=CAPS),
        phase_seconds=dict(retention=600),seconds_cap=600,models=['parent_6101','parent_6102'],
        start_step=870,limit=1000,optimizer_steps=3600,success_distance=.015,success_yaw=5.,
        logical_storage_cap_bytes=MAX_STORAGE,scientific_results_cap=2,substeps_per_control=50,
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',run=RUN.relative_to(ROOT).as_posix())
    if any(c.get(k)!=v for k,v in fixed.items()):raise ValueError('bounded C008 scope changed')
    for n,h in {**c['inputs'],**c['sources'],**c['native_resources'],**c['teacher_resources']}.items():
        if common.sha256_file(ROOT/n)!=h:raise ValueError('C008 input/source/resource changed: '+n)
    if execution and (not c['execution_enabled'] or c['status']!='FROZEN_EXECUTION_ENABLED'):raise ValueError('C008 not frozen')
    return c

class Ledger(BaseLedger):
    def __init__(self,run,c,**kw):
        super().__init__(run,c,**kw)
        if self.state['phase']=='source':self.state['phase']='retention'
        self.state.setdefault('restore_observation_attempts',0)
        self.state.setdefault('pending_restore_observation',None)
        self.state.setdefault('unknown_restore_observations',[]);self.save()
    def boundary(self):
        super().boundary()
        used=sum(p.stat().st_size for p in self.run.rglob('*') if p.is_file())
        if used+self.c['storage']['safe_unit_write_bytes']>self.c['logical_storage_cap_bytes']:
            raise storage.StorageLow('C008 finite storage ceiling: no new work')

def case(c,model):
    return dict(key='retention|'+model+'|20292018',phase='retention',model=model,root_seed=20292018,
        start_step=870,limit=1000,endpoint_sha256=c['endpoints'][model]['sha256'],
        initial_state_sha256=c['retention_state']['initial_state_sha256'])

def measure(c,ledger,backend_factory=make_backend,student_factory=models.FixedStudent,release_backend=release):
    packet=evaluation.retained_packet(c);rows={}
    for model in c['models']:
        spec=case(c,model);done=common.episode_unit(ledger.run,'rollouts',spec['key'])
        if done:
            data.validate_rollout(c,spec,*done);rows[model]=done[0];continue
        backend=student=None
        try:
            ledger.boundary();ledger.reserve(backends=1);backend,gpu=backend_factory()
            common.write_json(ledger.run/('GPU_'+model+'.json'),gpu)
            def get_student():
                nonlocal student
                if student is None:
                    ep=c['endpoints'][model];student=student_factory(c,ROOT/ep['folder'],ep['sha256'],3600,ledger)
                return student
            row,_=rollouts.run(c,ledger,spec,packet,backend,get_student,
                restore_callback=previous.restorer(c,ledger,native_entry.restore))
            rows[model]=row
        finally:
            if student is not None:student.close()
            if backend is not None:release_backend(backend)
    return rows

def audit(c,ledger,rows):
    counts={}
    for stage in ('roll_chunks','queries','rollouts','restore_observations'):
        files=list((ledger.run/'units'/stage).glob('*.json'));counts[stage]=len(files)
        for p in files:
            r=common.read_json(p)
            if r['arrays_sha256']!=common.sha256_file(p.with_suffix('.npz')):raise ValueError('saved unit bytes changed')
    if counts['rollouts']!=2 or counts['queries']>44:raise ValueError('incomplete/overbudget parent comparison')
    packet=evaluation.retained_packet(c)
    for model in c['models']:
        spec=case(c,model);row,a=common.episode_unit(ledger.run,'rollouts',spec['key'])
        data.validate_rollout(c,spec,row,a);data.joined(ledger.run,spec['key'],c)
        if not np.array_equal(a['integration'][0],packet['integration']):raise ValueError('initial native mismatch')
    for p in (ledger.run/'units/restore_observations').glob('*.json'):
        r=common.read_json(p)['row']
        if r['actual_input_sha256']!=r['expected_input_sha256']:raise ValueError('strict restore mismatch')
    if any(ledger.state[n] is not None for n in ('pending_live','pending_forward','pending_external','pending_restore_observation')) or ledger.state['unknown_restore_observations']:
        raise ValueError('unknown work remains')
    return dict(status='PASS_COMPLETE_SAVED_PARENT_UNITS',counts=counts)

def execute(c):
    validate(c,True)
    if control.read(RUN/'MANIFEST.json')!=dict(task=TASK,contract_digest=c['digest']):raise ValueError('exact dispatched run required')
    if (RUN/'RESULT.json').exists() or control.read(RUN/'PIPELINE_STATE.json').get('status') in ('FAILED_TECHNICAL','BUDGET_EXHAUSTED','COMPLETE'):raise ValueError('closed C008 retained')
    with common.worker_session(RUN,stage=TASK,device='cuda:0'):
        codec.anchor(RUN,c,force=True);ledger=Ledger(RUN,c)
        try:
            data.reconcile_live_index(ledger);ledger.reconcile()
            if ledger.state['pending_restore_observation'] or ledger.state['unknown_restore_observations']:raise previous.UnknownObservation('unknown restore cannot replay')
            ledger.boundary();state(RUN,'RUNNING',c);rows=measure(c,ledger)
            validate(c,True);ledger.boundary();saved=audit(c,ledger,rows);ledger.close()
            common.write_json(RUN/'SAVED_AUDIT.json',saved)
            common.write_json(RUN/'RESULT.json',dict(status='COMPLETE',contract_digest=c['digest'],rows=rows,budget=ledger.state,
                new_training_updates=0,new_roots=0,independent_confirmation=False,method_validity_established=False))
            state(RUN,'COMPLETE',c)
        except (Paused,Exhausted,storage.StorageLow) as exc:
            status='BUDGET_EXHAUSTED' if isinstance(exc,Exhausted) else 'PAUSED';state(RUN,status,c,reason=str(exc))
            common.write_json(RUN/('BUDGET_EXHAUSTED.json' if status=='BUDGET_EXHAUSTED' else 'PAUSE_REQUEST.json'),dict(reason=str(exc)))
        except BaseException as exc:
            previous.record_failure(RUN,c,ledger.state.get('active_rollout') or 'worker',exc,'C008 technical closure')
            state(RUN,'FAILED_TECHNICAL',c,reason=str(exc));raise
        finally:
            if ledger.state['session_open']:ledger.close()

def snapshot():
    b=control.read(RUN/'budget_ledger.json');s=control.read(RUN/'PIPELINE_STATE.json');h=control.read(RUN/'heartbeat.json')
    return '\n'.join([LABEL+' — Q closes observation only',str(RUN),
        f"Status: {s.get('status','NOT_LAUNCHED')} | owner: {common.owner_alive(RUN)} | case: {h.get('case_key','--')} | step: {h.get('episode_step','--')}",
        f"Activity: {b.get('spent_seconds',0):.2f}/600s | actual controls: {b.get('actual_live_controls',0)}",
        *[f"{n}: {b.get('used',{}).get(n,0)}/{v}" for n,v in CAPS.items()], 'Reason: '+str(s.get('reason','--'))])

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
        if FROZEN.exists():raise ValueError('frozen C008 retained')
        c=validate(common.read_json(PREPARED));c.update(status='FROZEN_EXECUTION_ENABLED',execution_enabled=True)
        c['digest']=config.digest({k:v for k,v in c.items() if k!='digest'});validate(c,True);common.write_json(FROZEN,c);print(c['digest']);return
    c=validate(common.read_json(FROZEN if FROZEN.exists() else PREPARED),a.action!='check')
    if a.action=='check':print(json.dumps(dict(status='PASS_STATIC_C008',digest=c['digest'])));return
    if a.action=='worker':execute(c);return
    if a.action=='pause':
        if not (RUN/'MANIFEST.json').exists() or (RUN/'RESULT.json').exists():raise ValueError('no unfinished C008')
        print(json.dumps(cycle_control.request_pause(RUN,note='manual C008 pause')));return
    print(json.dumps(control.dispatch(c,a.action,RUN,validator=validate,module='research.retention_parent',task=TASK)))
if __name__=='__main__':main()
