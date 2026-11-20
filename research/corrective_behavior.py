"""C011: 24 frozen-model continuations on the complete original B training cohort."""
from pathlib import Path
from copy import deepcopy
import argparse,json,os
import numpy as np
from research.skill_recovery import common,cycle_control
from research.multiroot_correction import config,data,models,rollouts,codec,storage,control
from research.multiroot_correction.runtime import Ledger as BaseLedger,Paused,Exhausted,state
from research import cohort_completion as original,retention_parent as parent,retention_replay as prior
from research.control_induced_transfer import native_entry
from research.synchronized_visual_capture.worker import make_backend,release

ROOT=common.ROOT;PLAN=ROOT/'plans/20261016_corrective_behavior';RUN=ROOT/'runs/corrective_behavior_20261016'
PREPARED=PLAN/'CONTRACT_PREPARED.json';FROZEN=PLAN/'CONTRACT_FROZEN.json'
TASK='C011-frozen-corrective-behavior';LABEL='冻结B队列纠正行为评测'
REVIEW='webhelp/chatgpt_review/c011_corrective_behavior_review_20261016_v1'
CAPS=dict(live_controls=22272,live_substeps=1113600,student_calls=3720,backends=30,encoder_loads=5,native_restores=25,
    rendered_pairs=22297,resets=0,optimizer_attempts=0,conditioning_windows=0)

def packet(c,case):
    old=common.read_json(original.FROZEN)
    return original.entry_packet(old,case)

def prepare():
    if PREPARED.exists() or FROZEN.exists():raise ValueError('retain C011 identity')
    old=common.read_json(prior.FROZEN);review=common.read_json(PLAN/'CONTRACT_REVIEW.json');c=deepcopy(old);c.pop('digest')
    inputs=dict(old['inputs']);inputs.update(review['inputs'])
    def pin(p):
        p=Path(p);p=p if p.is_absolute() else ROOT/p;inputs[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for p in (original.FROZEN,prior.FROZEN,PLAN/'PROTOCOL.md',PLAN/'CONTRACT_REVIEW.json',ROOT/REVIEW/'response.md',ROOT/REVIEW/'LOCAL_REVIEW.md'):pin(p)
    for p in ('PREFLIGHT.json','PROXY_BY_ROOT.csv','ACCOUNTING_BENCHMARK.json'):pin(ROOT/'reports/corrective_behavior_20261016'/p)
    cases=deepcopy(review['cases']);cohort=common.read_json(original.FROZEN)
    for item in cases:
        r,a=original.old_unit(cohort,'sources',item['key']);p=original.entry_packet(cohort,item)
        if r['root_seed']!=item['root_seed'] or p['current_step']!=72 or ((a['dxy'][72]<=.015) and (a['yaw_error_deg'][72]<=5)):
            raise ValueError('fixed nonterminal72entry differs')
        item.update(initial_state_sha256=r['initial_state_sha256'],input_sha256=p['input_sha256'],native_data_sha256=p['native_data_sha256'])
    endpoints={}
    for model in review['models']:
        folder=ROOT/model['folder'];saved,pointer=models.endpoint(folder,model['sha256'],model['optimizer_steps'])
        endpoints[model['id']]=model
        for p in (folder/'CHECKPOINT.json',folder/pointer['file']):pin(p)
    for p in (prior.RUN/'units/proxies').glob('*'):pin(p)
    c.update(schema='C011-frozen-B-behavior-v1',status='PREPARED',execution_enabled=False,run=RUN.relative_to(ROOT).as_posix(),
        models=list(endpoints),endpoints=endpoints,cases=cases,primary_estimand='All24root-wise d/yaw/g and first joint completion, paired frozen-model contrasts; no learned/generalization claim.',
        caps=CAPS,phase_caps=dict(evaluation=CAPS),phase_seconds=dict(evaluation=3600),seconds_cap=3600,
        start_step=72,limit=1000,success_distance=.015,success_yaw=5.,logical_storage_cap_bytes=2*1024**3,
        storage_planning=dict(estimated_required_free_bytes=2816*1024**2),pairwise_comparisons=review['pairwise_comparisons'],
        decision_rules=review['decisions'],inputs=inputs,
        scope='All6previously opened teacher-qualified B training cuts,4already frozen heads. No train/root/home/teacher/features. No student-learned or independent method claim.')
    names=set(old['sources'])|{'research/corrective_behavior.py','tests/test_corrective_behavior.py','operations/corrective_behavior/entry.ps1'}
    names.update(a+LABEL+b+'.bat' for a,b in [('发车',''),('暂停',''),('恢复',''),('监控',''),('查看','状态'),('检查','准备')])
    c['sources']={n:common.sha256_file(ROOT/n) for n in sorted(names)};c['digest']=config.digest(c);common.write_json(PREPARED,c)
    for n,h in c['sources'].items():
        p=PLAN/'source_snapshot'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/n).read_bytes())
        if common.sha256_file(p)!=h:raise ValueError('snapshot drift')
    common.write_json(PLAN/'source_snapshot/MANIFEST.json',dict(contract_digest=c['digest'],sources=c['sources']));return c

def validate(c,execution=False):
    if c['digest']!=config.digest({k:v for k,v in c.items() if k!='digest'}):raise ValueError('C011 digest drift')
    fixed=dict(schema='C011-frozen-B-behavior-v1',run=RUN.relative_to(ROOT).as_posix(),caps=CAPS,phase_caps=dict(evaluation=CAPS),
        phase_seconds=dict(evaluation=3600),seconds_cap=3600,start_step=72,limit=1000,success_distance=.015,success_yaw=5.,
        logical_storage_cap_bytes=2*1024**3,models=['parent_6102','c009_corrective_6102','dose_control_6102','parent_replay_6102'],
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016')
    if any(c.get(k)!=v for k,v in fixed.items()) or [x['root_seed'] for x in c['cases']]!=list(range(2306101612,2306101618)):
        raise ValueError('C011 frozen scope changed')
    for n,h in {**c['inputs'],**c['sources'],**c['native_resources'],**c['teacher_resources']}.items():
        if common.sha256_file(ROOT/n)!=h:raise ValueError('C011 input/source/resource drift: '+n)
    if execution and (not c['execution_enabled'] or c['status']!='FROZEN_EXECUTION_ENABLED'):raise ValueError('C011 disabled')
    return c

class Ledger(parent.Ledger):
    def __init__(self,run,c,**kw):
        super().__init__(run,c,**kw)
        if self.state['phase']=='retention':self.state['phase']='evaluation';self.save()
    def boundary(self):
        BaseLedger.boundary(self)
        if logical_bytes(self.run)+self.c['storage']['safe_unit_write_bytes']>self.c['logical_storage_cap_bytes']:
            raise storage.StorageLow('C011 finite logical storage ceiling; no new work')

def logical_bytes(run):
    """Exact Windows directory accounting without repeated Path stat syscalls."""
    stack=[str(run)];total=0
    while stack:
        with os.scandir(stack.pop()) as entries:
            for entry in entries:
                info=entry.stat(follow_symlinks=False)
                if entry.is_symlink() or getattr(info,'st_file_attributes',0)&0x400:raise ValueError('external/reparse run entry rejected')
                if entry.is_dir(follow_symlinks=False):stack.append(entry.path)
                elif entry.is_file(follow_symlinks=False):total+=info.st_size
    return total

def case(c,model,item):
    return dict(key='evaluation|'+model+'|'+str(item['root_seed']),phase='evaluation',model=model,root_seed=item['root_seed'],
        start_step=72,limit=1000,endpoint_sha256=c['endpoints'][model]['sha256'],initial_state_sha256=item['initial_state_sha256'])

def measure(c,ledger,backend_factory=make_backend,student_factory=models.FixedStudent,release_backend=release,packet_loader=packet):
    rows={}
    for index,model in enumerate(c['models']):
        student=None;values=[]
        try:
            def get_student():
                nonlocal student
                if student is None:
                    ep=c['endpoints'][model];student=student_factory(c,ROOT/ep['folder'],ep['sha256'],ep['optimizer_steps'],ledger)
                return student
            for item in (c['cases'] if index%2==0 else list(reversed(c['cases']))):
                spec=case(c,model,item);done=common.episode_unit(ledger.run,'rollouts',spec['key'])
                if done:data.validate_rollout(c,spec,*done);values.append(done[0]);continue
                backend=None
                try:
                    ledger.boundary();ledger.reserve(backends=1);backend,gpu=backend_factory()
                    common.write_json(ledger.run/'gpu'/(model+'_'+str(item['root_seed'])+'.json'),gpu)
                    initial=packet_loader(c,item)
                    if initial['input_sha256']!=item['input_sha256'] or initial['native_data_sha256']!=item['native_data_sha256']:raise ValueError('source entry changed')
                    row,_=rollouts.run(c,ledger,spec,initial,backend,get_student,restore_callback=original.restorer(c,ledger,native_entry.restore))
                    values.append(row)
                finally:
                    if backend is not None:release_backend(backend)
            rows[model]=values
        finally:
            if student is not None:student.close()
    return rows

def audit(c,ledger,rows):
    if set(rows)!=set(c['models']) or any(len(v)!=6 for v in rows.values()):raise ValueError('complete24outcomes required')
    counts={}
    for stage in ('rollouts','roll_chunks','queries','restore_observations'):
        paths=list((RUN/'units'/stage).glob('*.json'));counts[stage]=len(paths)
        for p in paths:
            r=common.read_json(p)
            if common.sha256_file(p.with_suffix('.npz'))!=r['arrays_sha256']:raise ValueError('saved unit checksum differs')
            if stage=='restore_observations' and r['row']['actual_input_sha256']!=r['row']['expected_input_sha256']:raise ValueError('strict restore differed')
    for model,values in rows.items():
        if {r['root_seed'] for r in values}!={v['root_seed'] for v in c['cases']}:raise ValueError('missing/duplicate root')
        for item in c['cases']:
            spec=case(c,model,item);unit=common.episode_unit(RUN,'rollouts',spec['key']);data.validate_rollout(c,spec,*unit)
            _,a=data.joined(RUN,spec['key'],c)
            if not np.array_equal(a['integration'][0],packet(c,item)['integration']):raise ValueError('source native mismatch')
    if any(ledger.state[n] for n in ('pending_live','pending_forward','pending_external','pending_restore_observation','unknown_restore_observations')):raise ValueError('unknown work remains')
    return dict(status='PASS_COMPLETE24_SAVED_FROZEN_BEHAVIOR',counts=counts)

def execute(c):
    validate(c,True)
    if control.read(RUN/'MANIFEST.json')!=dict(task=TASK,contract_digest=c['digest']):raise ValueError('exact C011 dispatch required')
    if (RUN/'RESULT.json').exists() or control.read(RUN/'PIPELINE_STATE.json').get('status') in ('COMPLETE','FAILED_TECHNICAL','BUDGET_EXHAUSTED'):raise ValueError('closed C011 retained')
    with common.worker_session(RUN,stage=TASK,device='cuda:0'):
        codec.anchor(RUN,c,force=True);ledger=Ledger(RUN,c)
        try:
            data.reconcile_live_index(ledger);ledger.reconcile()
            if ledger.state['pending_restore_observation'] or ledger.state['unknown_restore_observations']:raise original.UnknownObservation('unknown restore cannot replay')
            ledger.boundary();state(RUN,'RUNNING',c);rows=measure(c,ledger);validate(c,True);ledger.boundary();saved=audit(c,ledger,rows);ledger.close()
            common.write_json(RUN/'SAVED_AUDIT.json',saved);common.write_json(RUN/'RESULT.json',dict(status='COMPLETE',contract_digest=c['digest'],rows=rows,budget=ledger.state,
                new_training_updates=0,new_roots=0,new_teacher_queries=0,independent_confirmation=False,method_validity_established=False));state(RUN,'COMPLETE',c)
        except (Paused,Exhausted,storage.StorageLow) as exc:
            status='BUDGET_EXHAUSTED' if isinstance(exc,Exhausted) else 'PAUSED';state(RUN,status,c,reason=str(exc))
            common.write_json(RUN/('BUDGET_EXHAUSTED.json' if status=='BUDGET_EXHAUSTED' else 'PAUSE_REQUEST.json'),dict(reason=str(exc)))
        except BaseException as exc:
            original.record_failure(RUN,c,ledger.state.get('active_rollout') or 'worker',exc,'C011 technical closure');state(RUN,'FAILED_TECHNICAL',c,reason=str(exc));raise
        finally:
            if ledger.state['session_open']:ledger.close()

def snapshot():
    b=control.read(RUN/'budget_ledger.json');s=control.read(RUN/'PIPELINE_STATE.json');h=control.read(RUN/'heartbeat.json')
    return '\n'.join([LABEL+' — Q closes observation only',str(RUN),
        f"Status: {s.get('status','NOT_LAUNCHED')} | owner: {common.owner_alive(RUN)} | case: {h.get('case_key','--')} | step: {h.get('episode_step','--')}",
        f"Activity: {b.get('spent_seconds',0):.2f}/3600s | actual live: {b.get('actual_live_controls',0)}",*[f"{n}: {b.get('used',{}).get(n,0)}/{v}" for n,v in CAPS.items()],'Reason: '+str(s.get('reason','--'))])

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
        if FROZEN.exists():raise ValueError('frozen C011 retained')
        c=validate(common.read_json(PREPARED));c.update(status='FROZEN_EXECUTION_ENABLED',execution_enabled=True);c['digest']=config.digest({k:v for k,v in c.items() if k!='digest'});validate(c,True);common.write_json(FROZEN,c);print(c['digest']);return
    c=validate(common.read_json(FROZEN if FROZEN.exists() else PREPARED),a.action!='check')
    if a.action=='check':print(json.dumps(dict(status='PASS_STATIC_C011',digest=c['digest'])));return
    if a.action=='worker':execute(c);return
    if a.action=='pause':
        if not (RUN/'MANIFEST.json').exists() or (RUN/'RESULT.json').exists():raise ValueError('no unfinished C011')
        print(json.dumps(cycle_control.request_pause(RUN,note='manual C011 pause')));return
    print(json.dumps(control.dispatch(c,a.action,RUN,validator=validate,module='research.corrective_behavior',task=TASK)))
if __name__=='__main__':main()
