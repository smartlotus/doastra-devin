"""Fixed final-head same-cut recovery and one known retention check."""
from copy import deepcopy
from pathlib import Path
import argparse,json,hashlib,subprocess,time
import numpy as np
from research.skill_recovery import common,cycle_control
from research.control_transfer_teacher.runtime import Ledger as BaseLedger,Paused,Exhausted,checkpoint,load_checkpoint
from research.control_induced_transfer import native_entry
from research.control_induced_transfer.runtime import prediction
from research.control_transfer_teacher.runner import TRACE
from research.teacher_state_effect import branch
from research.rotation_reference.runner import query_data,arrays_digest
from research.student636_points_run import Student
from research.synchronized_visual_capture.worker import make_backend,release
from research.p1_closeout.runtime import progress

ROOT=common.ROOT;PLAN=ROOT/'plans/20261016_partial_recovery_eval';RUN=ROOT/'runs/partial_recovery_eval_20261016'
FROZEN=PLAN/'CONTRACT_FROZEN.json'
FIT=ROOT/'runs/partial_recovery_fit_20261016'
MODELS=('control_6101','candidate_6101','candidate_6102','control_6102')
CAPS=dict(controls=6750,queries=984,restores=20,resets=1,backend_initializations=6,encoder_loads=4)


def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def prepare():
    if FROZEN.exists():raise ValueError('frozen identity retained')
    fit=common.read_json(ROOT/'plans/20261016_partial_recovery_fit/CONTRACT_FROZEN.json')
    if common.read_json(FIT/'RESULT.json')['reading']!='PAIRED_OFFLINE_FIT_SIGNAL':raise ValueError('offline signal required')
    old=common.read_json(ROOT/'plans/20261015_student636_targeted_correction/CONTRACT_FROZEN.json')
    inputs=dict(fit['inputs']);endpoints={}
    def pin(p):inputs[Path(p).relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for model in MODELS:
        folder=FIT/'training'/model;pointer=common.read_json(folder/'CHECKPOINT.json')['current']
        for n in ('CHECKPOINT.json','RESULT.json',pointer['file']):pin(folder/n)
        endpoints[model]=dict(run=folder.relative_to(ROOT).as_posix(),sha256=pointer['sha256'])
    for n in ('RESULT.json','budget_ledger.json'):pin(FIT/n)
    for n in ('RESULT_REPORT.md','INDEPENDENT_SAVED_AUDIT.json'):pin(ROOT/'reports/partial_recovery_fit_20261016'/n)
    retained=old['states'][2]
    for root,stage,key in ((retained['source_run'],retained['source_stage'],retained['source_key']),
                           (retained['bank_run'],'bank',retained['bank_key'])):
        stem=Path(root)/'units'/stage/hashlib.sha256(key.encode()).hexdigest()
        for suffix in ('.json','.npz'):pin(stem.with_suffix(suffix))
    capture=common.read_json(ROOT/'plans/20261016_synchronized_visual_capture/CONTRACT_FROZEN.json')
    cases=[dict(id='recovery_'+str(i),cut_step=x['cut_step'],entry_key=x['key'],kind='recovery') for i,x in enumerate(capture['cases'])]
    cases.append(dict(id='retention870',cut_step=870,kind='retention'))
    sources={Path(n).as_posix() for n in fit['sources']}
    sources.update(['research/partial_recovery_eval.py','research/control_transfer_teacher/runner.py',
        'research/control_transfer_teacher/runtime.py','tests/test_partial_recovery_eval.py','operations/partial_recovery_eval/entry.ps1'])
    sources.update(a+'局部恢复闭环'+b+'.bat' for a,b in [('发车',''),('暂停',''),('恢复',''),('监控',''),('查看','状态'),('检查','准备')])
    c=dict(schema='partial-recovery-closed-loop-v1',status='FROZEN_AUTHORIZED',launch_authorized=True,
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',run=RUN.relative_to(ROOT).as_posix(),
        cases=cases,models=list(MODELS),endpoints=endpoints,retained=retained,
        cut_run=capture['source_cut_run'],camera_health=capture['camera_health'],caps=CAPS,cap_seconds=1800,
        success_xy=.015,success_yaw_deg=5.,end_step=1000,new_training_updates=0,new_root_ids=0,
        predicate='first simultaneous original task success; no stable-hold claim',
        decision='Development recovery signal only if both Candidates recover both supervised cuts and at least one matched Control fails each cut, at least one gain per seed, with no Control-only retention success. Otherwise close or change this recipe; no added evaluations/dose.',
        inputs=inputs,sources={n:common.sha256_file(ROOT/n) for n in sorted(sources)},
        native_resources=fit['native_resources'],teacher_resources=fit['teacher_resources'],
        scope='12 fixed final-head continuations:4heads x2supervised recovery cuts+1known retention cut. Development only, no independent transfer or novelty.',
        automatic_downstream=False,dataset_admitted=False)
    c['digest']=digest(c);common.write_json(FROZEN,c);return c


def contract():
    c=common.read_json(FROZEN)
    if c['digest']!=digest({k:v for k,v in c.items() if k!='digest'}):raise ValueError('frozen digest changed')
    if (c['schema']!='partial-recovery-closed-loop-v1' or c['run']!=RUN.relative_to(ROOT).as_posix()
        or c['caps']!=CAPS or c['models']!=list(MODELS) or c['cap_seconds']!=1800
        or c['success_xy']!=.015 or c['success_yaw_deg']!=5. or c['end_step']!=1000
        or c['authorization_source']!='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016'):raise ValueError('scope changed')
    for n,h in {**c['inputs'],**c['sources'],**c['native_resources'],**c['teacher_resources']}.items():
        if common.sha256_file(ROOT/n)!=h:raise ValueError('bound file changed: '+n)
    return c


class Ledger(BaseLedger):
    reconcile_pending=BaseLedger.reconcile_query
    def __init__(self,run,c,**kw):
        super().__init__(run,c,**kw);self.state.setdefault('pending_block',None);self.save()
    def begin_block(self,case,start,end,stage):
        self.boundary()
        if self.state['pending_block'] is not None:raise ValueError('unknown physical block retained')
        self.begin_chunk(case['key']+'|'+str(start))
        self.state['pending_block']=dict(key=case['key'],cut_step=case['cut_step'],start=start,end=end,stage=stage,
                                         controls_before=self.state['controls'])
        self.save()
    def finish_block(self):self.state['pending_block']=None;self.save()
    def reconcile_block(self,c):
        p=self.state['pending_block']
        if p is None:return
        done=common.episode_unit(self.run,p['stage'],p['key'])
        saved=load_checkpoint(self.run,c,dict(key=p['key'],cut_step=p['cut_step']))
        actual=self.state['controls']-p['controls_before']
        terminal=bool(done and p['start']<done[0]['last_step']<=p['end']
                      and actual==done[0]['last_step']-p['start'])
        if not (terminal or (saved and saved[0]['step']==p['end'] and actual==p['end']-p['start'])):
            raise ValueError('unknown/uncheckpointed physical actions; no free replay')
        self.finish_block()


def retention_packet(c,backend,ledger):
    done=common.episode_unit(RUN,'native_entries','retention870')
    if done:return native_entry.from_arrays(done[1])
    spec=c['retained'];case=dict(key='retention_prefix',cut_step=0)
    saved=load_checkpoint(RUN,c,case)
    source_row,source=common.episode_unit(spec['source_run'],spec['source_stage'],spec['source_key'])
    if saved:
        row,packet,_=saved;rev=row['revision'];history=native_entry.restore(backend,packet,lambda:ledger.reserve('restores'))
    else:
        ledger.boundary();ledger.reserve('resets')
        from research.fte_followup.recovery_validation import ResetGuard
        obs=ResetGuard(backend,spec['initial_state_sha256']).reset(common.condition_for_cell('home'),spec['seed'])
        backend.env.max_steps=1000;history=[deepcopy(obs),deepcopy(obs)];rev=0
        checkpoint(RUN,c,case,rev,native_entry.capture(backend,history,pending_actions=[]),{},[])
    from research.banked_rotation.runner import verify_prefix
    from research.fte_followup.recovery_validation import physical_initial_state
    while backend.env.current_step<870:
        start=backend.env.current_step
        verify_prefix(dict(prefix_tolerance=1e-8),backend,history,source,start)
        ledger.begin_block(case,start,start+6,'prefix')
        for action in source['action_xy'][start:start+6].astype(np.float32):
            ledger.reserve('controls');obs,_,terminated,truncated,_=backend.env.step(action)
            if terminated or truncated:raise ValueError('source prefix terminated before retained cut')
            history=[history[-1],deepcopy(obs)]
        rev+=1;packet=native_entry.capture(backend,history,pending_actions=[])
        checkpoint(RUN,c,case,rev,packet,{},[]);ledger.finish_block()
        progress(RUN,'known retention prefix',episode_step=backend.env.current_step)
    verify_prefix(dict(prefix_tolerance=1e-8),backend,history,source,870)
    bank_row,bank=common.episode_unit(spec['bank_run'],'bank',spec['bank_key'])
    raw=query_data(history);physical,_=physical_initial_state(backend)
    if physical!=bank_row['physical_sha256'] or arrays_digest(raw)!=bank_row['input_sha256']:
        raise ValueError('retention native/current RGB identity differs from original bank')
    for n in ('cam_top','cam_side','joint_state'):
        if not np.array_equal(raw[n],bank[n]):raise ValueError('retention visual history differs')
    packet=native_entry.capture(backend,history,pending_actions=[])
    common.episode_unit(RUN,'native_entries','retention870',row=dict(contract_digest=c['digest'],last_step=870),arrays=native_entry.arrays(packet))
    return packet


def validate_unit(c,case,row,a):
    n=len(a['action_xy']);cut=case['cut_step']
    if row['contract_digest']!=c['digest'] or row['controls']!=n or not 1<=n<=1000-cut:raise ValueError('incomplete continuation')
    if a['integration'].shape!=(n+1,130) or not np.isfinite(a['integration']).all():raise ValueError('invalid native trace')
    if not np.array_equal(a['mocap_xy'].astype(np.float32),a['action_xy']):raise ValueError('executed target mismatch')
    hits=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5)).tolist()
    if hits!=([n] if row['success'] else []) or row['last_step']!=cut+n or (not row['success'] and cut+n!=1000):
        raise ValueError('first-hit/horizon changed')
    offset=0
    for q in row['query_executions']:
        qr,qa=common.episode_unit(RUN,'queries',q['key']);lanes=q['lanes']
        if (q['step']!=cut+offset or qr['endpoint_sha256']!=c['endpoints'][row['model']]['sha256']
            or not np.array_equal(qa['pre_integration'],a['integration'][offset])
            or not np.array_equal(qa['prediction'][:lanes],a['action_xy'][offset:offset+lanes])):
            raise ValueError('query/native/action lineage changed')
        offset+=lanes
    if offset!=n:raise ValueError('missing executed lanes')


def continuation(c,case,model,initial,backend,student,ledger):
    saved=load_checkpoint(RUN,c,case);revision=0;executions=[]
    if saved:
        row,packet,trace=saved;revision=row['revision'];executions=row['query_executions']
        trace={n:list(v) for n,v in trace.items()}
    else:packet=initial;trace=None
    ledger.boundary();history=native_entry.restore(backend,packet,lambda:ledger.reserve('restores'))
    if trace is None:
        state=branch.truth(backend,history[-1])
        if state['dxy']<=.015 and state['yaw_error_deg']<=5:raise ValueError('entry already successful')
        trace={n:[np.asarray(state[n]).copy()] for n in TRACE}
        trace.update(integration=[branch.integration(backend)],action_xy=[],mocap_xy=[])
        checkpoint(RUN,c,case,revision,packet,trace,executions)
    elif not np.array_equal(trace['integration'][-1],branch.integration(backend)):raise ValueError('resumed trace changed')
    while backend.env.current_step<1000:
        ledger.boundary();step=backend.env.current_step;key=case['key']+'|'+str(step)
        chunk=prediction(RUN,ledger,student,backend,history,key,c['endpoints'][model]['sha256'],c['camera_health'])
        ledger.begin_block(case,step,min(step+6,1000),'continuations')
        lanes=0;success=False
        for action in chunk[:min(6,1000-step)]:
            ledger.reserve('controls');obs,_,terminated,truncated,_=backend.env.step(action)
            state=branch.truth(backend,obs);success=state['dxy']<=.015 and state['yaw_error_deg']<=5.
            if bool(terminated)!=bool(success) or (truncated and not success and backend.env.current_step!=1000):raise ValueError('task predicate/horizon changed')
            for n in TRACE:trace[n].append(np.asarray(state[n]).copy())
            trace['integration'].append(branch.integration(backend));trace['action_xy'].append(action.copy())
            trace['mocap_xy'].append(backend.env.data.mocap_pos[backend.env.mocap_id,:2].copy())
            history=[history[-1],deepcopy(obs)];lanes+=1
            if success or truncated:break
        executions.append(dict(key=key,step=step,lanes=lanes))
        if success or backend.env.current_step==1000:
            row=dict(contract_digest=c['digest'],model=model,state_id=case['id'],case_key=case['key'],start_step=case['cut_step'],
                last_step=backend.env.current_step,controls=len(trace['action_xy']),success=bool(success),query_executions=executions,
                first_success_absolute_step=backend.env.current_step if success else None,endpoint_sha256=c['endpoints'][model]['sha256'])
            a={n:np.asarray(v) for n,v in trace.items()};a['action_xy']=a['action_xy'].astype(np.float32)
            validate_unit(c,case,row,a);common.episode_unit(RUN,'continuations',case['key'],row=row,arrays=a)
            ledger.finish_block();return row
        revision+=1;packet=native_entry.capture(backend,history,pending_actions=[])
        checkpoint(RUN,c,case,revision,packet,trace,executions);ledger.finish_block()
        progress(RUN,'paired development recovery',model=model,case_key=case['key'],episode_step=backend.env.current_step)


def reading(rows):
    ok={(r['model'],r['state_id']):r['success'] for r in rows}
    expected={(m,s) for m in MODELS for s in ('recovery_0','recovery_1','retention870')}
    if set(ok)!=expected or len(rows)!=12:raise ValueError('complete12-unit matrix required')
    gain=all(all(ok[f'candidate_{seed}',s] for seed in (6101,6102)) and any(not ok[f'control_{seed}',s] for seed in (6101,6102)) for s in ('recovery_0','recovery_1'))
    gain=gain and all(any(not ok[f'control_{seed}',s] for s in ('recovery_0','recovery_1')) for seed in (6101,6102))
    loss=any(ok[f'control_{seed}','retention870'] and not ok[f'candidate_{seed}','retention870'] for seed in (6101,6102))
    return dict(reading='DEVELOPMENT_RECOVERY_AND_KNOWN_RETENTION_SIGNAL' if gain and not loss else 'DEVELOPMENT_RECOVERY_NOT_ESTABLISHED',
                control_only_retention_loss=bool(loss),independent_generalization=False,novelty_established=False)


def execute(c):
    if (RUN/'RESULT.json').exists():raise ValueError('closed run retained')
    cfg=common.read_json(ROOT/'plans/20261012_recovery_learning/CONTRACT.json')
    with common.worker_session(RUN,stage='partial recovery closed loop',device='cuda:0'):
        ledger=Ledger(RUN,c);backend=None;student=None
        try:
            ledger.reconcile_pending();ledger.reconcile_block(c)
            common.write_json(RUN/'PIPELINE_STATE.json',dict(status='RUNNING',contract_digest=c['digest']))
            ledger.reserve('backend_initializations');backend,gpu=make_backend()
            common.write_json(RUN/'GPU_ENVIRONMENT.json',gpu)
            retained=retention_packet(c,backend,ledger);rows=[]
            for index,model in enumerate(MODELS):
                try:
                    for spec in (c['cases'] if index%2==0 else list(reversed(c['cases']))):
                        ledger.boundary();case=dict(spec,key=model+'|'+spec['id']);unit=common.episode_unit(RUN,'continuations',case['key'])
                        if unit:validate_unit(c,case,*unit);rows.append(unit[0]);continue
                        if student is None:
                            ledger.reserve('encoder_loads');ledger.reserve('backend_initializations');endpoint=c['endpoints'][model]
                            student=Student(cfg,ROOT/endpoint['run'],endpoint['sha256'],RUN)
                        if spec['kind']=='retention':packet=retained
                        else:
                            _,a=common.episode_unit(ROOT/c['cut_run'],'cuts',spec['entry_key']);packet=native_entry.from_arrays(a)
                        rows.append(continuation(c,case,model,packet,backend,student,ledger))
                finally:
                    if student is not None:student.close();student=None
            contract();r=dict(status='COMPLETE',contract_digest=c['digest'],rows=rows,**reading(rows),
                scope=c['scope'],dataset_admitted=False,automatic_downstream=False)
            common.write_json(RUN/'RESULT.json',r)
            common.write_json(RUN/'PIPELINE_STATE.json',dict(status='COMPLETE',contract_digest=c['digest']))
        except (Paused,Exhausted) as exc:
            status='PAUSED' if isinstance(exc,Paused) else 'BUDGET_EXHAUSTED'
            common.write_json(RUN/'PIPELINE_STATE.json',dict(status=status,reason=str(exc),contract_digest=c['digest']))
            common.write_json(RUN/(status+'.json'),dict(reason=str(exc)))
        except BaseException as exc:
            common.write_json(RUN/'PIPELINE_STATE.json',dict(status='FAILED_TECHNICAL',reason=str(exc),contract_digest=c['digest']));raise
        finally:
            if student is not None:student.close()
            if backend is not None:release(backend)
            ledger.close()


def snapshot():
    def read(n):return common.read_json(RUN/n) if (RUN/n).exists() else {}
    return '\n'.join(['局部恢复闭环 — observation only',str(RUN),json.dumps(read('PIPELINE_STATE.json')),
        json.dumps(read('heartbeat.json')),json.dumps(read('budget_ledger.json')),'Known development cuts only. Q closes monitor; controls use BAT.'])


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','check','launch','resume','pause','worker','status','monitor']);p.add_argument('--once',action='store_true');a=p.parse_args()
    if a.action=='prepare':print(json.dumps(dict(digest=prepare()['digest'])));return
    if a.action=='status':print(snapshot());return
    if a.action=='monitor':
        from research.p1_closeout import monitor
        monitor.snapshot=lambda _:snapshot();monitor.main(['--run',str(RUN)]+(['--once'] if a.once else []));return
    c=contract()
    if a.action=='check':print(json.dumps(dict(status='PASS_FROZEN_EVAL_SCOPE',digest=c['digest'])));return
    if a.action=='worker':execute(c);return
    if a.action=='pause':
        if not (RUN/'MANIFEST.json').exists() or (RUN/'RESULT.json').exists():raise ValueError('no unfinished exact run')
        print(cycle_control.request_pause(RUN,note='Partial recovery evaluation pause'));return
    from research.synchronized_visual_capture.control import same_process
    if (ROOT/'STOP').exists():raise ValueError('project STOP retained')
    with common.worker_session(RUN/'control',stage='partial recovery eval dispatch'):
        if common.owner_alive(RUN) or same_process(common.read_json(RUN/'DISPATCH.json') if (RUN/'DISPATCH.json').exists() else None):raise ValueError('owner/dispatch retained')
        if (RUN/'RESULT.json').exists():raise ValueError('closed result retained')
        manifest=dict(task='partial-recovery-closed-loop',contract_digest=c['digest'])
        if a.action=='launch':
            if (RUN/'MANIFEST.json').exists():raise ValueError('use exact resume')
            common.write_json(RUN/'MANIFEST.json',manifest)
        else:
            if common.read_json(RUN/'MANIFEST.json')!=manifest or common.read_json(RUN/'PIPELINE_STATE.json')['status']!='PAUSED':raise ValueError('clean PAUSED exact run required')
            cycle_control.resume(RUN,note='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; same scope')
        log=RUN/'logs'/f'eval-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
        request=RUN/f'DISPATCH_REQUEST_{time.time_ns()}.json'
        common.write_json(request,dict(module='research.partial_recovery_eval',args=['worker'],log=str(log)))
        out=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/fte_detach.ps1'),'-Request',str(request)],capture_output=True,text=True,check=True)
        import psutil
        pid=int(out.stdout.strip().splitlines()[-1]);created=psutil.Process(pid).create_time()
        common.write_json(RUN/'DISPATCH.json',dict(pid=pid,created=created,log=str(log)))
        print(json.dumps(dict(status='DISPATCHED',pid=pid,created=created,run=str(RUN))))


if __name__=='__main__':main()
