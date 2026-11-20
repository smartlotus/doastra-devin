"""Bounded frozen-teacher continuations from two qualified student states.

Preparation and validation are CPU/read-only operations. Native replay and
teacher sampling require a new, explicitly authorized frozen contract.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from research.skill_recovery import common
from research import student_state636 as qualified
from research.teacher_state_effect import branch
from research.rotation_reference.runner import arrays_digest, query_data, seed_for

ROOT=common.ROOT
PLAN=ROOT/'plans/20261015_student636_teacher'
RUN=ROOT/'runs/student636_teacher_20261015'
Q_RUN=qualified.DEFAULT_RUN
CASES=qualified.CASES
CAPS=dict(controls=4048,resets=4,attempts_per_case=2,seconds=900,teacher_queries=122)
PROTOCOL=ROOT/'reports/deployment_direction_20261003/G05_PROTOCOL.json'
# branch.py was omitted from the earlier qualification's source map. Its exact
# bytes are independently retained in checkpoint41ca1ab; do not retrofit that
# historical contract. Pin this dependency explicitly for the new experiment.
QUALIFIED_BRANCH_SHA='939943b785b02b573db8f8b575d3050fdf5782c906465edbc0c75627e2a50dc9'


def qualified_inputs():
    proof,arrays=qualified.saved_inputs()
    audit=common.read_json(ROOT/'reports/student_state636_qualification_20261015/SAVED_ARRAY_AUDIT.json')
    if audit['status']!='PASS_SAVED_NATIVE_QUALIFICATION_AUDIT' or common.sha256_file(Q_RUN/'RESULT.json')!=audit['result_sha256']:
        raise ValueError('qualified native result binding failed')
    if common.read_json(Q_RUN/'PIPELINE_STATE.json')['status']!='COMPLETE':
        raise ValueError('native qualification not complete')
    old=common.read_json(qualified.PLAN/'CONTRACT_FROZEN.json')
    # Compare the actual native helpers, not the operator dispatcher that will
    # acquire a new command for this separately versioned task.
    for name in ('research/student_state636.py',
                 'src/spatial/backend.py','research/perception_lifecycle/probe.py'):
        if common.sha256_file(ROOT/name)!=old['sources'][name]:
            raise ValueError('qualified native helper changed: '+name)
    if common.sha256_file(ROOT/'research/teacher_state_effect/branch.py')!=QUALIFIED_BRANCH_SHA:
        raise ValueError('native copy helper differs from retained qualification checkpoint')
    if qualified.native_resources()!=old['readonly_native_resources']:
        raise ValueError('qualified read-only environment changed')
    units={}
    for case in proof['cases']:
        unit=common.episode_unit(Q_RUN,'qualification',case['model'])
        if unit is None:raise ValueError('missing qualified case')
        qualified.validate_unit(case,*unit,arrays)
        expected=next(x for x in audit['units'] if x['model']==case['model'])
        stem=Q_RUN/'units/qualification'/hashlib.sha256(case['model'].encode()).hexdigest()
        if (expected['array_sha256']!=common.sha256_file(stem.with_suffix('.npz'))
            or expected['receipt_sha256']!=common.sha256_file(stem.with_suffix('.json'))):
            raise ValueError('native qualification arrays/receipt changed')
        units[case['model']]=unit
    return proof,arrays,units


def teacher_resources():
    p=common.read_json(PROTOCOL)['teacher']
    if p['scheduler']!='DDPM' or p['num_train_timesteps']!=100 or p['n_obs_steps']!=2:
        raise ValueError('original DDPM100 two-frame teacher required')
    result={}
    for name,value in p['files'].items():
        path=Path(p['weights_path'])/name
        if common.sha256_file(path)!=value['sha256']:raise ValueError('teacher resource drift: '+name)
        result[str(path.resolve())]=value['sha256']
    return p,result


def prepare(path,run=RUN):
    path=qualified.scoped(path)
    if path.exists():raise ValueError('retain existing draft')
    proof,_,_=qualified_inputs();teacher,resources=teacher_resources()
    prior=common.read_json(qualified.PLAN/'CONTRACT_FROZEN.json')
    names=set(prior['sources'])|{'research/student636_teacher.py','operations/student636_teacher/entry.ps1',
        'research/teacher_state_effect/branch.py','research/rotation_reference/runner.py',
        'research/shared_cut/gpu.py','research/deployment_efficiency/g05_teacher_cache.py',
        'research/deployment_efficiency/g05_contract.py',
        'research/p1_closeout/runtime.py','research/p1_closeout/monitor.py',
        'research/p1_closeout/contract.py','research/skill_recovery/teacher_feature_bridge.py',
        'reports/student_state636_qualification_20261015/SAVED_ARRAY_AUDIT.json',
        'runs/student_state636_qualification_20261015/RESULT.json',
        'plans/20261015_student_state636/CONTRACT_FROZEN.json',
        'reports/deployment_direction_20261003/G05_PROTOCOL.json'}
    names.update(name+'学生636教师续行'+suffix+'.bat' for name,suffix in
        (('发车',''),('暂停',''),('恢复',''),('监控',''),('查看','状态'),('检查','准备')))
    c=dict(schema='student636-frozen-teacher-v1',status='DRAFT_NOT_AUTHORIZED',launch_authorized=False,
        authorization_source=None,run=qualified.scoped(run).relative_to(ROOT).as_posix(),cases=list(CASES),
        state_id=qualified.STATE_ID,start=636,end=1000,executed_length=6,raw_slice=[1,7],caps=CAPS,
        teacher_weights_sha256=teacher['weights_sha256'],scheduler='DDPMScheduler',nfe=100,
        teacher_seed_rule='SHA256(weights SHA|20300005|636|absolute query step), first8 bytes little endian mod(2^31-1); same aligned seeds across the two distinct student states',
        sources={n:common.sha256_file(qualified.scoped(ROOT/n)) for n in sorted(names)},
        native_resources=qualified.native_resources(),teacher_resources=resources,input_digest=qualified.digest(proof),
        new_training=0,new_reset_ids=0,automatic_downstream=False,
        interpretation='conditional teacher reachability on two correlated known B states; not student learning, independent confirmation, novelty or physical impossibility',
        accounting='2024 controls and2 resets if uninterrupted, including fresh648-control entry qualification per case; charged pause replay may use4048 controls/4 resets; total teacher attempts remain122',
        pause_rule='query output committed before acknowledging STOP; cached output replay requires identical full integration and two-frame input; unfinished case reconstruction is charged',
        time_rule='900 cumulative seconds checked at query/control safe boundaries; no further work admitted after exhaustion')
    c['digest']=qualified.digest(c);common.write_json(path,c);return c


def contract(path,authorized=False):
    c=common.read_json(qualified.scoped(path))
    if qualified.digest({k:v for k,v in c.items() if k!='digest'})!=c.get('digest'):raise ValueError('contract digest mismatch')
    if c.get('schema')!='student636-frozen-teacher-v1' or c.get('caps')!=CAPS or c.get('cases')!=list(CASES):raise ValueError('fixed scope changed')
    if (c.get('start'),c.get('end'),c.get('raw_slice'),c.get('nfe'))!=(636,1000,[1,7],100):raise ValueError('serving/horizon changed')
    if (c.get('state_id')!=qualified.STATE_ID or c.get('executed_length')!=6 or c.get('scheduler')!='DDPMScheduler'
        or c.get('new_training')!=0 or c.get('new_reset_ids')!=0 or c.get('automatic_downstream') is not False):
        raise ValueError('fixed scientific/serving scope changed')
    if authorized and (c.get('status')!='FROZEN_AUTHORIZED' or not c.get('launch_authorized') or not c.get('authorization_source')):
        raise ValueError('new explicit teacher-query launch authorization required')
    for n,h in c['sources'].items():
        if common.sha256_file(qualified.scoped(ROOT/n))!=h:raise ValueError('source drift: '+n)
    if qualified.native_resources()!=c['native_resources']:raise ValueError('native resource drift')
    teacher,resources=teacher_resources()
    if resources!=c['teacher_resources'] or teacher['weights_sha256']!=c['teacher_weights_sha256']:raise ValueError('teacher resource identity changed')
    proof,_,_=qualified_inputs()
    if qualified.digest(proof)!=c['input_digest']:raise ValueError('input preparation changed')
    return c


class Ledger:
    def __init__(self,run,identity,clock=time.monotonic):
        self.run=qualified.scoped(run);self.path=self.run/'budget_ledger.json';self.clock=clock;self.last=clock()
        self.state=common.read_json(self.path) if self.path.exists() else dict(contract_digest=identity,caps=CAPS,
            controls=0,resets=0,teacher_queries=0,attempts={m:0 for m in CASES},spent_seconds=0.)
        if self.state['contract_digest']!=identity or self.state['caps']!=CAPS:raise ValueError('ledger identity/caps changed')
    def account(self):
        now=self.clock();self.state['spent_seconds']+=max(0.,now-self.last);self.last=now;common.write_json(self.path,self.state)
    def tick(self):
        self.account()
        if self.state['spent_seconds']>=CAPS['seconds']:raise qualified.BudgetExceeded('cumulative time budget exhausted')
        if any((p/'STOP').exists() for p in (self.run,ROOT)):raise qualified.PauseRequested('manual STOP')
    def begin_case(self,model):
        self.tick()
        if self.state['attempts'][model]>=2 or self.state['resets']>=4:raise qualified.BudgetExceeded('reset/replay cap exhausted')
        self.state['attempts'][model]+=1;self.state['resets']+=1;self.account()
    def reserve_control(self):
        self.account()
        if self.state['controls']>=4048 or self.state['spent_seconds']>=900:raise qualified.BudgetExceeded('control/time cap exhausted')
        self.state['controls']+=1;self.account()
    def reserve_query(self):
        self.tick()
        if self.state['teacher_queries']>=122:raise qualified.BudgetExceeded('teacher attempt cap exhausted')
        self.state['teacher_queries']+=1;self.account();return self.state['teacher_queries']


def restore(backend,saved):
    if saved['current_step']!=636:raise ValueError('snapshot must originate at student step636')
    branch.verify_snapshot(backend,saved);env=backend.env
    env.data=copy.copy(saved['data']);env.current_step=636;env.max_steps=1000
    env.target_xy=copy.deepcopy(saved['target_xy']);env._obs=copy.deepcopy(saved['obs'])
    if not np.array_equal(branch.integration(backend),saved['integration']):raise ValueError('native entry restore differs')


def query(run,c,model,step,window,native,ledger,get_teacher):
    ledger.tick()
    key=f'{model}|{step}';raw_input=query_data(window);seed=seed_for(c,dict(seed=20300005,cut_step=636),step)
    identity=dict(contract_digest=c['digest'],model=model,step=step,teacher_seed=seed,
                  input_sha256=arrays_digest(raw_input),native_sha256=arrays_digest({'integration':native}))
    saved=common.episode_unit(run,'teacher_queries',key)
    if saved:
        row,a=saved
        if any(row.get(k)!=v for k,v in identity.items()):raise ValueError('cached query input/full state/seed identity differs')
        if any(not np.array_equal(a[k],v) for k,v in raw_input.items()) or not np.array_equal(a['pre_integration'],native):raise ValueError('cached raw input/full integration differs')
        raw=a['teacher_raw_chunk']
        if row.get('nfe')!=100 or raw.shape!=(16,2) or raw.dtype!=np.float32 or not np.isfinite(raw).all() or not np.array_equal(a['proposed_h6'],raw[1:7]):raise ValueError('cached raw16/H6 slice differs')
        return key,raw[1:7].copy(),True
    marker=Path(run)/'query_attempts'/(hashlib.sha256(key.encode()).hexdigest()+'.json')
    if marker.exists():raise ValueError('previous query outcome uncommitted; do not resample')
    teacher=get_teacher()  # Model construction is charged, but is not a forward.
    attempt=ledger.reserve_query()
    marker.parent.mkdir(parents=True,exist_ok=True)
    with marker.open('x',encoding='utf-8') as f:json.dump(dict(identity,attempt=attempt),f)
    # A reserved-but-uncommitted prior query is an unknown outcome, never a
    # free resample. Exclusive marker creation rejects that case above.
    raw=np.asarray(teacher.chunk(window,seed))
    if raw.shape!=(16,2) or raw.dtype!=np.float32 or not np.isfinite(raw).all():raise ValueError('teacher must return finite physical float32 raw16')
    scheduler=teacher.policy.diffusion.noise_scheduler
    if scheduler.__class__.__name__!='DDPMScheduler' or len(scheduler.timesteps)!=100:raise ValueError('original DDPM100 scheduler changed')
    ledger.account()
    common.episode_unit(run,'teacher_queries',key,row=dict(identity,attempt=attempt,nfe=100,
        planned_lanes=min(6,1000-step),label_scope='proposed targets; executed lane count belongs to final continuation receipt'),
        arrays=dict(raw_input,teacher_raw_chunk=raw,proposed_h6=raw[1:7].copy(),pre_integration=native.copy()))
    ledger.tick()  # STOP is acknowledged only after the actual output is safe.
    return key,raw[1:7].copy(),False


def continue_case(backend,c,model,saved,window,ledger,get_teacher,show):
    restore(backend,saved);env=backend.env;history=copy.deepcopy(window)
    states=[branch.truth(backend,env._obs)];integrations=[branch.integration(backend)]
    if states[0]['dxy']<=.015 and states[0]['yaw_error_deg']<=5:raise ValueError('student entry already succeeds')
    actions=[];mocap=[];queries=[];success=False
    while env.current_step<1000:
        ledger.tick();step=env.current_step;native=branch.integration(backend)
        key,chunk,replayed=query(ledger.run,c,model,step,history,native,ledger,get_teacher)
        if not np.array_equal(branch.integration(backend),native):raise ValueError('query changed native state')
        executed=0
        for action in chunk[:min(6,1000-step)]:
            ledger.reserve_control();obs,_,terminated,truncated,_=env.step(action)
            state=branch.truth(backend,obs);success=state['dxy']<=.015 and state['yaw_error_deg']<=5
            if bool(terminated)!=success:raise ValueError('task termination predicate changed')
            actual=env.data.mocap_pos[env.mocap_id,:2].copy()
            if not np.array_equal(actual.astype(np.float32),action):raise ValueError('absolute XY target execution differs')
            actions.append(action.copy());mocap.append(actual);states.append(state);integrations.append(branch.integration(backend));executed+=1
            history.append(copy.deepcopy(obs));history=history[-2:]
            if truncated and not success and env.current_step!=1000:raise ValueError('unexpected early truncation; not a scientific failure')
            if success or truncated:break
        queries.append(dict(key=key,step=step,executed_lanes=executed,query_replayed=replayed))
        show(model,env.current_step);ledger.tick()
        if success:break
        if env.current_step>=1000:break
    count=len(actions)
    if not 1<=count<=364 or env.current_step!=636+count:raise ValueError('continuation horizon/count differs')
    if not success and env.current_step!=1000:raise ValueError('non-successful partial episode is not a scientific failure')
    trace={k:np.asarray([s[k] for s in states]) for k in qualified.TOLERANCES}
    trace.update(action_xy=np.asarray(actions,dtype=np.float32),mocap_xy=np.asarray(mocap),integration=np.asarray(integrations))
    row=dict(model=model,state_id=qualified.STATE_ID,success=bool(success),continuation_controls=count,
        first_success_absolute_step=env.current_step if success else None,final_absolute_step=env.current_step,
        query_executions=queries,scope='conditional frozen-teacher reachability at one of two correlated known B student states; not student learning')
    return row,trace


def decide(rows):
    if len(rows)!=2 or tuple(r['model'] for r in rows)!=CASES:raise ValueError('both fixed cases required')
    n=sum(bool(r['success']) for r in rows)
    return dict(reading=('both_selected_student_states_teacher_recoverable' if n==2 else
                         'selected_student636_teacher_recovery_not_demonstrated' if n==0 else 'mixed_selected_student_state_recoverability'),
                successes=n,cases=2,independent_confirmation=False,student_learning_established=False,
                scope='fixed teacher, chosen sampling rule and remaining horizon only; no physical impossibility or generalization claim')


def validate_continuation(run,c,case,row,a,entry_native):
    model=case['model'];count=row['continuation_controls']
    if (row.get('model')!=model or row.get('state_id')!=qualified.STATE_ID or row.get('contract_digest')!=c['digest']
        or row.get('student_endpoint_sha256')!=case['endpoint_sha256']):raise ValueError('committed continuation identity differs')
    if not 1<=count<=364 or row['final_absolute_step']!=636+count:raise ValueError('committed horizon differs')
    if a['action_xy'].shape!=(count,2) or not np.isfinite(a['action_xy']).all():raise ValueError('invalid committed controls')
    if a['integration'].shape!=(count+1,len(entry_native)) or not np.isfinite(a['integration']).all() or not np.array_equal(a['integration'][0],entry_native):raise ValueError('committed full native start differs')
    for key in qualified.TOLERANCES:
        if a[key].shape[0]!=count+1 or not np.isfinite(a[key]).all():raise ValueError('committed state trace differs')
    hits=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5))
    if bool(len(hits))!=bool(row['success']) or (len(hits) and hits.tolist()!=[count]):raise ValueError('first physical success differs')
    if row['first_success_absolute_step']!=(636+count if row['success'] else None):raise ValueError('first success receipt differs')
    if not row['success'] and row['final_absolute_step']!=1000:raise ValueError('partial trial is not scientific failure')
    if not np.array_equal(a['mocap_xy'].astype(np.float32),a['action_xy']):raise ValueError('committed mocap action differs')
    offset=0
    for entry in row['query_executions']:
        lanes=entry['executed_lanes'];step=entry['step'];key=entry['key']
        if step!=636+offset or not 1<=lanes<=6 or key!=f'{model}|{step}':raise ValueError('executed lane accounting differs')
        query_saved=common.episode_unit(run,'teacher_queries',key)
        if query_saved is None:raise ValueError('missing committed query provenance')
        receipt,z=query_saved
        if receipt['contract_digest']!=c['digest'] or receipt['step']!=step or receipt['model']!=model or receipt['nfe']!=100:raise ValueError('query provenance changed')
        if receipt['teacher_seed']!=seed_for(c,dict(seed=20300005,cut_step=636),step):raise ValueError('query sampling seed changed')
        if z['teacher_raw_chunk'].shape!=(16,2) or z['teacher_raw_chunk'].dtype!=np.float32 or not np.isfinite(z['teacher_raw_chunk']).all():raise ValueError('committed raw teacher output invalid')
        if receipt['native_sha256']!=arrays_digest({'integration':z['pre_integration']}):raise ValueError('query native binding differs')
        if not np.array_equal(z['proposed_h6'],z['teacher_raw_chunk'][1:7]):raise ValueError('committed serving slice differs')
        if not np.array_equal(z['pre_integration'],a['integration'][offset]):raise ValueError('query physical start changed')
        if not np.array_equal(z['teacher_raw_chunk'][1:1+lanes],a['action_xy'][offset:offset+lanes]):raise ValueError('executed raw teacher lane differs')
        if receipt['input_sha256']!=arrays_digest({k:z[k] for k in ('cam_top','cam_side','joint_state')}):raise ValueError('query input binding differs')
        offset+=lanes
    if offset!=count:raise ValueError('missing or padded executed teacher controls')


def execute(run,path,resume=False):
    run=qualified.scoped(run);c=contract(path,authorized=True)
    if run!=qualified.scoped(ROOT/c['run']):raise ValueError('different exact run than contract')
    if common.owner_alive(run) or (run/'RESULT.json').exists():raise ValueError('existing owner/result retained')
    manifest=dict(task='student636-frozen-teacher',contract_digest=c['digest'],contract_path=str(qualified.scoped(path)),state_id=qualified.STATE_ID)
    if resume:
        if common.read_json(run/'MANIFEST.json')!=manifest or (ROOT/'STOP').exists():raise ValueError('resume identity or project STOP refusal')
        for name in ('STOP','PAUSE_REQUEST.json'):
            p=run/name
            if p.exists():
                dst=run/'control_history';dst.mkdir(exist_ok=True);p.replace(dst/f'{time.time_ns()}_{name}')
    else:
        run.mkdir(parents=True,exist_ok=True)
        with (run/'MANIFEST.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2)
    proof,reference,accepted=qualified_inputs();ledger=Ledger(run,c['digest']);backend=None;teacher=None
    camera_cfg=common.read_json(ROOT/'plans/20261012_recovery_learning/CONTRACT.json')['camera_health']
    with common.worker_session(run,stage='teacher continuation from qualified student636',device='cuda:0'):
        try:
            from research.shared_cut.gpu import require_discrete
            from research.perception_lifecycle.probe import bound_release
            def record_gpu(role,identity):
                path=run/'GPU_IDENTITIES.json';receipts=common.read_json(path) if path.exists() else []
                receipts.append(dict(role=role,observed_utc=common.now_utc(),**identity));common.write_json(path,receipts)
            def get_teacher():
                nonlocal teacher
                if teacher is None:
                    from research.deployment_efficiency.g05_teacher_cache import TeacherChunkServer
                    from research.skill_recovery.teacher_feature_bridge import load_protocol
                    teacher=TeacherChunkServer(load_protocol(),device='cuda:0');teacher.load()
                    if any(p.device.type!='cuda' or p.device.index!=0 or p.requires_grad for p in teacher.policy.parameters()):raise ValueError('teacher placement/frozen parameters differ')
                    record_gpu('teacher',require_discrete(teacher.backend))
                return teacher
            from research.p1_closeout.runtime import progress
            rows=[]
            for case in proof['cases']:
                model=case['model'];unit=common.episode_unit(run,'continuations',model)
                if unit:
                    validate_continuation(run,c,case,*unit,accepted[model][1]['native636'])
                    rows.append(unit[0]);continue
                if backend is None:
                    from spatial.backend import RealBackend
                    backend=RealBackend('cuda:0');record_gpu('environment',require_discrete(backend))
                captured={}
                def entry_progress(name,step):
                    progress(run,'student636 reconstruction',model=name,episode_step=step,episodes_done=len(rows),episodes_planned=2)
                    if step==636:captured['snapshot']=branch.snapshot(backend)
                entry,trace=qualified.qualify_case(backend,case,reference,ledger,camera_cfg,entry_progress)
                qualified.validate_unit(case,entry,trace,reference)
                saved=captured['snapshot'];old=accepted[model][1]
                if not np.array_equal(saved['integration'],old['native636']):raise ValueError('qualified full native636 state differs')
                for name in ('cam_top','cam_side','joint_window'):
                    if not np.array_equal(trace[name],old[name]):raise ValueError('qualified observation differs: '+name)
                common.episode_unit(run,'entry_revalidation',model+'|'+str(ledger.state['attempts'][model]),row=entry,arrays=trace)
                window=[dict(cam_top=trace['cam_top'][i].copy(),cam_side=trace['cam_side'][i].copy(),
                    **{n:float(trace['joint_window'][i,j]) for j,n in enumerate(common.STATE_NAMES)}) for i in (0,1)]
                def show(name,step):progress(run,'frozen DDPM100 continuation',model=name,episode_step=step,
                    episodes_done=len(rows),episodes_planned=2,teacher_queries=ledger.state['teacher_queries'],teacher_queries_planned=122)
                row,a=continue_case(backend,c,model,saved,window,ledger,get_teacher,show)
                row.update(contract_digest=c['digest'],student_endpoint_sha256=case['endpoint_sha256'],
                    entry_revalidation_key=model+'|'+str(ledger.state['attempts'][model]),
                    entry_native_sha256=arrays_digest({'integration':saved['integration']}))
                validate_continuation(run,c,case,row,a,saved['integration'])
                common.episode_unit(run,'continuations',model,row=row,arrays=a);rows.append(row)
                progress(run,'committed teacher continuation',episodes_done=len(rows),episodes_planned=2)
            contract(path,authorized=True);ledger.account()
            if ledger.state['teacher_queries']!=len(list((run/'units/teacher_queries').glob('*.json'))):raise ValueError('query attempt/commit ledger does not reconcile')
            common.write_json(run/'RESULT.json',dict(status='COMPLETE',rows=rows,reading=decide(rows),
                budget=ledger.state,gpu_receipts=common.read_json(run/'GPU_IDENTITIES.json'),new_training=0,new_reset_ids=0))
            common.write_json(run/'PIPELINE_STATE.json',dict(status='COMPLETE',cases_complete=2,contract_digest=c['digest']))
        except qualified.PauseRequested as exc:
            common.write_json(run/'PAUSE_REQUEST.json',dict(reason=str(exc),budget=ledger.state))
            common.write_json(run/'PIPELINE_STATE.json',dict(status='PAUSED',reason=str(exc)))
        except qualified.BudgetExceeded as exc:
            common.write_json(run/'BUDGET_EXHAUSTED.json',dict(reason=str(exc),budget=ledger.state))
            common.write_json(run/'PIPELINE_STATE.json',dict(status='BUDGET_EXHAUSTED',reason=str(exc)))
        except BaseException as exc:
            common.write_json(run/'RESULT.json',dict(status='FAILED_TECHNICAL',error=str(exc),budget=ledger.state))
            common.write_json(run/'PIPELINE_STATE.json',dict(status='FAILED',error=str(exc)));raise
        finally:
            ledger.account()
            from research.perception_lifecycle.probe import bound_release
            if teacher is not None and teacher.backend is not None:bound_release(teacher.backend);teacher.backend=None
            if backend is not None:bound_release(backend)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','validate','admit','launch','pause','resume','status','monitor'))
    p.add_argument('--run',default=str(RUN));p.add_argument('--contract',default=str(PLAN/'CONTRACT_DRAFT.json'));args=p.parse_args(argv)
    run=qualified.scoped(args.run)
    if args.action=='prepare':c=prepare(args.contract,run);print(json.dumps({'status':c['status'],'digest':c['digest']}));return
    if args.action in ('validate','admit'):
        c=contract(args.contract,authorized=args.action=='admit')
        if run!=qualified.scoped(ROOT/c['run']):raise ValueError('exact run binding differs')
        if args.action=='admit' and (common.owner_alive(run) or (run/'RESULT.json').exists()):raise ValueError('existing run retained')
        print(json.dumps({'status':'PASS_STATIC_CONTRACT_AND_INPUTS','launch_authorized':c['launch_authorized']}));return
    if args.action=='pause':
        if (run/'RESULT.json').exists() or common.read_json(run/'MANIFEST.json').get('task')!='student636-frozen-teacher':raise ValueError('completed/unrelated run; no STOP written')
        (run/'STOP').write_text('User requested teacher-continuation pause.\n',encoding='utf-8');return
    if args.action in ('status','monitor'):
        from research.p1_closeout import monitor
        original=monitor.snapshot
        def snapshot(path):
            text=original(path).replace('P1 research and paper closeout','Student636 frozen-teacher feasibility')
            d=monitor.read(Path(path)/'budget_ledger.json')
            return text+f"\nTeacher attempts: {d.get('teacher_queries',0)}/122 | control attempts: {d.get('controls',0)}/4048 | resets: {d.get('resets',0)}/4\nNo training or new reset IDs. Two correlated known states, not independent confirmation."
        monitor.snapshot=snapshot
        if args.action=='status':print(snapshot(run))
        else:monitor.main(['--run',str(run)])
        return
    execute(run,args.contract,resume=args.action=='resume')
    if common.read_json(run/'PIPELINE_STATE.json').get('status')=='BUDGET_EXHAUSTED':raise SystemExit(2)


if __name__=='__main__':main()
