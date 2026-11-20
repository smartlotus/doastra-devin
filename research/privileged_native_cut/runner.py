"""Authorized two-case finite reference controller; no collection/reset/training."""
import copy
import numpy as np
from research.skill_recovery import common
from research.teacher_state_effect.branch import integration
from research.p1_closeout.runtime import progress
from research.perception_lifecycle.probe import camera_stats
from . import config,native,search,storage
from .ledger import Ledger,Paused,Exhausted


def camera_check(history,c):
    if not all(camera_stats(f[n],c['camera_health'])['healthy'] for f in history for n in ('cam_top','cam_side')):
        raise native.TechnicalError('actual two-frame camera health failed')


def persist(run,c,case,world,history,state,trace):
    state['revision']+=1
    storage.save_checkpoint(run,c,case,native.capture(world.backend,history),state,trace)


def qualification(run,c,case,world,history,ledger):
    source=common.episode_unit(common.ROOT/c['source_run'],'sources',case['key'])[1]
    cut=case['cut_step'];path=source['action_xy'][cut:cut+6].copy()
    row,a=search.trial(run,c,case,world,history,ledger,'qualification|'+case['key'],path,qualification=True)
    if row['status']!='COMPLETE' or row['completed_controls']!=6:
        raise native.TechnicalError('qualification trial not complete and finite')
    if not np.allclose(a['integration'],source['integration'][cut:cut+7],atol=c['parity_atol'],rtol=0):
        raise native.TechnicalError('trial differs from archived actual Control full integration')
    for name in ('block_xy','target_xy','ee_xy','joint_state','dxy','yaw_error_deg','signed_yaw_error_deg'):
        if not np.allclose(a[name],source[name][cut:cut+7],atol=c['truth_atol'],rtol=0):
            raise native.TechnicalError('trial differs from archived actual Control truth: '+name)
    proof=dict(status='PASS_NATIVE_TRIAL_VS_ARCHIVED_CONTROL',contract_digest=c['digest'],case_key=case['key'],
        trial_controls=6,repeated_live_controls=0,trial_key='qualification|'+case['key'],
        first_input_verified=True,live_unchanged=True,
        scope='Same saved entry/six historical Control commands; not full future trial/live or student validity.')
    old=common.episode_unit(run,'qualification',case['key'])
    if old is not None and old[0]!=proof:raise native.TechnicalError('qualification proof changed')
    if old is None:common.episode_unit(run,'qualification',case['key'],row=proof,arrays={})


def finish_case(run,c,case,state,trace,outcome,reason=None):
    count=len(trace['action_xy'])
    if outcome=='COMPLETE_HORIZON_NO_SUCCESS' and case['cut_step']+count!=1000:
        raise native.TechnicalError('partial horizon cannot be a scientific failure')
    row=dict(contract_digest=c['digest'],case_key=case['key'],outcome=outcome,reason=reason,
        native_entry_verified=True,controls=count,start_step=case['cut_step'],last_step=case['cut_step']+count,
        trial_qualification_passed=common.episode_unit(run,'qualification',case['key']) is not None,
        first_success_absolute_step=case['cut_step']+count if outcome=='FIRST_JOINT_SUCCESS_WITNESSED' else None,
        sweeps_completed=state['sweep'],scope=c['scope'])
    a={n:np.asarray(v) for n,v in trace.items()}
    a['action_xy']=np.asarray(trace['action_xy'],dtype=np.float32).reshape(-1,2)
    a['trial_key']=np.asarray(trace['trial_key'],dtype='<U200');a['trial_lane']=np.asarray(trace['trial_lane'],dtype=np.int64)
    common.episode_unit(run,'cases',case['key'],row=row,arrays=a)
    return row


def continue_case(run,c,case,world,ledger):
    checkpoint=storage.load_checkpoint(run,c,case)
    if checkpoint is None:
        _,raw=common.episode_unit(common.ROOT/c['source_run'],'cuts',case['key'])
        packet=native.from_arrays(raw)
        state=dict(revision=0,phase='qualification',sweep=0,candidate_cursor=0,selected_trial=None,path_offset=0)
        trace=None
    else:state,packet,trace=checkpoint
    ledger.boundary()
    history=native.restore(world.backend,packet,lambda:ledger.reserve(dict(live_restores=1)))
    camera_check(history,c)
    if native.reached(world.truth()):raise native.TechnicalError('nonterminal saved entry already succeeds')
    if trace is None:
        trace=storage.trace_arrays([world.truth()],[integration(world.backend)],[])
        trace['trial_key']=np.asarray([],dtype='<U200');trace['trial_lane']=np.asarray([],dtype=np.int64)
        persist(run,c,case,world,history,state,trace)
    trace={n:list(a) for n,a in trace.items()}
    try:
        if state['phase']=='qualification':
            qualification(run,c,case,world,history,ledger)
            state['phase']='search';persist(run,c,case,world,history,state,trace)
        while world.env.current_step<1000:
            ledger.boundary()
            if state['phase']=='search':
                if state['sweep']>=c['expert']['max_primitives']:raise Exhausted('fixed planning sweep cap before horizon')
                def show(i,n):
                    progress(run,'privileged candidate trials',case_key=case['key'],episode_step=int(world.env.current_step),
                        sweep=state['sweep'],candidate_cursor=i,candidates_planned=n)
                search.select(run,c,case,world,history,state,ledger,show)
                # Persist selection before any live action. An interruption may
                # neither discard the primitive queue nor request a free replan.
                persist(run,c,case,world,history,state,trace)
            trial_row,prediction=common.episode_unit(run,'trials',state['selected_trial'])
            path=prediction['action_xy'];offset=state['path_offset']
            if (trial_row['status']!='COMPLETE' or not 0<=offset<len(path)
                or trial_row['contract_digest']!=c['digest'] or trial_row['case_key']!=case['key']
                or trial_row['step']+offset!=world.env.current_step
                or not state['selected_trial'].startswith(case['key']+'|sweep|'+str(state['sweep'])+'|')
                or not np.allclose(integration(world.backend),prediction['integration'][offset],atol=c['parity_atol'],rtol=0)):
                raise native.TechnicalError('selected queue/cursor/native identity invalid')
            used=ledger.state['case_used'][case['key']].get('live_controls',0)
            take=min(6,len(path)-offset,1000-world.env.current_step,
                     c['case_caps'][case['key']]['live_controls']-used,
                     c['caps']['live_controls']-ledger.state['used']['live_controls'])
            if take<1:raise Exhausted('charged live control allowance exhausted')
            for action in path[offset:offset+take]:
                ledger.reserve(dict(live_controls=1,live_substeps=50))
                obs,_,terminated,truncated,_=world.env.step(action)
                actual=world.truth();hit=native.reached(actual)
                if bool(terminated)!=hit or (truncated and not hit and world.env.current_step!=1000):
                    raise native.TechnicalError('original live task termination changed')
                k=state['path_offset']+1
                if not np.allclose(integration(world.backend),prediction['integration'][k],atol=c['parity_atol'],rtol=0):
                    raise native.TechnicalError('selected trial/live integration parity differs')
                for n in storage.TRACE:
                    if not np.allclose(np.asarray(actual[n]),prediction[n][k],atol=c['truth_atol'],rtol=0):
                        raise native.TechnicalError('selected trial/live truth differs: '+n)
                if not np.array_equal(actual['mocap_xy'].astype(np.float32),action):
                    raise native.TechnicalError('actual live target differs from selected float32 command')
                for n in storage.TRACE:trace[n].append(np.asarray(actual[n]).copy())
                trace['integration'].append(integration(world.backend));trace['action_xy'].append(action.copy())
                trace['trial_key'].append(state['selected_trial']);trace['trial_lane'].append(state['path_offset'])
                history=[history[-1],copy.deepcopy(obs)];state['path_offset']+=1
                if hit or world.env.current_step==1000:
                    camera_check(history,c)
                    return finish_case(run,c,case,state,trace,
                        'FIRST_JOINT_SUCCESS_WITNESSED' if hit else 'COMPLETE_HORIZON_NO_SUCCESS')
            if state['path_offset']==len(path):
                state.update(phase='search',sweep=state['sweep']+1,candidate_cursor=0,selected_trial=None,path_offset=0)
            camera_check(history,c);persist(run,c,case,world,history,state,trace)
            progress(run,'committed live primitive progress',case_key=case['key'],episode_step=int(world.env.current_step),
                sweep=state['sweep'],phase=state['phase'])
    except Paused:
        persist(run,c,case,world,history,state,trace)
        raise
    except Exhausted as exc:
        return finish_case(run,c,case,state,trace,'INCOMPLETE_RESOURCE_OR_PLANNING_CAP',str(exc))


def unstarted_case(run,c,case,reason):
    old=storage.load_checkpoint(run,c,case)
    if old is not None:
        state,packet,trace=old
        return finish_case(run,c,case,state,trace,'INCOMPLETE_RESOURCE_OR_PLANNING_CAP',reason+'; preserved last complete live checkpoint')
    row=dict(contract_digest=c['digest'],case_key=case['key'],outcome='INCOMPLETE_RESOURCE_OR_PLANNING_CAP',
        reason=reason,native_entry_verified=False,controls=0,start_step=case['cut_step'],last_step=None,
        trial_qualification_passed=False,
        first_success_absolute_step=None,scope=c['scope'])
    common.episode_unit(run,'cases',case['key'],row=row,arrays={})
    return row


def execute(c,resume=False):
    config.validate(c,authorized=True);run=config.RUN
    if common.owner_alive(run):raise ValueError('existing actual worker retained')
    manifest=dict(task='privileged-native-cut',contract_digest=c['digest'])
    if resume:
        if common.read_json(run/'MANIFEST.json')!=manifest:raise ValueError('exact run identity required')
    else:
        import json
        run.mkdir(parents=True,exist_ok=True)
        with (run/'MANIFEST.json').open('x',encoding='utf-8') as f:json.dump(manifest,f)
    if (run/'RESULT.json').exists():raise ValueError('completed bounded diagnostic remains closed')
    backend=None;ledger=None
    try:
        with common.worker_session(run,stage='privileged native-cut feasibility',device='cuda:0'):
            ledger=Ledger(run,c)
            try:
                ledger.reconcile_pending()
                common.write_json(run/'PIPELINE_STATE.json',dict(status='RUNNING',contract_digest=c['digest'],current_stage='qualified finite reference'))
                rows=[]
                for case in c['cases']:
                    saved=common.episode_unit(run,'cases',case['key'])
                    if saved is not None:rows.append(saved[0]);continue
                    try:
                        ledger.activate(case['key'])
                        if backend is None:
                            ledger.reserve(dict(backend_initializations=1))
                            from spatial.backend import RealBackend
                            from research.shared_cut.gpu import require_discrete
                            backend=RealBackend('cuda:0');gpu=require_discrete(backend)
                            path=run/'GPU_IDENTITIES.json';old=common.read_json(path) if path.exists() else []
                            common.write_json(path,old+[dict(role='live_renderer',utc=common.now_utc(),physics='CPU MuJoCo; zero policy inference',**gpu)])
                        rows.append(continue_case(run,c,case,native.World(backend),ledger))
                    except Exhausted as exc:
                        rows.append(unstarted_case(run,c,case,str(exc)))
                    progress(run,'committed bounded case',case_key=case['key'],episode_step=rows[-1]['last_step'],
                        episodes_done=len(rows),episodes_planned=len(c['cases']))
                config.validate(c,authorized=True);ledger.save()
                from .audit import audit
                verification=audit(run,c,ledger.state)
                common.write_json(run/'RAW_AUDIT.json',verification)
                successes=sum(x['outcome']=='FIRST_JOINT_SUCCESS_WITNESSED' for x in rows)
                censored=sum(x['outcome']=='INCOMPLETE_RESOURCE_OR_PLANNING_CAP' for x in rows)
                progress(run,'bounded result audited',case_key=rows[-1]['case_key'],episode_step=rows[-1]['last_step'],
                    sweep=None,candidate_cursor=None,episodes_done=len(rows),episodes_planned=len(c['cases']))
                common.write_json(run/'RESULT.json',dict(status='COMPLETE',contract_digest=c['digest'],rows=rows,
                    successful_cases=successes,censored_cases=censored,budget=ledger.state,scope=c['scope'],
                    dataset_qualified=False,student_learning_established=False,novelty_established=False))
                common.write_json(run/'PIPELINE_STATE.json',dict(status='COMPLETE',contract_digest=c['digest'],
                    current_stage=f'{successes} witnessed recoveries; {censored} censored',cases_complete=len(c['cases'])))
            except Paused as exc:
                common.write_json(run/'PAUSE_REQUEST.json',dict(reason=str(exc)))
                common.write_json(run/'PIPELINE_STATE.json',dict(status='PAUSED',reason=str(exc),contract_digest=c['digest']))
            finally:
                try:
                    if backend is not None:
                        from research.perception_lifecycle.probe import bound_release
                        bound_release(backend)
                finally:ledger.close()
    except BaseException as exc:
        if not (run/'RESULT.json').exists() and not common.owner_alive(run):
            common.write_json(run/'PIPELINE_STATE.json',dict(status='FAILED_TECHNICAL',error=str(exc),contract_digest=c['digest']))
        raise
