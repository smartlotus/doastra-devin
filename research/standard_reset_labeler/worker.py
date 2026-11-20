"""Fixed four-unit standard-reset primitive screen; zero neural calls."""
import hashlib
import os
import shutil
import threading
import time
import numpy as np
from research.bounded_evidence_io import write_json as write
from research.matched_labeler.budget import read
from research.matched_labeler.packet import dump
from .config import ROOT,PLAN,RUN,REPORT,load_contract
from .budget import Budget,ResourceCensored
from .rules import TaskHold,replay_errors,screen_exit


def authority(c):
    a=read(PLAN/'EXECUTION_SCOPE.json')
    if a.get('scope')!='STANDARD_RESET_FOUR_UNIT_ONLY' or not a.get('authorized') or a.get('contract_digest')!=c['digest']:raise PermissionError('Currenthumanfinite scope missing')


def execute():
    entered=time.monotonic()
    c=load_contract();authority(c)
    from spatial.runtime import check_runtime
    check_runtime()
    if shutil.disk_usage(ROOT).free<c['start_free_bytes']:raise RuntimeError('Start free disk below4GiB')
    from research.q1_sync.admission import check_admission
    capacity=check_admission()
    import psutil
    token=dict(pid=os.getpid(),created=psutil.Process().create_time(),run=str(RUN),contract_digest=c['digest'])
    lock=ROOT/'.runtime/campaign.lock';owned=reserved=False;b=None;world=None;timer=None;rows=[];active=None
    try:
        write(lock,token);owned=True
        if ROOT.resolve() not in RUN.resolve().parents:raise ValueError('Run escapes workspace')
        RUN.mkdir(parents=True,exist_ok=False);reserved=True;write(RUN/'owner.json',token);write(RUN/'CAPACITY.json',capacity)
        b=Budget(RUN,c);b.started=entered
        def deadline():
            try:write(RUN/'DEADLINE.json',dict(status='RESOURCE_CENSORED_NO_REPLAY',owner=token))
            finally:os._exit(124)
        timer=threading.Timer(c['worker_self_cap_s'],deadline);timer.daemon=True;timer.start()
        from .world import World
        world=World(c,b)
        dump(RUN/'compiled_model',dict(bytes=world.model.__getstate__(),addresses=world.addresses,callback_empty=world.callbacks,
             timestep=float(world.model.opt.timestep),qpos_addresses=world.qadr,actuator_ids=world.aids))
        from research.privileged_native_cut import geometry
        from spatial.expert import expert_config
        config=expert_config()
        def joint(state):return bool(state['dxy']<=.015 and state['yaw_error_deg']<=5)
        def save_step(stem,index,state,action,pixels=None):
            dump(RUN/'steps'/(stem+'_'+str(index).zfill(4)),dict(state=state,action=np.asarray(action,np.float32),pixels=pixels))
            kind='live' if pixels is not None else 'replay'
            b.commit({kind+'_controls':1,kind+'_physics':50})
        # One same-budget six-step continuous/live vs fixedtrial vs reset numericreplay qualification.
        initial=world.reset(c['technical_seed'],[0.,0.],kind='engineering_reset');pixels0=world.images()
        packet=dict(seed=c['technical_seed'],delta=[0.,0.],integration=world.integration(world.live),model_body_pos=world.model.body_pos.copy())
        world.copy_live_to_trial('engineering_restores')
        base=world.live.mocap_pos[world.mocap,:2].copy();actions=[(base+np.array(v)/1000).astype(np.float32) for v in [(0,0),(1,0),(1,1),(0,1),(-1,0),(0,0)]]
        actual=[]
        for index,action in enumerate(actions):
            state=world.step(world.live,action,'live');actual.append(state)
            dump(RUN/'qualification'/('live_'+str(index)),state);b.commit(dict(live_controls=1,live_physics=50))
        b.reserve(trial_controls=6,trial_physics=300);b.trial_pending=dict(key='qualification',amounts=dict(trial_controls=6,trial_physics=300),start=b.completed_physics['trial'])
        trial=[]
        for expected,action in zip(actual,actions):
            state=world.step(world.trial,action,'trial');trial.append(state)
            if not np.array_equal(state['integration'],expected['integration']):raise ValueError('Fixedtrial qualification exactintegration differs')
        dump(RUN/'qualification/trial',trial);b.finish_trial();world.images()
        world.restore_initial_trial(packet);replayed=[]
        for expected,action in zip(actual,actions):
            state=world.step(world.trial,action,'replay');checks=replay_errors(expected,state)
            dump(RUN/'qualification'/('replay_'+str(len(replayed))),dict(state=state,checks=checks));b.commit(dict(replay_controls=1,replay_physics=50))
            if not all(value['passed'] for value in checks.values()) or joint(expected)!=joint(state):raise ValueError('Numeric replay qualification failed')
            replayed.append(state)
        write(RUN/'QUALIFICATION.json',dict(status='PASS_FIXED_TWO_DATA_COPY_AND_NUMERIC_REPLAY',live=6,trial=6,replay=6,
            addresses=world.addresses,actual_qualification_elapsed_s=time.monotonic()-b.started,scope='Onefixedtechnicalstate;actualsciencecopyandnumericreplaychecksremainrequired'))
        b.phase='science';b.science_start=time.monotonic();initial_fingerprints={}
        for number,unit in enumerate(c['units']):
            active=unit['key'];b.tick();stem='unit_'+str(number);state=world.reset(unit['root'],unit['delta'])
            initial_hash=hashlib.sha256(state['qpos'].tobytes()).hexdigest()
            if unit['condition']=='home':
                if initial_hash in initial_fingerprints.values():raise ValueError('Two prospective roots duplicate initial physical state')
                initial_fingerprints[unit['root']]=initial_hash
            elif initial_hash!=initial_fingerprints[unit['root']]:raise ValueError('Targetonlyshift changed initialblockstate')
            packet=dict(seed=unit['root'],delta=unit['delta'],integration=world.integration(world.live),model_body_pos=world.model.body_pos.copy())
            dump(RUN/(stem+'_initial'),dict(packet=packet,state=state,pixels=world.images(),rng=world.rng.bit_generator.state))
            task=TaskHold();task.observe(0,joint(state),initial=True);states=[state];live_actions=[];plans=[]
            sweeps=0;reason=None;last_action=None
            try:
                while task.outcome=='RUNNING' and len(live_actions)<1000:
                    if task.first_hit is not None:
                        path=np.asarray([last_action],np.float32)
                    else:
                        if sweeps>=25:reason='RESOURCE_CENSORED';break
                        b.charge('sweeps');truth=world.record(world.live);paths=geometry.paths(truth,unit['root']+sweeps*100003,config)
                        if len(paths)!=48:raise ValueError('Fixed48candidate contract differs')
                        chosen=None;trials=[];live_before=world.live.__getstate__();model_before=world.model.__getstate__();rng_before=str(world.rng.bit_generator.state)
                        for candidate,path in enumerate(paths):
                            key=stem+'_sweep_'+str(sweeps)+'_trial_'+str(candidate);b.begin_trial(key,len(path));world.copy_live_to_trial()
                            records=[world.record(world.trial)]
                            for action in path:records.append(world.step(world.trial,action,'trial'))
                            if world.live.__getstate__()!=live_before or world.model.__getstate__()!=model_before or str(world.rng.bit_generator.state)!=rng_before:
                                raise ValueError('Trial polluted live/model/RNG state')
                            cost=geometry.score(records[-1],truth['target_xy'],truth['target_yaw'],len(path))
                            dump(RUN/'trials'/key,dict(path=path,records=records,cost=cost,candidate=candidate,sweep=sweeps))
                            b.finish_trial();trials.append(dict(stem='trials/'+key,cost=cost,controls=len(path)))
                            if chosen is None or cost<chosen['cost']:chosen=dict(path=path.copy(),cost=cost,candidate=candidate)
                        write(RUN/(stem+'_sweep_'+str(sweeps)+'.json'),dict(trials=trials,selected=chosen['candidate'],rule='Firststrictminimumoriginalscore'))
                        plans.append(stem+'_sweep_'+str(sweeps)+'.json');sweeps+=1;path=chosen['path']
                    for action in path:
                        if len(live_actions)>=1000:break
                        state=world.step(world.live,action,'live');pixels=world.images();live_actions.append(action.copy());states.append(state)
                        save_step(stem,len(live_actions),state,action,pixels);last_action=action.copy()
                        task.observe(len(live_actions),joint(state))
                        if task.outcome!='RUNNING' or task.first_hit is not None:break
                    write(RUN/'STATUS.json',dict(status='RUNNING',key=unit['key'],controls=len(live_actions),firsthit=task.first_hit,hold=task.held_controls,completed_units=len(rows)),replace=True)
            except ResourceCensored:reason='RESOURCE_CENSORED'
            if reason:task.outcome=reason
            if task.outcome=='RUNNING':task.outcome='TASK_FAIL'
            replay_ok=False;replay_checks=[]
            if task.outcome=='FIRST_HIT_AND_HOLD_PASS':
                world.restore_initial_trial(packet)
                for index,(action,expected) in enumerate(zip(live_actions,states[1:])):
                    state=world.step(world.trial,action,'replay');checks=replay_errors(expected,state)
                    save_step(stem+'_replay',index+1,state,action)
                    if not all(value['passed'] for value in checks.values()) or joint(expected)!=joint(state):raise ValueError('Scientific numericreplay transition/predicate differs')
                    replay_checks.append(checks)
                replay_ok=True
            row=dict(key=unit['key'],root=unit['root'],condition=unit['condition'],outcome=task.outcome,first_hit=task.first_hit,
                held_controls=task.held_controls,controls=len(live_actions),replay_ok=replay_ok,
                label_qualified=task.outcome=='FIRST_HIT_AND_HOLD_PASS' and replay_ok,
                initial_fingerprint=initial_hash,plans=plans)
            dump(RUN/(stem+'_trajectory'),dict(states=states,actions=live_actions,replay_checks=replay_checks))
            write(RUN/(stem+'_receipt.json'),row);rows.append(row)
            if reason=='RESOURCE_CENSORED':
                for pending in c['units'][number+1:]:rows.append(dict(key=pending['key'],root=pending['root'],condition=pending['condition'],outcome='RESOURCE_CENSORED',first_hit=None,controls=0,held_controls=0,replay_ok=False,label_qualified=False,not_run=True))
                break
        if b.tx.state['pending'] is not None:raise ResourceCensored('Uncommitted bounded transaction retained UNKNOWN; no further actions')
        b.persist('CAPTURE_COMPLETE');b.close()
        result=dict(status='CAPTURE_COMPLETE_PENDING_CPU_AUDIT',contract_digest=c['digest'],owner=token,rows=rows,
            candidate_exit=screen_exit(rows),used=b.used,completed_physics=b.completed_physics,qualification_elapsed_s=read(RUN/'QUALIFICATION.json')['actual_qualification_elapsed_s'],science_elapsed_s=time.monotonic()-b.science_start)
        write(RUN/'RAW_RESULT.json',result)
        write(RUN/'RAW_MANIFEST.json',dict(contract_digest=c['digest'],files={str(p.relative_to(RUN)):hashlib.sha256(p.read_bytes()).hexdigest() for p in RUN.rglob('*') if p.is_file() and p.name not in ('owner.json','STATUS.json','BUDGET.json')}))
    except BaseException as exc:
        if reserved:
            write(RUN/'ERROR.json',dict(type=type(exc).__name__,message=str(exc),active=active,status='RESOURCE_CENSORED_INCOMPLETE' if isinstance(exc,ResourceCensored) else 'INCOMPLETE_NO_REPLAY'))
            write(RUN/'PARTIAL_ROWS.json',rows)
            if b:b.persist('INCOMPLETE')
        else:write(REPORT/('INITIALIZATION_REFUSAL_'+str(time.time_ns())+'.json'),dict(message=str(exc),native_started=False))
        raise
    finally:
        try:
            if world:world.close()
            if b:b.close()
        finally:
            if owned:
                if lock.exists() and read(lock)==token:lock.unlink()
                if (RUN/'owner.json').exists() and read(RUN/'owner.json')==token:(RUN/'owner.json').unlink()
            if timer:timer.cancel()
