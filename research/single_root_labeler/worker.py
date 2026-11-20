"""One prospective finite worker; source and all failed/unknown attempts retained."""
import copy
import hashlib
import math
import os
import shutil
import threading
import time
import numpy as np
from research.matched_labeler import snapshot
from research.matched_labeler.packet import dump,load
from research.matched_labeler.budget import read
from research.bounded_evidence_io import write_json as write
from .config import ROOT,PLAN,RUN,REPORT,load_contract
from .budget import Budget,Exhausted
from .rules import CutSelector,live_path_take,final_exit


def check_authority(c):
    a=read(PLAN/'EXECUTION_SCOPE.json')
    if a.get('scope')!='SINGLE_UNOPENED_ROOT_ONLY' or a.get('contract_digest')!=c['digest'] or a.get('authorized') is not True:
        raise PermissionError('Science scope is not bound to current human standing authority')


def execute():
    c=load_contract();check_authority(c)
    from spatial.runtime import check_runtime
    check_runtime()
    import psutil
    if psutil.virtual_memory().available<2*1024**3 or shutil.disk_usage(ROOT).free<c['disk_floor_bytes']+c['output_cap_bytes']:
        raise RuntimeError('RAM/disk resources insufficient before native work')
    from research.q1_sync.admission import check_admission
    capacity=check_admission()
    if min(s['free_mib'] for s in capacity['samples'])<2048:raise RuntimeError('Teacher+renderer capacity insufficient')
    token=dict(pid=os.getpid(),created=psutil.Process().create_time(),run=str(RUN),contract_digest=c['digest'])
    lock=ROOT/'.runtime/campaign.lock';owned=reserved=False;runtime=None;ledger=None;timer=None
    prefix_rows=[];branch_rows=[];cut_rows=[];selected_roots=set();initials={}
    active_unit=None
    try:
        write(lock,token);owned=True
        if ROOT.resolve() not in RUN.resolve().parents:raise ValueError('Run path escapes workspace')
        RUN.mkdir(parents=True,exist_ok=False);reserved=True
        write(RUN/'owner.json',token);write(RUN/'RESOURCE_ADMISSION.json',capacity)
        ledger=Budget(RUN,c)
        def deadline():
            try:write(RUN/'DEADLINE.json',dict(status='INCOMPLETE_WALL_NO_REPLAY',owner=token))
            finally:os._exit(124)
        timer=threading.Timer(c['worker_compute_wall_cap_s'],deadline);timer.daemon=True;timer.start()
        from .runtime import Runtime
        runtime=Runtime(ledger).open();backend=runtime.backend;env=backend.env;torch=runtime.torch
        write(RUN/'GPU_IDENTITY.json',runtime.gpu)
        dump(RUN/'teacher_constructor_rng',runtime.constructor_rng,torch)
        names=['T_block','T_sign','Fixed_Jaw'];body_ids=[int(env.model.body(n).id) for n in names]
        def trial_truth(data):
            block,goal,ee=body_ids
            by=math.atan2(data.xmat[block,3],data.xmat[block,0]);gy=math.atan2(data.xmat[goal,3],data.xmat[goal,0])
            return dict(block_xy=data.xpos[block,:2].copy(),target_xy=data.xpos[goal,:2].copy(),
                block_yaw=by,target_yaw=gy,dxy=float(np.linalg.norm(data.xpos[block,:2]-data.xpos[goal,:2])),
                yaw_error_deg=abs(float(np.degrees(np.arctan2(np.sin(by-gy),np.cos(by-gy))))),
                ee_xy=data.xpos[ee,:2].copy(),mocap_xy=data.mocap_pos[env.mocap_id,:2].copy(),block_z=float(data.xpos[block,2]))
        def record_state():
            truth=backend.truth(runtime.obs)
            return dict(truth=truth,integration=snapshot.integration(backend),qpos=env.data.qpos.copy(),
                observation=copy.deepcopy(runtime.obs),absolute_step=int(env.current_step),sim_time=float(env.data.time))
        def save_progress(stage,**more):
            write(RUN/'STATUS.json',dict(status='RUNNING',stage=stage,completed_prefixes=len(prefix_rows),
                registered_prefixes=2,cuts=len(cut_rows),completed_branches=len(branch_rows),**more),replace=True)
        def trace_start(role,key):
            states=[record_state()];actions=[];queries=[]
            def sink(metadata):
                queries.append(dict(at_local_control=len(actions),absolute_step=int(env.current_step),
                    query_count=metadata['query_count'],raw16=metadata['raw16'].detach().cpu().numpy().copy(),
                    served6=metadata['served6'].detach().cpu().numpy().copy(),
                    actual_input_history=copy.deepcopy(runtime.history)))
            runtime.query_sink=sink
            return dict(role=role,key=key,states=states,actions=actions,queries=queries)
        def push(trace,action):
            truth,hit,truncated=runtime.step(action)
            trace['actions'].append(np.asarray(action,dtype=np.float32).copy());trace['states'].append(record_state())
            ledger.commit_control(dict(action=trace['actions'][-1],state=trace['states'][-1],trace_key=trace['key'],local_control=len(trace['actions'])-1))
            return truth,hit,truncated
        def persist_trace(stem,trace,row):
            dump(RUN/stem,trace)
            write(RUN/(stem+'_receipt.json'),dict(contract_digest=c['digest'],**row,
                trace_stem=stem,trace_json_sha256=hashlib.sha256((RUN/(stem+'.json')).read_bytes()).hexdigest(),
                trace_npz_sha256=hashlib.sha256((RUN/(stem+'.npz')).read_bytes()).hexdigest()))
            ledger.tick(storage=True)
        def restored_trace(packet,root,controller,stem):
            ledger.stage=stem
            def actual(obs):dump(RUN/(stem+'_actual_entry'),obs)
            runtime.restore(packet,actual)
            if not np.array_equal(snapshot.integration(backend),packet['integration']):raise ValueError('Science branch entry differs')
            if snapshot.identity(snapshot.controller_state(backend,runtime.metadata),torch)!=snapshot.identity(packet['controller'],torch):
                raise ValueError('Science branch controller queue/RNG cursor differs')
            return trace_start(controller,str(root)+'|'+controller)
        def teacher_branch(packet,root,stem):
            trace=restored_trace(packet,root,'teacher',stem);hit=False;reason='CONTROL_CAP'
            for _ in range(120):
                if env.current_step>=1000:reason='ABSOLUTE_HORIZON';break
                ledger.stage=stem
                action=runtime.action();_,hit,truncated=push(trace,action)
                if hit:reason='FIRST_JOINT_HIT';break
                if truncated:reason='ABSOLUTE_HORIZON';break
            row=dict(root=root,controller='teacher',valid=True,success=hit,controls=len(trace['actions']),
                     entry_step=packet['wrapper']['current_step'],last_step=int(env.current_step),reason=reason,
                     cut_native_sha256=packet['native_sha256'],initial_rng_sha256=snapshot.identity(packet['rng'],torch))
            persist_trace(stem,trace,row);branch_rows.append(dict(row,stem=stem));save_progress(stem)
        def primitive_branch(packet,root,stem):
            from research.privileged_native_cut import geometry
            from spatial.expert import expert_config
            trace=restored_trace(packet,root,'primitive',stem);hit=False;reason='CONTROL_CAP';sweep=0
            plan=None;cursor=0;selected_trial=None;selections=[];live_links=[]
            config=expert_config()
            while len(trace['actions'])<120 and env.current_step<1000:
                ledger.tick()
                if plan is None or cursor==len(plan):
                    if sweep>=4:reason='SWEEP_CAP';break
                    ledger.stage=stem+'|sweep|'+str(sweep);ledger.charge('planning_sweeps')
                    entry_state=snapshot.integration(backend);entry_native=env.data.__getstate__()
                    entry_rng=snapshot.rng_state(backend);rng_sha=snapshot.identity(entry_rng,torch)
                    truth=trial_truth(env.data)
                    paths=geometry.paths(truth,root+sweep*100003,config)
                    if len(paths)!=48:raise ValueError('Registered primitive candidate count differs')
                    sweep_stem=stem+'_sweep_'+str(sweep)
                    dump(RUN/(sweep_stem+'_paths'),dict(paths=paths,entry_integration=entry_state,
                        entry_native_sha256=hashlib.sha256(entry_native).hexdigest(),entry_rng_sha256=rng_sha))
                    best=None;trials=[]
                    for index,path in enumerate(paths):
                        key=sweep_stem+'_trial_'+str(index)
                        ledger.stage=key;ledger.begin_trial(key,len(path));runtime.trial_active=True
                        data=copy.copy(env.data)
                        if data.__getstate__()!=entry_native or not np.array_equal(snapshot.integration(backend,data),entry_state):
                            raise ValueError('Trial copy is not complete current native state')
                        integrations=[snapshot.integration(backend,data)];truths=[trial_truth(data)]
                        try:
                            for action in path:
                                ledger.tick()
                                data.mocap_pos[env.mocap_id,:2]=action
                                for _ in range(50):
                                    data.ctrl[env.act_ids]=data.qpos[env.act_ids]
                                    runtime.mj.mj_step(env.model,data)
                                current=trial_truth(data)
                                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():raise ValueError('Nonfinite primitive trial')
                                integrations.append(snapshot.integration(backend,data));truths.append(current)
                        finally:runtime.trial_active=False
                        if not np.array_equal(snapshot.integration(backend),entry_state) or env.data.__getstate__()!=entry_native:
                            raise ValueError('Trial mutated live native state')
                        if snapshot.identity(snapshot.rng_state(backend),torch)!=rng_sha:raise ValueError('Trial consumed teacher/live RNG')
                        cost=geometry.score(truths[-1],truth['target_xy'],truth['target_yaw'],len(path))
                        dump(RUN/key,dict(path=path,integration=np.stack(integrations),truth=truths,cost=cost,
                            root=root,sweep=sweep,candidate_index=index,entry_rng_sha256=rng_sha))
                        ledger.finish_trial();trials.append(dict(index=index,stem=key,cost=cost,controls=len(path)))
                        if best is None or cost<best['cost']:
                            best=dict(cost=cost,stem=key,index=index,path=path.copy(),integration=np.stack(integrations))
                    if best is None:reason='NO_FINITE_PATH';break
                    write(RUN/(sweep_stem+'_selection.json'),dict(root=root,sweep=sweep,trials=trials,
                        selected_candidate_index=best['index'],selected_trial=best['stem'],selected_cost=best['cost'],
                        rule='First strict minimum of all48complete candidates; fixed source score'))
                    selections.append(sweep_stem+'_selection.json')
                    plan=best['path'];predicted=best['integration'];selected_trial=best['stem'];cursor=0;sweep+=1
                count=live_path_take(len(plan),cursor,len(trace['actions']),int(env.current_step))
                if count<1:break
                ledger.stage=stem+'|live'
                for _ in range(count):
                    if not np.array_equal(snapshot.integration(backend),predicted[cursor]):raise ValueError('Selected trial/live entry differs')
                    action=plan[cursor];_,hit,truncated=push(trace,action);cursor+=1
                    live_links.append(dict(local_control=len(trace['actions'])-1,trial_stem=selected_trial,trial_lane=cursor-1))
                    if not np.array_equal(snapshot.integration(backend),predicted[cursor]):raise ValueError('Selected trial/live successor differs')
                    if hit:reason='FIRST_JOINT_HIT';break
                    if truncated:reason='ABSOLUTE_HORIZON';break
                save_progress(stem,live_controls=len(trace['actions']),sweeps=sweep)
                if hit or truncated:break
            trace['selected_live_links']=live_links;trace['selection_files']=selections
            row=dict(root=root,controller='primitive',valid=True,success=hit,controls=len(trace['actions']),
                entry_step=packet['wrapper']['current_step'],last_step=int(env.current_step),reason=reason,sweeps=sweep,
                cut_native_sha256=packet['native_sha256'],initial_rng_sha256=snapshot.identity(packet['rng'],torch))
            persist_trace(stem,trace,row);branch_rows.append(dict(row,stem=stem));save_progress(stem)
        for ordinal,unit in enumerate(c['prefixes']):
            active_unit=unit['key'];ledger.stage='prefix|'+active_unit
            stem='prefix_'+str(ordinal);runtime.reset(unit)
            trace=trace_start('prefix',unit['key']);selector=CutSelector(selected=unit['root'] in selected_roots)
            current=trace['states'][0]['truth'];initial_success=current['dxy']<=.015 and current['yaw_error_deg']<=5
            initial_hash=hashlib.sha256(env.data.qpos.tobytes()).hexdigest()
            if unit['condition']['id']=='home':
                if initial_hash in {value['qpos_sha256'] for value in initials.values()}:raise ValueError('New root initial physical fingerprint duplicates another new root')
                initials[unit['root']]=dict(qpos_sha256=initial_hash,block=current['block_xy'].copy(),target=current['target_xy'].copy())
            else:
                old=initials[unit['root']]
                if initial_hash!=old['qpos_sha256'] or not np.array_equal(current['block_xy'],old['block']):raise ValueError('Same-root prefix initial block/qpos changed')
                if not np.allclose(current['target_xy']-old['target'],[.03,0.],atol=1e-14,rtol=0):raise ValueError('Target-onlyX+30not applied')
            choose=selector.observe(current['dxy'],current['yaw_error_deg']);hit=bool(initial_success);packet=None
            reason='INITIAL_SUCCESS_INVALID' if initial_success else 'CONTROL_CAP'
            if not initial_success:
                for _ in range(400):
                    ledger.stage='prefix|'+unit['key']
                    action=runtime.action();current,hit,truncated=push(trace,action)
                    choose=selector.observe(current['dxy'],current['yaw_error_deg'])
                    if hit:reason='FIRST_JOINT_HIT';break
                    if choose:reason='PROSPECTIVE_CUT';break
                    if truncated:reason='ABSOLUTE_HORIZON';break
                    if len(trace['actions'])%24==0:save_progress('prefix',key=unit['key'],controls=len(trace['actions']))
            if choose:
                ledger.stage='capture_cut|'+unit['key'];packet=runtime.capture();selected_roots.add(unit['root'])
                packet_stem='cut_'+str(unit['root']);dump(RUN/packet_stem,packet,torch)
                packet,meta=load(RUN/packet_stem,torch)
                cut_rows.append(dict(root=unit['root'],prefix_key=unit['key'],absolute_step=int(env.current_step),
                    packet_stem=packet_stem,packet_fingerprint=meta['fingerprint'],native_sha256=packet['native_sha256']))
            row=dict(key=unit['key'],root=unit['root'],condition=unit['condition']['id'],registered=True,
                valid=not initial_success,initial_success=bool(initial_success),success=bool(hit),controls=len(trace['actions']),
                reason=reason,cut_selected=bool(choose),initial_qpos_sha256=initial_hash,
                initial_block_xy=trace['states'][0]['truth']['block_xy'].tolist(),initial_target_xy=trace['states'][0]['truth']['target_xy'].tolist())
            persist_trace(stem,trace,row);prefix_rows.append(dict(row,stem=stem));save_progress('prefix_complete')
            del trace
            if packet is not None:
                teacher_branch(packet,unit['root'],'branch_'+str(unit['root'])+'_teacher')
                primitive_branch(packet,unit['root'],'branch_'+str(unit['root'])+'_primitive')
        ledger.tick(storage=True)
        if ledger.pending_trial is not None:raise RuntimeError('Uncommitted trial at terminal state')
        if ledger.actual_python_steps['live']!=ledger.actual['live_physics'] or ledger.actual_python_steps['trial']!=ledger.actual['trial_physics']:
            raise ValueError('Actual Python substep counts differ from ledger')
        result=dict(status='SCIENCE_CAPTURE_COMPLETE_PENDING_CPU_AUDIT',contract_digest=c['digest'],owner=token,
            prefixes=prefix_rows,cuts=cut_rows,branches=branch_rows,
            candidate_scientific_exit=final_exit(len(prefix_rows),len(cut_rows),branch_rows),
            qualification_scope='Two-state first-hit witness only; no stable-hold/generalteacher/studentqualification',
            actual=ledger.actual,old_gates_changed=False,training=0)
        write(RUN/'CALL_EVENTS.json',ledger.events)
        write(RUN/'RAW_SCIENCE_RESULT.json',result)
        ledger.close()
        write(RUN/'RAW_MANIFEST.json',dict(contract_digest=c['digest'],files_sha256={str(p.relative_to(RUN)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in RUN.rglob('*') if p.is_file() and p.name not in ('owner.json','BUDGET.json','STATUS.json')}))
        ledger.persist('CAPTURE_COMPLETE');write(RUN/'STATUS.json',dict(status='CAPTURE_COMPLETE_PENDING_CPU_AUDIT'),replace=True)
    except BaseException as exc:
        if reserved:
            write(RUN/'ERROR.json',dict(status='INCOMPLETE_NO_REPLAY',type=type(exc).__name__,message=str(exc),active_unit=active_unit))
            write(RUN/'PARTIAL_SUMMARY.json',dict(prefixes=prefix_rows,cuts=cut_rows,branches=branch_rows,
                missing_units='Compare original2registeredprefixes; uncommitted work is UNKNOWN and never replayed'))
            if ledger:
                write(RUN/'PARTIAL_CALL_EVENTS.json',ledger.events);ledger.persist('INCOMPLETE')
        else:write(REPORT/('INITIALIZATION_REFUSAL_'+str(time.time_ns())+'.json'),dict(message=str(exc),native_work_started=False))
        raise
    finally:
        try:
            if runtime is not None:runtime.close()
            if ledger is not None:ledger.close()
        finally:
            if owned:
                if lock.exists() and read(lock)==token:lock.unlink()
                if (RUN/'owner.json').exists() and read(RUN/'owner.json')==token:(RUN/'owner.json').unlink()
            if timer is not None:timer.cancel()
