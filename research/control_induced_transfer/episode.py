"""Shared H6 continuation loop; source selection sees only Control prefixes."""
from collections import deque
import copy
import numpy as np
from research.teacher_state_effect.branch import integration,truth
from research.skill_recovery import common
from research.p1_closeout.runtime import progress
from .native_entry import capture,arrays as entry_arrays
from .protocol import first_entry
from .runtime import prediction,commit


def execute(backend,student,window,ledger,*,unit_key,endpoint_sha,root_seed,purpose=None,stop_step=1000,camera_rule=None):
    env=backend.env;start=int(env.current_step)
    if start%6 or not start<stop_step<=1000 or len(window)!=2:raise ValueError('legal H6 entry and absolute horizon required')
    env.max_steps=1000;history=deque(copy.deepcopy(window),maxlen=2)
    states=[truth(backend,history[-1])];native=[integration(backend)];actions=[];proposals=[];query_steps=[]
    cut=None;success=bool(states[0]['dxy']<=.015 and states[0]['yaw_error_deg']<=5)
    if success and start:raise ValueError('branch entry already successful')
    while not success and env.current_step<stop_step:
        step=int(env.current_step)
        if purpose is not None and cut is None:
            if start!=0:raise ValueError('Control source selection starts at root only')
            entry=first_entry(np.asarray([s['block_xy'] for s in states]),np.asarray([s['dxy'] for s in states]),
                              np.asarray([s['yaw_error_deg'] for s in states]),purpose=purpose)
            if entry:
                if entry['step']!=step:raise ValueError('missed first eligible Control boundary')
                cut=capture(backend,history,pending_actions=0)
                commit(ledger.run,'cuts',unit_key,dict(entry,root_seed=root_seed,
                    contract_digest=ledger.state['contract_digest']),entry_arrays(cut))
        key=unit_key+'|'+str(step)
        proposal=prediction(ledger.run,ledger,student,backend,list(history),key,endpoint_sha,camera_rule)
        proposals.append(proposal);query_steps.append(step)
        for action in proposal[:min(6,stop_step-step)]:
            ledger.reserve('controls')
            obs,_,terminated,truncated,_=env.step(action)
            current=truth(backend,obs);success=current['dxy']<=.015 and current['yaw_error_deg']<=5
            if bool(terminated)!=bool(success):raise ValueError('original task predicate differs')
            if truncated and not success and env.current_step!=1000:raise ValueError('premature task truncation')
            if not np.array_equal(env.data.mocap_pos[env.mocap_id,:2].astype(np.float32),action):raise ValueError('actual mocap target differs')
            history.append(copy.deepcopy(obs));states.append(current);native.append(integration(backend));actions.append(action.copy())
            if success or truncated:break
        progress(ledger.run,purpose or 'paired continuation',unit=unit_key,
            episode_step=int(env.current_step),pause_requested=(ledger.run/'STOP').exists() or (common.ROOT/'STOP').exists(),
            pause_boundary='finish this bounded work unit; committed units are skipped on resume')
        if success:break
        if env.current_step>=1000:break
    data={k:np.asarray([s[k] for s in states]) for k in ('block_xy','target_xy','ee_xy','joint_state','dxy','yaw_error_deg','signed_yaw_error_deg')}
    data.update(integration=np.asarray(native),action_xy=np.asarray(actions,dtype=np.float32).reshape(-1,2),
                predicted_chunks=np.asarray(proposals,dtype=np.float32).reshape(-1,6,2),replan_steps=np.asarray(query_steps,dtype=np.int64))
    n=len(actions);hits=np.flatnonzero((data['dxy']<=.015)&(data['yaw_error_deg']<=5))
    if bool(len(hits))!=success or (len(hits) and hits[0]!=n):raise ValueError('not stopped at first simultaneous success')
    row={'contract_digest':ledger.state['contract_digest'],'root_seed':int(root_seed),'endpoint_sha256':endpoint_sha,
         'start_step':start,'last_step':int(env.current_step),'controls':n,'success':bool(success),
         'query_count':len(proposals),'cut_step':cut['current_step'] if cut else None,'valid':True}
    return row,data
