"""Committed fixed-path trials; only complete valid candidates are ranked."""
import numpy as np
from research.skill_recovery import common
from research.teacher_state_effect.branch import integration
from . import native,geometry
from .storage import trace_arrays


def trial(run,c,case,world,history,ledger,key,path,*,qualification=False):
    path=np.asarray(path)
    if path.ndim!=2 or path.shape[1]!=2 or not 1<=len(path)<=429 or path.dtype!=np.float32 or not np.isfinite(path).all():
        raise native.TechnicalError('finite float32 trial path required')
    live_hash=native.fingerprint(world.backend,history)
    identity=dict(contract_digest=c['digest'],case_key=case['key'],step=int(world.env.current_step),
                  live_fingerprint=live_hash,path_sha256=geometry.path_hash(path))
    ledger.reconcile_pending();saved=common.episode_unit(run,'trials',key)
    if saved is not None:
        row,a=saved
        if any(row.get(n)!=v for n,v in identity.items()) or not np.array_equal(a['action_xy'],path):
            raise native.TechnicalError('cached trial changed full state/path identity')
        return row,a
    ledger.begin_trial(key,identity,len(path),qualification)
    row=dict(ledger.state['pending_trial']['row'])
    data=world.trial();states=[world.truth(data)];integrations=[integration(world.backend,data)]
    actions=[];substeps=[0];invalid=None
    def counted():substeps[0]+=1
    try:
        for action in path:
            world.advance(data,action,counted)
            states.append(world.truth(data));integrations.append(integration(world.backend,data));actions.append(action.copy())
    except native.InvalidPhysics as exc:invalid=str(exc)
    if native.fingerprint(world.backend,history)!=live_hash:
        raise native.TechnicalError('trial physics mutated live complete state/model/wrapper/input')
    actual=substeps[0]//50
    row.update(status='INVALID_TRIAL' if invalid else 'COMPLETE',completed_controls=actual,
        completed_substeps=substeps[0],finite_trace_controls=len(actions),error=invalid,
        cost=None if invalid else geometry.score(states[-1],states[0]['target_xy'],states[0]['target_yaw'],len(path)))
    a=trace_arrays(states,integrations,actions)
    if invalid:
        a['invalid_qpos']=data.qpos.copy();a['invalid_qvel']=data.qvel.copy()
    # Cache the entire fixed path even if a nonfinite candidate stopped early.
    a['finite_executed_actions']=a.pop('action_xy');a['action_xy']=path.copy()
    common.episode_unit(run,'trials',key,row=row,arrays=a)
    ledger.reconcile_pending()
    return row,a


def sweep_paths(run,c,case,world,history,state):
    key=case['key']+'|sweep|'+str(state['sweep'])
    identity=dict(contract_digest=c['digest'],case_key=case['key'],step=int(world.env.current_step),
        live_fingerprint=native.fingerprint(world.backend,history),sweep=state['sweep'],
        seed=int(case['key'].split('|')[-1])+state['sweep']*100003)
    saved=common.episode_unit(run,'sweeps',key)
    if saved is None:
        paths=geometry.paths(world.truth(),identity['seed'],c['expert'])
        offsets=np.cumsum([0]+[len(p) for p in paths],dtype=np.int64)
        common.episode_unit(run,'sweeps',key,row=identity,
            arrays=dict(paths=np.concatenate(paths),offsets=offsets))
        saved=common.episode_unit(run,'sweeps',key)
    row,a=saved
    if row!=identity or a['paths'].dtype!=np.float32 or a['paths'].shape[1:]!=(2,):
        raise native.TechnicalError('cached candidate order/sweep identity changed')
    offsets=a['offsets']
    if (offsets.ndim!=1 or len(offsets)!=49 or offsets[0]!=0 or offsets[-1]!=len(a['paths'])
        or np.any(np.diff(offsets)<1) or np.any(np.diff(offsets)>429)):
        raise native.TechnicalError('invalid cached candidate path boundaries')
    return key,[a['paths'][start:end].copy() for start,end in zip(offsets[:-1],offsets[1:])]


def select(run,c,case,world,history,state,ledger,show):
    key,paths=sweep_paths(run,c,case,world,history,state)
    ledger.boundary()
    ledger.reserve_sweep(key)
    best=None
    for i,path in enumerate(paths):
        ledger.boundary();trial_key=key+'|'+str(i)
        row,a=trial(run,c,case,world,history,ledger,trial_key,path)
        state['candidate_cursor']=i+1
        show(i+1,len(paths))
        if row['status']=='COMPLETE' and (best is None or row['cost']<best[0]):best=(row['cost'],trial_key,a)
        ledger.boundary()
    if best is None:raise native.TechnicalError('no finite complete candidate; not a scientific task failure')
    state.update(phase='live',selected_trial=best[1],path_offset=0,candidate_cursor=48)
    return best[1],best[2]
