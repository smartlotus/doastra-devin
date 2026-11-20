"""Contiguous atomic H6 chunks and native end packets; no simulator construction."""
from copy import deepcopy
import numpy as np
from research.skill_recovery import common
from research.control_induced_transfer import native_entry
from research.privileged_native_cut import native
from research.rotation_reference.runner import query_data
from research.privileged_native_cut.storage import TRACE
from . import codec

def index(run,key):
    unit=common.episode_unit(run,'roll_index',key)
    return unit[0] if unit else None

def append_index(run,key):
    unit=common.episode_unit(run,'roll_chunks',key)
    if unit is None:raise ValueError('chunk receipt absent')
    row,_=unit;previous=index(run,row['case_key'])
    if previous and previous['last_key']==key:return previous
    if (previous['last_key'] if previous else None)!=row['previous_key']:
        raise ValueError('chunk does not extend the committed chain')
    keys=(previous['keys'] if previous else [])+[key]
    record=dict(contract_digest=row['contract_digest'],case_key=row['case_key'],last_key=key,
        last_step=row['last_step'],keys=keys)
    common.episode_unit(run,'roll_index',row['case_key'],row=record,arrays={})
    return record

def reconcile_live_index(ledger):
    p=ledger.state['pending_live']
    if p and p['stage']=='roll_chunks':
        if common.episode_unit(ledger.run,'roll_chunks',p['key']) is not None:append_index(ledger.run,p['key'])

def chunk(run,c,case,previous_key,start,states,integrations,actions,history,query_key,success):
    n=len(actions);end=native.capture(case['backend'],history)
    a={name:np.asarray([v[name] for v in states]) for name in TRACE}
    a.update(integration=np.asarray(integrations),action_xy=np.asarray(actions,np.float32).reshape(-1,2))
    packed=codec.pack(run,c,native_entry.arrays(end))
    a.update({'end__'+k:v for k,v in packed.items()})
    row=dict(contract_digest=c['digest'],case_key=case['key'],previous_key=previous_key,start_step=start,
        controls=n,last_step=start+n,query_key=query_key,success=bool(success))
    key=case['key']+'|chunk|'+str(start)
    # Full read-back verifies exact reconstruction before publishing this physical receipt.
    codec.unpack(run,c,packed)
    codec.commit(run,c,'roll_chunks',key,row,a);append_index(run,key)
    return row,a

def end_packet(a,run=None,c=None):
    raw={k[5:]:v for k,v in a.items() if k.startswith('end__')}
    return native_entry.from_arrays(codec.unpack(run,c or {},raw))

def joined(run,key,c):
    pointer=index(run,key)
    if pointer is None:return None
    pieces=[];rows=[];last=None
    for name in pointer['keys']:
        row,a=common.episode_unit(run,'roll_chunks',name)
        if 'storage' in c:codec.verify(run,c,{k[5:]:v for k,v in a.items() if k.startswith('end__')})
        if row['contract_digest']!=c['digest'] or row['case_key']!=key or row['previous_key']!=last:
            raise ValueError('foreign/noncontiguous physical chunks')
        if rows and row['start_step']!=rows[-1]['last_step']:raise ValueError('missing physical steps')
        if pieces and not np.array_equal(pieces[-1]['integration'][-1],a['integration'][0]):raise ValueError('native chunk boundary differs')
        rows.append(row);pieces.append(a);last=name
    output={name:np.concatenate([a[name] if i==0 else a[name][1:] for i,a in enumerate(pieces)]) for name in (*TRACE,'integration')}
    output['action_xy']=np.concatenate([a['action_xy'] for a in pieces])
    proposals=[];steps=[]
    for r in rows:
        qr,q=common.episode_unit(run,'queries',r['query_key'])
        if qr['contract_digest']!=c['digest'] or qr['step']!=r['start_step'] or not np.array_equal(q['prediction'][:r['controls']],pieces[len(proposals)]['action_xy']):
            raise ValueError('cached policy lanes do not match actual actions')
        proposals.append(q['prediction']);steps.append(r['start_step'])
    output.update(predicted_chunks=np.asarray(proposals,np.float32),replan_steps=np.asarray(steps,np.int64))
    return rows,output

def validate_rollout(c,case,row,a):
    n=len(a['action_xy']);start=case['start_step']
    if (row['contract_digest']!=c['digest'] or row['case_key']!=case['key'] or row['endpoint_sha256']!=case['endpoint_sha256']
        or row['controls']!=n or row['last_step']!=start+n or not 1<=n<=case['limit']-start):raise ValueError('rollout identity/count changed')
    if not np.array_equal(a['mocap_xy'][1:].astype(np.float32),a['action_xy']):raise ValueError('actual target differs from prediction')
    hits=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5)).tolist()
    if hits!=([n] if row['success'] else []) or (not row['success'] and start+n!=case['limit']):raise ValueError('incomplete or changed task termination')
    if row['phase'] in ('evaluation','retention') and not row['success'] and row['last_step']!=1000:raise ValueError('partial continuation cannot be failure')
    for name in (*TRACE,'integration','action_xy'):
        if not np.isfinite(a[name]).all():raise ValueError('nonfinite trajectory')

def expert_chunk(run,c,case,start,initial_history,new_frames,states,integrations,actions,trial_key,trial_lanes):
    """Real synchronized observations are written with the actual live block."""
    frames=[*deepcopy(initial_history),*deepcopy(new_frames)]
    encoded=[query_data([f,f]) for f in frames]
    a={name:np.asarray([v[name] for v in states]) for name in TRACE}
    a['physical_joint_state']=a.pop('joint_state')
    a.update({name:np.stack([v[name][0] for v in encoded]) for name in ('cam_top','cam_side','joint_state')})
    a.update(integration=np.asarray(integrations),action_xy=np.asarray(actions,np.float32).reshape(-1,2),
        trial_lanes=np.asarray(trial_lanes,np.int64))
    row=dict(contract_digest=c['digest'],case_key=case['key'],start_step=start,controls=len(actions),trial_key=trial_key)
    common.episode_unit(run,'expert_chunks',case['key']+'|live|'+str(start),row=row,arrays=a)
    return row,a

def expert_observations(run,c,case,trace):
    count=len(trace['action_xy']);cursor=0;frames=[]
    while cursor<count:
        unit=common.episode_unit(run,'expert_chunks',case['key']+'|live|'+str(case['cut_step']+cursor))
        if unit is None:raise ValueError('synchronized expert block absent')
        row,a=unit;n=row['controls']
        if row['contract_digest']!=c['digest'] or row['start_step']!=case['cut_step']+cursor or not 1<=n<=6:
            raise ValueError('expert capture cursor changed')
        if not np.array_equal(a['action_xy'],trace['action_xy'][cursor:cursor+n]):raise ValueError('captured expert actions differ')
        if not np.array_equal(a['integration'],trace['integration'][cursor:cursor+n+1]):raise ValueError('captured expert native path differs')
        raw={name:a[name] for name in ('cam_top','cam_side','joint_state')}
        if frames:
            for name in raw:
                if not np.array_equal(np.stack([f[name] for f in frames[-2:]]),raw[name][:2]):raise ValueError('expert visual history lost continuity')
        begin=0 if not frames else 2
        frames.extend({name:raw[name][i].copy() for name in raw} for i in range(begin,n+2));cursor+=n
    return {name:np.stack([f[name] for f in frames]) for name in ('cam_top','cam_side','joint_state')}
