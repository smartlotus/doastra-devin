"""Existing atomic-unit protocol with alternating complete live checkpoints."""
import hashlib
import zipfile
import numpy as np
from research.skill_recovery import common
from . import native

TRACE=('block_xy','target_xy','ee_xy','joint_state','dxy','yaw_error_deg','signed_yaw_error_deg','block_yaw','target_yaw','block_z','mocap_xy')


def trace_arrays(states,integrations,actions):
    data={n:np.asarray([s[n] for s in states]) for n in TRACE}
    data.update(integration=np.asarray(integrations),action_xy=np.asarray(actions,dtype=np.float32).reshape(-1,2))
    return data


def save_checkpoint(run,c,case,packet,state,trace):
    row=dict(state,contract_digest=c['digest'],case_key=case['key'],step=packet['current_step'])
    key=hashlib.sha256(case['key'].encode()).hexdigest()+':'+str(row['revision']%2)
    data=native.arrays(packet)
    for n,v in trace.items():
        if n=='action_xy':a=np.asarray(v,dtype=np.float32).reshape(-1,2)
        elif n=='trial_key':a=np.asarray(v,dtype='<U200')
        elif n=='trial_lane':a=np.asarray(v,dtype=np.int64)
        else:a=np.asarray(v)
        data['trace_'+n]=a
    common.episode_unit(run,'checkpoints',key,row=row,arrays=data)


def load_checkpoint(run,c,case):
    good=[];errors=[]
    for slot in (0,1):
        key=hashlib.sha256(case['key'].encode()).hexdigest()+':'+str(slot)
        try:
            saved=common.episode_unit(run,'checkpoints',key)
            if saved is None:continue
            row,data=saved
            if (row['contract_digest']!=c['digest'] or row['case_key']!=case['key']
                or row['revision']%2!=slot):raise ValueError('foreign checkpoint')
            packet=native.from_arrays(data);trace={n[6:]:data[n] for n in data if n.startswith('trace_')}
            count=packet['current_step']-case['cut_step']
            if (packet['current_step']!=row['step'] or not 0<=count<1000-case['cut_step']
                or len(trace['action_xy'])!=count or len(trace['integration'])!=count+1
                or not np.array_equal(trace['integration'][-1],packet['integration'])):
                raise ValueError('checkpoint native/trajectory cursor differs')
            good.append((row,packet,trace))
        except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile) as exc:errors.append(str(exc))
    if not good:
        if errors:raise native.TechnicalError('no valid checkpoint: '+'; '.join(errors))
        return None
    return max(good,key=lambda x:x[0]['revision'])
