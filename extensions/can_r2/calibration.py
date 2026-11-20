"""Frozen 14-condition command algebra; no simulator or policy imports."""
import math
import numpy as np


def conditions():
    rows=[]
    for dimension in range(6):
        for sign in (-1.,1.):
            action=np.zeros(7,dtype=np.float64);action[dimension]=sign
            rows.append(dict(id=('xyz'[dimension] if dimension<3 else 'rot_'+'xyz'[dimension-3])+('_negative' if sign<0 else '_positive'),action=action.tolist()))
    for sign in (-1.,1.):
        action=np.zeros(7,dtype=np.float64);action[6]=sign
        rows.append(dict(id='gripper_'+('open' if sign<0 else 'close'),action=action.tolist()))
    return rows


def expected(action, position, orientation, gripper_memory, speed=.2):
    action=np.asarray(action,dtype=np.float64)
    position=np.asarray(position,dtype=np.float64);orientation=np.asarray(orientation,dtype=np.float64)
    if action.shape!=(7,) or not np.isfinite(action).all():raise ValueError('Finite7D action required')
    scaled=np.clip(action[:6],-1.,1.)*np.array([.05,.05,.05,.5,.5,.5])
    angle=float(np.linalg.norm(scaled[3:]));rotation=np.eye(3)
    if angle:
        x,y,z=scaled[3:]/angle
        skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        rotation=rotation+math.sin(angle)*skew+(1-math.cos(angle))*(skew@skew)
    command_gripper=np.clip(np.asarray(gripper_memory)+np.array([-1.,1.])*speed*np.sign(action[6]),-1.,1.)
    return dict(position=position+scaled[:3],orientation=rotation@orientation,
                formatted_gripper=command_gripper,scaled_arm=scaled)


def command_bound(reference, kind='position'):
    # Exact accepted quat2mat explicitly casts to float32 before normalization
    # and products. Rotation therefore needs its source-imposed precision bound.
    # These are command-algebra envelopes, never physics/replay tolerances.
    if kind=='rotation':
        return float(256*np.finfo(np.float32).eps*max(1.,float(np.linalg.norm(reference,ord=np.inf))))
    if kind not in ('position','gripper'):raise ValueError('Explicit command field required')
    return float(1024*np.finfo(np.float64).eps*max(1.,float(np.max(np.abs(reference)))))


def check(actual, reference, kind='position'):
    actual=np.asarray(actual);reference=np.asarray(reference)
    if actual.shape!=reference.shape or not np.isfinite(actual).all():return False
    return bool(np.max(np.abs(actual-reference),initial=0.)<=command_bound(reference,kind))
