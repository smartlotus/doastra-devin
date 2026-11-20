"""Existing primitive ranking/selection, with materialized float32 paths."""
import hashlib
import math
import numpy as np
from spatial.expert import contact_primitives,route_primitive,pose_cost


def paths(truth, seed, c):
    block=truth['block_xy'];goal=truth['target_xy'];mocap=truth['mocap_xy']
    yaw=truth['block_yaw'];gy=truth['target_yaw']
    candidates=contact_primitives(block,yaw,goal,gy,c)
    angle=math.atan2(math.sin(gy-yaw),math.cos(gy-yaw))
    def rank(pair):
        approach,end=pair;force=end-approach;force=force/max(np.linalg.norm(force),1e-9)
        contact=approach-block;torque=contact[0]*force[1]-contact[1]*force[0]
        return float(np.dot(goal-block,force))+.08*angle*torque-.015*np.linalg.norm(approach-mocap)
    ranked=sorted(candidates,key=rank,reverse=True);n=c['max_candidates']
    choice=ranked[:max(1,n//2)];remaining=ranked[max(1,n//2):]
    if remaining:
        rng=np.random.default_rng(seed)
        choice.extend(remaining[i] for i in rng.choice(len(remaining),min(n-len(choice),len(remaining)),replace=False))
    result=[np.asarray(route_primitive(mocap,block,a,b,c),dtype=np.float32) for a,b in choice]
    for path in result:
        if (path.ndim!=2 or path.shape[1]!=2 or not 1<=len(path)<=429 or not np.isfinite(path).all()
            or np.any(path<np.asarray(c['action_low'])-1e-7) or np.any(path>np.asarray(c['action_high'])+1e-7)):
            raise ValueError('bounded primitive path invalid')
        if np.linalg.norm(np.diff(np.vstack([mocap,path]),axis=0),axis=1).max()>c['max_action_delta']+1e-7:
            raise ValueError('primitive interpolation exceeds original action-speed bound')
    return result


def path_hash(path):return hashlib.sha256(np.ascontiguousarray(path).tobytes()).hexdigest()


def score(final,goal,goal_yaw,length):
    cost=pose_cost(final['block_xy'],final['block_yaw'],goal,goal_yaw)
    if final['block_z']<0 or final['block_z']>.08:cost+=1.
    return float(cost+length*1e-7)
