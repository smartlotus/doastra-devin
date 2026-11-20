"""Teacher-only supervision over complete causal roll-in histories.

CPU interface qualification only; no training or dataset acceptance is implied.
Original30 and corrective rows can use the same view: teacher_start=0 is the
original uniform sampler, teacher_start>0 never labels a student error action.
"""
import numpy as np

from pathlib import Path
import sys
LAB=Path(__file__).resolve().parent
sys.path.insert(0,str(LAB/'src'))
from manipulation_lab.dataset import normalize,FEATURES
from manipulation_lab.control_memory import causal_channels,append_channels


class RecoveryFrameView:
    def __init__(self,rows,stats,*,chunk_size=16):
        if not rows or chunk_size!=16:raise ValueError('Frozen H16 nonempty view required')
        self.rows=rows;self.stats=stats;self.chunk_size=chunk_size
        self.memory=[]
        for row in rows:
            n=len(row['arrays']['action']);start=row['teacher_start']
            if not isinstance(start,int) or not 0<=start<n:raise ValueError('Invalid teacher-only start')
            action=np.asarray(row['arrays']['action'])
            if action.shape!=(n,4) or not np.isfinite(action).all() or (np.abs(action)>1).any():
                raise ValueError('Invalid executed history')
            mask=np.asarray(row['label_valid'])
            if mask.dtype.kind!='b':raise ValueError('Teacher label mask must contain real booleans')
            if mask.shape!=(n,) or not np.array_equal(mask,np.arange(n)>=start):
                raise ValueError('Student prefix cannot carry expert labels')
            state=np.asarray(row['arrays']['observation.state'])
            if state.shape!=(n+1,6) or not np.isfinite(state).all():
                raise ValueError('Invalid q timeline')
            goal=np.asarray(row['known_goal'])
            if goal.shape!=(2,) or not np.isfinite(goal).all():raise ValueError('Invalid known goal')
            for key in FEATURES[1:3]:
                pixels=row['arrays'][key]
                if pixels.ndim!=4 or pixels.shape[0]!=n+1 or pixels.shape[-1]!=3 or pixels.dtype!=np.uint8:
                    raise ValueError('Invalid RGB timeline')
            self.memory.append(causal_channels(action,mode='executed_target_v1',max_delta=.008))

    def sample(self,rng,batch_size):
        # Exactly the parent uniform draw pattern when every teacher_start is zero.
        return [(int(e),int(rng.integers(self.rows[e]['teacher_start'],len(self.rows[e]['arrays']['action']))))
                for e in rng.integers(len(self.rows),size=batch_size)]

    def batch(self,indices,device='cpu'):
        import torch
        result={key:[] for key in FEATURES}; result['action_is_pad']=[]
        memory=[]
        for e,t in indices:
            row=self.rows[e];data=row['arrays'];n=len(data['action'])
            if not row['teacher_start']<=t<n:raise ValueError('Supervision starts in student prefix')
            steps=t+np.arange(self.chunk_size);padded=steps>=n
            result['action'].append(data['action'][np.minimum(steps,n-1)])
            result['action_is_pad'].append(padded)
            result['observation.state'].append(np.r_[data['observation.state'][t],row['known_goal']])
            for key in FEATURES[1:3]:result[key].append(data[key][t].transpose(2,0,1))
            memory.append(self.memory[e][t])
        tensors={key:torch.as_tensor(np.asarray(value).copy(),device=device) for key,value in result.items()}
        return append_channels(normalize(tensors,self.stats,'goal_position_v1'),np.asarray(memory))
