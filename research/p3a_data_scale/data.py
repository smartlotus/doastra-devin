"""Pure selection/sampling/stats, plus lazy per-frame ACT inputs without RGB duplication."""
from collections import OrderedDict
from pathlib import Path
import copy
import numpy as np

CONDITIONS=('home','target_x_p030')


def select_nested(attempts):
    if len(attempts)!=64 or any(row.get('unknown') or row.get('technical_error') or row.get('not_run') for row in attempts):
        raise ValueError('All64registeredattempts must have known technical outcomes')
    if len({row['root'] for row in attempts})!=64:
        raise ValueError('Each collection attempt must have a distinct registered root')
    if [row['condition'] for row in attempts]!=list(CONDITIONS)*32:
        raise ValueError('Frozen alternation/order differs')
    large=[];small=[]
    for condition in CONDITIONS:
        eligible=[row for row in attempts if row['condition']==condition and row['label_qualified']]
        if len(eligible)<24:raise ValueError('Per-condition24qualifieddemonstrations not established')
        large.extend(copy.deepcopy(eligible[:24]));small.extend(copy.deepcopy(eligible[:12]))
    if not {row['key'] for row in small}<={row['key'] for row in large}:raise ValueError('Nestedsubsetviolation')
    return small,large


class Sampler:
    """Condition→episode→legalanchor with separate frozen streams and equal total exposure."""
    def __init__(self,rows,seed):
        self.rows=rows;self.by_condition=[[i for i,row in enumerate(rows) if row['condition']==condition] for condition in CONDITIONS]
        if any(not indices for indices in self.by_condition):raise ValueError('Bothconditionsrequired')
        self.rngs=[np.random.default_rng(np.random.SeedSequence([seed,offset])) for offset in (201020,201021,201022)]
        self.exposure=np.zeros(len(rows),dtype=np.int64);self.condition_exposure=np.zeros(2,dtype=np.int64)
    def draw(self,count):
        conditions=self.rngs[0].integers(0,2,size=count)
        episode_uniform=self.rngs[1].random(count);anchor_uniform=self.rngs[2].random(count);samples=[]
        for condition,u,v in zip(conditions,episode_uniform,anchor_uniform):
            pool=self.by_condition[int(condition)];episode=pool[min(len(pool)-1,int(u*len(pool)))];n=self.rows[episode]['steps']
            if n<1:raise ValueError('Nolegalexecutedactionanchor')
            anchor=min(n-1,int(v*n));self.exposure[episode]+=1;self.condition_exposure[int(condition)]+=1
            samples.append((episode,anchor))
        return samples
    def state(self):
        return dict(rngs=[copy.deepcopy(r.bit_generator.state) for r in self.rngs],exposure=self.exposure.tolist(),condition_exposure=self.condition_exposure.tolist())
    def restore(self,state):
        for rng,value in zip(self.rngs,state['rngs']):rng.bit_generator.state=copy.deepcopy(value)
        self.exposure=np.asarray(state['exposure'],np.int64);self.condition_exposure=np.asarray(state['condition_exposure'],np.int64)


def base24_statistics(trajectories):
    if len(trajectories)!=24:raise ValueError('Statistics only frombase24')
    inputs=[];actions=[]
    for data in trajectories:
        a=np.asarray(data['action_xy'],np.float64);q=np.asarray(data['joint_state'],np.float64)
        if a.ndim!=2 or a.shape[1]!=2 or q.shape!=(len(a)+1,5) or not len(a):raise ValueError('Unpaddedexecutedrowidentity')
        if not np.isfinite(a).all() or not np.isfinite(q).all():raise ValueError('NonfiniteSource')
        inputs.append(q[:-1]);actions.append(a)
    stats={}
    for name,rows in [('state',inputs),('action',actions)]:
        values=np.concatenate(rows)
        stats[name]=dict(mean=values.mean(0).tolist(),std=np.maximum(values.std(0),1e-6).tolist(),count=len(values),source='Nestedbase24executedunpaddingtrainrows;terminalobservationexcluded')
    stats['images']=dict(mean=[.485,.456,.406],std=[.229,.224,.225],source='FixedImageNetpretrainedbackboneprocessor,notrefit')
    return stats


class Dataset:
    def __init__(self,rows,stats,max_cached_frames=128):
        from research.matched_labeler.verify import evidence
        self.rows=rows;self.stats=stats;self.evidence=evidence;self.cache=OrderedDict();self.limit=max_cached_frames
        self.arrays=[]
        for row in rows:
            trace,_=evidence(Path(row['run'])/(row['stem']+'_trajectory'))
            states=trace['states'];actions=np.asarray(trace['actions'],np.float32)
            self.arrays.append(dict(action_xy=actions,joint_state=np.stack([state['joint_state'] for state in states])))
            if len(actions)!=row['steps']:raise ValueError('Selectedtrajectoryactioncountdiffers')
    def pixels(self,episode,t):
        key=(episode,t)
        if key in self.cache:
            value=self.cache.pop(key);self.cache[key]=value;return value
        row=self.rows[episode];base=Path(row['run'])
        if t==0:item,_=self.evidence(base/(row['stem']+'_initial'))
        else:item,_=self.evidence(base/'steps'/(row['stem']+'_'+str(t).zfill(4)))
        value=item['pixels'];self.cache[key]=value
        while len(self.cache)>self.limit:self.cache.popitem(last=False)
        return value
    def batch_numpy(self,indices):
        from research.short01_act_data_20261017 import observation_numpy,action_window,normalize
        out={key:[] for key in ['observation.images.cam_top','observation.images.cam_side','observation.state','action','action_is_pad']}
        for episode,t in indices:
            data=self.arrays[episode];n=self.rows[episode]['steps']
            if not 0<=t<n:raise ValueError('Terminal/futureobservationnotalegalanchor')
            obs=observation_numpy(self.pixels(episode,t),data['joint_state'][t],self.stats)
            for key,value in obs.items():out[key].append(value)
            actions,pad=action_window(data['action_xy'],t,n)
            out['action'].append(normalize(actions,self.stats['action']));out['action_is_pad'].append(pad)
        return {key:np.stack(value) for key,value in out.items()}
    def batch(self,indices,device):
        import torch
        return {key:torch.from_numpy(value).to(device) for key,value in self.batch_numpy(indices).items()}
