"""Finite8control-time history model and causal buffer/index rules."""
from pathlib import Path
from collections import deque
import numpy as np


def history_positions(anchor):
    return [max(0,int(anchor)+lag) for lag in range(-7,1)]


def restrict_to_short_history(history):
    """Same8tokens/compute, only the original two consecutive frames' information."""
    import torch
    if isinstance(history,np.ndarray):
        return np.concatenate([np.repeat(history[...,-2:-1,:],7,axis=-2),history[...,-1:,:]],axis=-2)
    return torch.cat([history[:,-2:-1].expand(-1,7,-1),history[:,-1:]],dim=1)


def build(seed):
    import torch
    from research.skill_recovery import teacher_feature_bridge as bridge
    class HistoryHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.memory=torch.nn.GRU(133,64,batch_first=True,num_layers=1,dropout=0.)
            self.action=bridge.build_head(197,{'head':{'hidden':256}})
        def forward(self,x):
            if x.ndim!=3 or x.shape[1:]!=(8,133):raise ValueError('Finite8frame/133feature input required')
            _,last=self.memory(x) # implicit zeros, never persist hidden state across queries
            return self.action(torch.cat([x[:,-1],last[0]],dim=-1))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model=HistoryHead()
    assert sum(p.numel() for p in model.parameters())==158796
    return model


class ObservationBuffer:
    """Copies existing control observations; never calls render/get_observation."""
    def __init__(self):self.reset()
    def reset(self):self.frames=deque(maxlen=8);self.features={};self.current=-1
    def observe(self,frame):
        from research.skill_recovery import common
        self.current+=1
        saved={k:np.array(frame[k],copy=True) for k in ('cam_top','cam_side')}
        saved.update({k:float(frame[k]) for k in common.STATE_NAMES})
        self.frames.append((self.current,saved))
        keep={i for i,_ in self.frames}
        self.features={i:v for i,v in self.features.items() if i in keep}
    def indices(self):
        if not self.frames:raise ValueError('No observation after reset')
        first=self.frames[0][0]
        return [max(first,self.current+lag) for lag in range(-7,1)]
    def available(self):return dict(self.frames)


def index_windows(preparation):
    """Use exact split/episode/frame identities, never query-strided fake history."""
    all_frames=[];offsets={};windows={};ids={}
    for split in preparation['splits']:
        name=split['split'];rows=[]
        for episode in split['records']:
            eid=episode['episode_id']
            for t in episode['frames']:
                offsets[name,eid,t]=len(all_frames)
                all_frames.append(dict(split=name,episode_id=eid,frame=t,folder=episode['folder']))
            for a in episode['anchors']:
                rows.append(dict(episode_id=eid,anchor=a,indices=[offsets[name,eid,t] for t in history_positions(a)]))
        windows[name]=rows;ids[name]=[r['episode_id'] for r in rows]
    assert len(all_frames)==6868 and len(windows['train'])==945 and len(windows['validation'])==223
    return all_frames,windows


def cpu_qualification():
    import torch,time,json,random
    from research import short01_act_smoke_20261017 as smoke
    torch.set_num_threads(2);start=time.monotonic();count=0;records=[]
    for source in (6101,6102):
        a,b=build(source),build(source)
        assert smoke.recursive_hash(a.state_dict())==smoke.recursive_hash(b.state_dict())
        x=torch.arange(2*8*133,dtype=torch.float32).reshape(2,8,133)/1000
        short=restrict_to_short_history(x)
        assert torch.equal(short[:,:7],x[:,-2:-1].expand(-1,7,-1)) and torch.equal(short[:,-1],x[:,-1])
        aa=a(short);bb=b(short);count+=4
        assert torch.equal(aa,bb)
        assert torch.equal(a(short),a(short));count+=4 # zero hidden state on every forward
        truth=torch.zeros((2,6,2));loss=torch.nn.functional.smooth_l1_loss(aa,truth,beta=.02);loss.backward()
        assert any(p.grad is not None and torch.count_nonzero(p.grad)>0 for p in a.memory.parameters())
        records.append(dict(source=source,paired_initialization=True,parameter_count=158796,repeated_short_rule=True,
            fresh_hidden_state=True,recurrent_gradient_nonzero=True))
    assert count==16 and not torch.cuda.is_initialized()
    # Prove max997encodingframes at H6query cadence; no extra inference after termination.
    encoded=set()
    for query in range(0,1000,6):encoded.update(history_positions(query))
    assert len(encoded)==997 and max(encoded)==996
    assert history_positions(0)==[0]*8 and history_positions(6)==[0,0,1,2,3,4,5,6]
    raw=ObservationBuffer()
    frame={'cam_top':np.zeros((2,2,3),dtype=np.uint8),'cam_side':np.ones((2,2,3),dtype=np.uint8)}
    from research.skill_recovery import common
    frame.update({k:0. for k in common.STATE_NAMES})
    for i in range(12):raw.observe(frame)
    assert raw.indices()==list(range(4,12))
    frame['cam_top'][:]=255
    assert raw.frames[-1][1]['cam_top'].max()==0 # no alias to mutable renderer buffers
    raw.reset();raw.observe(frame);assert raw.indices()==[0]*8
    return dict(status='PASS_CPU_HISTORY_INTERFACE',rows=records,synthetic_model_windows=count,
                max_encoded_frames_per1000actions=997,query_cadence=list(range(0,1000,6)),
                no_future_or_cross_episode_history=True,observation_buffers_copy_pixels=True,
                zero_cuda=True,measured_wall_s=time.monotonic()-start,
                limits='No GPU extraction/training or physical pause/resume test in this CPU fixture')
