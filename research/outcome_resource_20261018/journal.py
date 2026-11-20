"""Uncompressed shared-query journal and index-only replay serialization."""
from pathlib import Path
import copy
import hashlib
import os
import numpy as np
from research.outcome_refinement_20261018 import core

QUERY = np.dtype([('token','<f4',(266,)),('chunks','<f4',(6,2)),('step','<u2'),('rgb_sha','u1',(4,32))])
ROW = np.dtype([('query','<u4'),('next_query','<u4'),('joint','<f4',(5,)),('next_joint','<f4',(5,)),
                ('u','<f4',(2,)),('physical','<f4',(2,)),('proposed','<f4',(2,)),('reward','<f4'),('mask','<f4'),
                ('step','<u2'),('active','u1'),('terminated','u1'),('truncated','u1')])
NONE = np.iinfo(np.uint32).max


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


class Journal:
    def __init__(self,folder,arm,low,high,create=True):
        self.folder=Path(folder);self.arm=arm;self.low=np.asarray(low,np.float32);self.high=np.asarray(high,np.float32)
        if create:self.folder.mkdir(exist_ok=False)
        self.query_path=self.folder/'queries.bin';self.row_path=self.folder/'transitions.bin'
        self.queries=[];self.rows=[]
        if create:
            self.query_file=self.query_path.open('xb',buffering=0);self.row_file=self.row_path.open('xb',buffering=0)
        else:
            self.queries=list(np.fromfile(self.query_path,dtype=QUERY));self.rows=list(np.fromfile(self.row_path,dtype=ROW))
            self.query_file=self.query_path.open('ab',buffering=0);self.row_file=self.row_path.open('ab',buffering=0)

    def add_query(self,token,chunks,step,rgb_sha=None):
        v=np.zeros((),QUERY);v['token']=token;v['chunks']=chunks;v['step']=step
        if rgb_sha is not None:v['rgb_sha']=rgb_sha
        self.query_file.write(v.tobytes());os.fsync(self.query_file.fileno());self.queries.append(v.copy())
        return len(self.queries)-1

    def append(self,*,query,next_query,joint,next_joint,u,physical,proposed,reward,mask,step,active,terminated,truncated):
        if len(self.rows)>=128000:raise ValueError('Journal capacity exceeded')
        v=np.zeros((),ROW)
        for k,value in locals().copy().items():
            if k in ROW.names:v[k]=NONE if value is None else value
        self.row_file.write(v.tobytes());os.fsync(self.row_file.fileno());self.rows.append(v.copy())
        return len(self.rows)-1

    def get(self,index):
        r=self.rows[index];q=self.queries[int(r['query'])];step=int(r['step']);base=q['chunks'][step%6]
        x=core.observation(q['token'],r['joint'],base,step%6,step,self.arm,self.low,self.high)
        if int(r['next_query'])==NONE:
            if r['mask']!=0:raise ValueError('Missing nonterminal next query')
            nx=np.zeros(280,np.float32)
        else:
            nq=self.queries[int(r['next_query'])];ns=step+1
            nx=core.observation(nq['token'],r['next_joint'],nq['chunks'][ns%6],ns%6,ns,self.arm,self.low,self.high)
        return core.transition(x,nx,base,r['u'],r['physical'],float(r['reward']),float(r['mask']),
                               bool(r['terminated']),bool(r['truncated']),int(r['query']),None if int(r['next_query'])==NONE else int(r['next_query']))

    def reference(self):
        return dict(arm=self.arm,folder=str(self.folder),low=self.low.tolist(),high=self.high.tolist(),
                    queries=len(self.queries),rows=len(self.rows),query_sha256=sha(self.query_path),row_sha256=sha(self.row_path))

    def close(self):self.query_file.close();self.row_file.close()


class IndexedReplay:
    def __init__(self,journal):self.journal=journal;self.indices=[]
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):return self.journal.get(self.indices[index])
    def append(self,row_index):self.indices.append(int(row_index))
    def prime_fixture(self,index):
        if self.indices:raise ValueError('Replay fixture already primed')
        self.indices=[int(index)]*4096


def compact_state(learner,replay):
    # Do not invoke the stock full-replay snapshot; only fixed model/Adam/RNG objects are copied.
    return copy.deepcopy(dict(models={k:getattr(learner,k).state_dict() for k in ('actor','q1','q2','t1','t2')},
        actor_optimizer=learner.actor_optimizer.state_dict(),critic_optimizer=learner.critic_optimizer.state_dict(),
        noise=learner.noise.get_state(),target_noise=learner.target_noise.get_state(),
        replay_rng=learner.replay_rng.bit_generator.state,schedule_rng=learner.schedule_rng.bit_generator.state,
        replay_reference=replay.journal.reference(),replay_indices=np.asarray(replay.indices,np.uint32),
        controls=learner.controls,updates=learner.updates,actor_calls=learner.actor_calls,critic_calls=learner.critic_calls))


def restore_compact(learner,replay,payload):
    state=copy.deepcopy(payload);reference=state.pop('replay_reference');indices=state.pop('replay_indices')
    if reference!=replay.journal.reference():raise ValueError('Journal prefix/hash mismatch; no silent recovery')
    if len(indices) and (indices.max()>=len(replay.journal.rows)):raise ValueError('Replay index outside committed prefix')
    state['replay']=[];learner.restore(state);replay.indices=indices.astype(int).tolist();learner.replay=replay
