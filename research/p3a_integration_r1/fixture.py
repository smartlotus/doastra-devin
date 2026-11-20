"""Explicit deterministic CPU callbacks. Never selectable by scientific contract."""
import numpy as np
from . import io


class Data:
    def __init__(self):self.n=0;self.seed=0;self.action=np.array([.25,0],np.float32)
    def __getstate__(self):return (str((self.n,self.seed)).encode()+self.action.tobytes())


class Model:
    def __init__(self):self.body_pos=np.array([[.25,0,.01]],np.float64)
    def __getstate__(self):return self.body_pos.tobytes()


def callback(**counts):pass


class FakeWorld:
    def __init__(self,c,ledger):
        if c['kind']!='CPU_ONLY_PRODUCTION_CALLGRAPH_FIXTURE':raise RuntimeError('Fake rejected for science')
        self.c=c;self.ledger=ledger;self.model=Model();self.live=Data();self.trial=Data();self.renderer=False;self.rng=np.random.default_rng(0)
        ledger.charge('model_constructors');ledger.charge('data_constructors',2);callback(model_constructors=1,data_constructors=2)
    def integration(self,data):return np.array([data.seed,data.n,data.n*.1,*data.action],np.float64)
    def reset(self,seed,delta,data=None,kind='scientific_reset'):
        data=self.live if data is None else data;data.n=0;data.seed=seed;data.action=np.array([.25,0],np.float32)
        self.rng=np.random.default_rng(abs(seed));self.model.body_pos[0,:2]=np.array([.25,0])+delta
        self.ledger.charge(kind);self.ledger.charge('forward_calls');callback(**{kind:1,'forward_calls':1});return self.record(data)
    def record(self,data):
        goal=self.model.body_pos[0,:2].copy();block=goal+([.04,0] if data.n==0 else [0,0]);q=np.array([abs(data.seed)/1000,data.n*.001,0,0,0])
        return dict(qpos=q,qvel=np.zeros(5),mocap_pos=np.array([[*data.action,0.]]),ctrl=q.copy(),block_xy=block,target_xy=goal,
            ee_xy=data.action.copy(),block_yaw=0.,target_yaw=0.,block_z=.01,dxy=float(np.linalg.norm(block-goal)),yaw_error_deg=0.,
            time=data.n*.1,integration=self.integration(data),joint_state=q.copy(),mocap_xy=data.action.copy())
    def copy_live_to_trial(self):
        self.trial.n=self.live.n;self.trial.seed=self.live.seed;self.trial.action=self.live.action.copy();callback(candidates=1,candidate_restores=1)
        self.ledger.confirm_call('candidates');self.ledger.confirm_call('candidate_restores')
    def restore_initial_trial(self,packet):
        self.ledger.charge('replay_initial_restores');callback(replay_initial_restores=1)
        self.reset(packet['seed'],packet['delta'],data=self.trial,kind='replay_reset')
        if not np.array_equal(self.integration(self.trial),packet['integration']):raise ValueError('fake reset parity')
    def step(self,data,action,kind):
        if kind!='trial' or self.ledger.trial_pending is None:self.ledger.reserve(**{kind+'_controls':1,kind+'_physics':50})
        data.action=np.asarray(action,np.float32).copy();data.n+=1;self.ledger.completed_physics[kind]+=50
        self.ledger.confirm_call(kind+'_controls');self.ledger.confirm_call(kind+'_physics',50)
        callback(**{kind+'_controls':1,kind+'_physics':50});return self.record(data)
    def images(self):
        if self.c.get('fixture_pause_once') and self.ledger.parent.s['sessions']==1 and self.live.n==1:
            io.write(self.ledger.parent.run/'STOP',dict(scope=str(self.ledger.parent.run),reason='isolated CPU pause fixture'))
        if not self.renderer:self.ledger.charge('renderer_constructors');callback(renderer_constructors=1);self.renderer=True
        self.ledger.charge('renders',2);callback(renders=2)
        a=np.arange(224*224*3,dtype=np.uint32).reshape(224,224,3).astype(np.uint8)
        return dict(cam_top=a,cam_side=np.flip(a,axis=0).copy())
    def close(self):pass


def paths(truth,seed,config):
    # Same48candidate assertion; single-step deterministic synthetic callbacks.
    return [np.asarray([[.25+i*.00001,0]],np.float32) for i in range(48)]
