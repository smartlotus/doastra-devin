"""Use the pinned WorldA post-step observation path; no extra forward call."""
import importlib.util
from pathlib import Path
from .formal_contract import file_sha, read

WORLD_SHA='3b99763c42cf0352d1d27f7db49b5d68e7bf050974a2488581f10e7ae390107e'
JOINTS=('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll')
CAPS=dict(model_constructors=1,data_constructors=2,scientific_reset=1,forward_calls=1,
          renderer_constructors=1,renders=2002,live_controls=1000,live_physics=50000)


class Calls:
    def __init__(self,event):
        self.event=event;self.charged={k:0 for k in CAPS};self.confirmed={k:0 for k in CAPS}
        self.completed_physics={'live':0};self.trial_pending=None
    def charge(self,key,n=1):self.reserve(**{key:n})
    def reserve(self,**values):
        for key,n in values.items():
            if key not in CAPS or type(n) is not int or n<0 or self.charged[key]+n>CAPS[key]:
                raise ValueError('Native pre-call cap: '+key)
        for key,n in values.items():self.charged[key]+=n
        self.event('native_reservation',dict(values=values,charged=dict(self.charged),confirmed=dict(self.confirmed)))
        if 'live_physics' in values:
            for _ in range(values['live_physics']):self.event('physics_reserved',{})
    def confirm_call(self,key):
        if key not in CAPS or self.confirmed[key]>=self.charged[key]:raise ValueError('Unreserved native return')
        self.confirmed[key]+=1
        if key=='live_physics':self.event('physics_returned',{})


class Native:
    def __init__(self,manifest_path,event):
        import numpy as np
        import mujoco
        self.np=np;self.event=event;self.calls=Calls(event);self.t=0
        manifest_path=Path(manifest_path).resolve();spec=read(manifest_path);root=manifest_path.parent
        if mujoco.__version__!='3.3.7':raise ValueError('Pinned MuJoCo version differs')
        for name,sha in spec['files'].items():
            p=(root/name).resolve();p.relative_to(root)
            if file_sha(p)!=sha:raise ValueError('Native asset differs: '+name)
        for key in ('entry','scene'):
            if spec[key] not in spec['files']:raise ValueError('Unsealed native entry/scene')
        entry=root/spec['entry']
        if file_sha(entry)!=WORLD_SHA:raise ValueError('Qualified WorldA source differs')
        module_spec=importlib.util.spec_from_file_location('act_formal_world_a',entry)
        module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
        event('environment_construct_entered',{})
        self.world=module.World({'scene':str(root/spec['scene'])},self.calls)
        self.calls.confirmed['model_constructors']=1;self.calls.confirmed['data_constructors']=2
        event('environment_construct_returned',{})
    def observation(self):
        np=self.np;raw=self.world.images()
        for key in ('cam_top','cam_side'):
            a=np.asarray(raw[key])
            if a.shape!=(224,224,3) or a.dtype!=np.uint8 or float(a.std())<1:
                raise ValueError('Invalid/constant native camera')
        self.calls.confirmed['renders']=self.calls.charged['renders']
        self.calls.confirmed['renderer_constructors']=self.calls.charged['renderer_constructors']
        raw.update({k:float(self.world.live.qpos[q]) for k,q in zip(JOINTS,self.world.qadr)})
        return raw
    def reset(self,root,condition):
        if condition not in ('home','target_x_p030'):raise ValueError('Unregistered condition')
        self.event('reset_entered',dict(root=root,condition=condition))
        self.world.reset(root,[.03,0.] if condition=='target_x_p030' else [0.,0.]);self.t=0
        self.calls.confirmed['scientific_reset']=1;self.calls.confirmed['forward_calls']=1
        obs=self.observation();self.event('reset_returned',dict(native_confirmed=dict(self.calls.confirmed)))
        return obs
    def snapshot(self):
        value=self.world.record(self.world.live)
        result={k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in value.items()}
        result['current_step']=self.t
        # JSON serialization downstream rejects every nonfinite scalar.
        return result
    def step(self,action):
        np=self.np;action=np.asarray(action,dtype=np.float32)
        if action.shape!=(2,) or not np.isfinite(action).all() or abs(action).max()>1:
            raise ValueError('Invalid absolute XY action; no clipping substitution')
        self.event('control_entered',dict(action=action.tolist()))
        state=self.world.step(self.world.live,action,'live');self.t+=1
        obs=self.observation()  # No forward: observe the original post-step state.
        self.event('control_returned',dict(action=action.tolist(),native_confirmed=dict(self.calls.confirmed)))
        done=state['dxy']<=.015 and state['yaw_error_deg']<=5
        return obs,0.,done,self.t>=1000,{}
    def close(self):self.world.close()
