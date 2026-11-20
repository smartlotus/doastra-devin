"""Original teacher/environment instrumentation; native work only inside admitted owner."""
import copy
import random
import numpy as np
from research.matched_labeler import snapshot
from research.matched_labeler.packet import dump


class Runtime:
    def __init__(self,ledger):
        self.ledger=ledger;self.patches=[];self.hooks=[];self.backend=None
        self.trial_active=False;self.trial_steps=0;self.query_sink=None
        self.metadata=dict(query_count=0,action_cursor=0,raw16=None,served6=None)

    def patch(self,obj,name,wrapper):
        old=getattr(obj,name);self.patches.append((obj,name,old));setattr(obj,name,wrapper(old))

    def counted(self,field):
        def wrapper(old):
            def call(*args,**kwargs):
                if self.ledger.generation_active and field in self.ledger.GENERATION:
                    result=old(*args,**kwargs);self.ledger.charge(field);return result
                self.ledger.charge(field)
                return old(*args,**kwargs)
            return call
        return wrapper

    def open(self):
        import torch
        import mujoco as mj
        if not torch.cuda.is_available() or mj.__version__!='3.3.7':raise RuntimeError('Pinned CUDA/MuJoCo unavailable')
        self.torch,self.mj=torch,mj
        def physics(old):
            def call(*args,**kwargs):
                key='trial' if self.trial_active else 'live'
                self.ledger.actual_python_steps[key]+=1
                cap=self.ledger.actual['trial_physics' if self.trial_active else 'live_physics']
                if self.ledger.actual_python_steps[key]>cap:raise RuntimeError('Unreserved native mj_step call')
                return old(*args,**kwargs)
            return call
        self.patch(mj,'mj_step',physics)
        self.patch(mj,'mj_forward',self.counted('explicit_forward'))
        self.patch(torch,'randn',self.counted('torch_randn_calls'))
        self.ledger.reserve(environment_constructors=1,model_constructors=1,data_constructors=1,renderer_constructors=1)
        from spatial.backend import RealBackend
        self.backend=RealBackend('cuda:0')
        backend=self.backend;env=backend.env
        self.callbacks={name:getattr(mj,name)() is None for name in dir(mj) if name.startswith('get_mjcb_')}
        if env.model.nplugin or not self.callbacks or not all(self.callbacks.values()):raise ValueError('Callbacks/plugins unqualified')
        if float(env.model.opt.timestep)!=.002 or int(.1/env.model.opt.timestep)!=50:raise ValueError('Compiled timestep changed')
        ids=[env.model.joint(name).id for name in snapshot.JOINTS]
        if env.model.jnt_qposadr[ids].tolist()!=env.act_ids:raise ValueError('Named action/joint mapping changed')
        for name in ('T_sign_anchor','T_block_anchor'):
            if not np.array_equal(env.model.site(name).pos,np.zeros(3)):raise ValueError('Task reference origins changed')
        from research.shared_cut.gpu import require_discrete
        self.gpu=require_discrete(backend)
        self.patch(env.renderer,'render',self.counted('renders'))
        self.patch(env.renderer,'update_scene',self.counted('scene_updates'))
        self.patch(env,'reset',self.counted('resets'))
        import lerobot.policies.diffusion.modeling_diffusion as module
        self.patch(module,'get_output_shape',self.counted('constructor_cnn_shape_forwards'))
        self.ledger.charge('teacher_loads')
        constructor_before=snapshot.rng_state(backend)
        backend.load('diffusion')
        self.constructor_rng=dict(before=constructor_before,after=snapshot.rng_state(backend))
        policy,pre,post,_=backend.bundle
        if policy.config.horizon!=16 or policy.config.n_obs_steps!=2 or policy.config.n_action_steps!=6 or policy.training:
            raise ValueError('Frozen original teacher serving contract changed')
        self.hooks.append(policy.diffusion.rgb_encoder.register_forward_hook(lambda *args:self.ledger.charge('cnn_forwards')))
        self.hooks.append(policy.diffusion.unet.register_forward_hook(lambda *args:self.ledger.charge('unet_forwards')))
        self.patch(policy.diffusion.noise_scheduler,'step',self.counted('denoising_steps'))
        self.patch(policy.diffusion.noise_scheduler,'set_timesteps',self.counted('scheduler_set_timesteps'))
        def sampling(old):
            def call(*args,**kwargs):
                value=old(*args,**kwargs)
                self.ledger.charge('generations')
                if tuple(value.shape)!=(1,16,2):raise ValueError('Original raw16 shape differs')
                self.metadata['raw16']=value.detach().clone();self.metadata['query_count']+=1
                return value
            return call
        self.patch(policy.diffusion,'conditional_sample',sampling)
        def predicting(old):
            def call(*args,**kwargs):
                self.ledger.begin_generation()
                try:
                    served=old(*args,**kwargs)
                    if tuple(served.shape)!=(1,6,2) or not torch.equal(served,self.metadata['raw16'][:,1:7]):
                        raise ValueError('Raw16/served6 identity differs')
                    self.metadata.update(served6=served.detach().clone(),action_cursor=0)
                    if self.query_sink is None:raise ValueError('Teacher generation without declared evidence sink')
                    self.query_sink(copy.deepcopy(self.metadata))
                    self.ledger.finish_generation()
                    return served
                except BaseException:
                    self.ledger.abort_generation()
                    raise
            return call
        self.patch(policy,'predict_action_chunk',predicting)
        for cls in {type(pre),type(post)}:
            def processor(old):
                def call(obj,*args,**kwargs):
                    if obj is pre or obj is post:self.ledger.charge('processor_forward_calls')
                    return old(obj,*args,**kwargs)
                return call
            self.patch(cls,'__call__',processor)
        self.patch(backend,'action',self.counted('action_calls'))
        return self

    def reset(self,unit):
        seed=unit['root']+self.ledger.c['seed_offset']
        random.seed(seed);np.random.seed(seed);self.torch.manual_seed(seed);self.torch.cuda.manual_seed_all(seed)
        self.backend.bundle[0].reset()
        self.metadata.clear();self.metadata.update(query_count=0,action_cursor=0,raw16=None,served6=None)
        obs=self.backend.reset(unit['condition'],unit['root'])
        self.history=[copy.deepcopy(obs),copy.deepcopy(obs)];self.obs=obs
        return obs

    def action(self):
        value,_=self.backend.action(self.obs)
        self.metadata['action_cursor']+=1
        return value

    def step(self,action):
        action=np.asarray(action,dtype=np.float32)
        if action.shape!=(2,) or not np.isfinite(action).all() or np.abs(action).max()>1:raise ValueError('Invalid actual ABSXY')
        before=self.ledger.live_step()
        obs,_,terminated,truncated,_=self.backend.env.step(action)
        if self.ledger.actual_python_steps['live']-before!=50:raise ValueError('Actual live substep count differs')
        self.obs=obs;self.history=[self.history[-1],copy.deepcopy(obs)]
        truth=self.backend.truth(obs)
        if bool(terminated)!=bool(truth['dxy']<=.015 and truth['yaw_error_deg']<=5):raise ValueError('Original task predicate differs')
        if truncated and self.backend.env.current_step!=1000:raise ValueError('Absolute horizon changed')
        if not np.array_equal(self.backend.env.data.mocap_pos[self.backend.env.mocap_id,:2],action.astype(np.float64)):
            raise ValueError('Command was not actual mocap target')
        return truth,bool(terminated),bool(truncated)

    def capture(self):return snapshot.capture(self.backend,self.history,self.metadata,self.ledger.charge)

    def restore(self,packet,record_actual):
        self.history,metadata=snapshot.restore(self.backend,packet,self.ledger.charge,record_actual)
        self.metadata.clear();self.metadata.update(metadata);self.obs=self.history[-1]

    def close(self):
        for hook in self.hooks:hook.remove()
        for obj,name,old in reversed(self.patches):setattr(obj,name,old)
        if self.backend is not None:
            from research.perception_lifecycle.probe import bound_release
            bound_release(self.backend)
