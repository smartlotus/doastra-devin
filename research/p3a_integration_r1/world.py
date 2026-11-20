"""One model/two persistent data objects. No neural/model-policy imports."""
import ctypes
import hashlib
from pathlib import Path
import numpy as np

JOINTS=('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll')


class World:
    def __init__(self,c,ledger):
        import mujoco as mj
        self.mj=mj;self.c=c;self.ledger=ledger;self.renderer=None;self.rng=None
        if mj.__version__!='3.3.7':raise ValueError('Pinned MuJoCo version differs')
        ledger.charge('model_constructors')
        self.model=mj.MjModel.from_xml_path(c['scene'])
        ledger.charge('data_constructors',2)
        self.live=mj.MjData(self.model);self.trial=mj.MjData(self.model)
        if self.model.nplugin:raise ValueError('Plugin state unqualified')
        self.callbacks={n:getattr(mj,n)() is None for n in dir(mj) if n.startswith('get_mjcb_')}
        if not self.callbacks or not all(self.callbacks.values()):raise ValueError('Callbacks not empty')
        if float(self.model.opt.timestep)!=.002:raise ValueError('50substeps require0.002s timestep')
        self.aids=[int(self.model.actuator(n).id) for n in JOINTS]
        jids=[int(self.model.joint(n).id) for n in JOINTS]
        self.qadr=self.model.jnt_qposadr[jids].tolist()
        if self.aids!=self.qadr:raise ValueError('Original qpos shortcut not equivalent')
        self.mocap=int(self.model.body('target_mocap').mocapid[0])
        self.block=int(self.model.body('T_block').id);self.goal=int(self.model.body('T_sign').id)
        self.ee=int(self.model.body('Fixed_Jaw').id);self.block_q=int(self.model.jnt_qposadr[self.model.body_jntadr[self.block]])
        self.home=self.model.body_pos[self.goal,:2].copy()
        self.initial_body_pos=self.model.body_pos.copy();self.initial_body_quat=self.model.body_quat.copy()
        for name in ('T_sign_anchor','T_block_anchor'):
            if not np.array_equal(self.model.site(name).pos,np.zeros(3)):raise ValueError('Anchor/body predicate not equal')
        self.spec=mj.mjtState.mjSTATE_INTEGRATION
        if int(self.spec)!=8191:raise ValueError('Full integration mask differs')
        self.size=mj.mj_stateSize(self.model,self.spec)
        # Official C API uses only owned allocated MjData addresses. Never constructs
        # an extra MjData or uses visualization-only mjv_copyData.
        dll_path=str((Path(mj.__file__).parent/'mujoco.dll').resolve())
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetModuleHandleW.argtypes=[ctypes.c_wchar_p];kernel.GetModuleHandleW.restype=ctypes.c_void_p
        loaded=kernel.GetModuleHandleW(dll_path)
        if not loaded:raise ValueError('Pinned MuJoCo DLL was not already loaded by admitted Python runtime')
        self.library=ctypes.CDLL(dll_path)
        if int(self.library._handle)!=int(loaded):raise ValueError('CAPI binding resolved a different ABI/module instance')
        self.copy_function=self.library.mj_copyData
        self.copy_function.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
        self.copy_function.restype=ctypes.c_void_p
        self.addresses=dict(model=int(self.model._address),live=int(self.live._address),trial=int(self.trial._address))
        if not all(self.addresses.values()) or self.addresses['live']==self.addresses['trial']:raise ValueError('Owned native addresses invalid')

    def integration(self,data):
        state=np.empty(self.size,np.float64);self.mj.mj_getState(self.model,data,state,self.spec);return state

    def reset(self,seed,delta,*,data=None,kind='scientific_reset'):
        data=self.live if data is None else data
        self.ledger.charge(kind)
        self.mj.mj_resetDataKeyframe(self.model,data,0)
        self.rng=np.random.default_rng(seed)
        data.qpos[self.block_q:self.block_q+2]=[self.rng.uniform(.2,.3),self.rng.uniform(-.05,.05)]
        data.qpos[self.block_q+2]=.01;rad=self.rng.uniform(-.5,.5)
        data.qpos[self.block_q+3:self.block_q+7]=[np.cos(rad),0,0,np.sin(rad)]
        self.model.body_pos[:]=self.initial_body_pos;self.model.body_quat[:]=self.initial_body_quat
        self.model.body_pos[self.goal,:2]=self.home+np.asarray(delta)
        self.ledger.charge('forward_calls');self.mj.mj_forward(self.model,data)
        return self.record(data)

    def copy_live_to_trial(self,kind='candidate_restores'):
        if kind!='candidate_restores' or self.ledger.trial_pending is None:self.ledger.charge(kind)
        source=self.live.__getstate__();state=self.integration(self.live)
        result=self.copy_function(self.trial._address,self.model._address,self.live._address)
        if result!=self.trial._address or int(self.trial._address)!=self.addresses['trial']:
            raise ValueError('Fixed trial allocation changed')
        if self.trial.__getstate__()!=source or not np.array_equal(self.integration(self.trial),state):
            raise ValueError('Complete live→fixedtrial copy differs')
        if self.live.__getstate__()!=source:raise ValueError('Copy mutated live state')
        if kind=='candidate_restores' and self.ledger.trial_pending is not None:
            self.ledger.confirm_call('candidate_restores');self.ledger.confirm_call('candidates')
        return self.trial

    def restore_initial_trial(self,packet):
        self.ledger.charge('replay_initial_restores')
        # Standard-reset packet has no predecessor contacts/solver history; reset
        # both integration and forward-derived quantities on the persistent trial.
        self.reset(packet['seed'],packet['delta'],data=self.trial,kind='replay_reset')
        if not np.array_equal(self.integration(self.trial),packet['integration']):raise ValueError('Numeric replay reset integration differs')
        if not np.array_equal(self.model.body_pos,packet['model_body_pos']):raise ValueError('Numeric replay target/model differs')

    def record(self,data):
        block=data.xpos[self.block,:2].copy();goal=data.xpos[self.goal,:2].copy()
        by=np.arctan2(data.xmat[self.block,3],data.xmat[self.block,0]);gy=np.arctan2(data.xmat[self.goal,3],data.xmat[self.goal,0])
        return dict(qpos=data.qpos.copy(),qvel=data.qvel.copy(),mocap_pos=data.mocap_pos.copy(),ctrl=data.ctrl.copy(),
            block_xy=block,target_xy=goal,ee_xy=data.xpos[self.ee,:2].copy(),
            block_yaw=float(by),target_yaw=float(gy),block_z=float(data.xpos[self.block,2]),
            dxy=float(np.linalg.norm(block-goal)),yaw_error_deg=float(abs(np.degrees(np.arctan2(np.sin(by-gy),np.cos(by-gy))))),
            time=float(data.time),integration=self.integration(data),joint_state=data.qpos[self.qadr].copy(),
            mocap_xy=data.mocap_pos[self.mocap,:2].copy())

    def step(self,data,action,kind):
        action=np.asarray(action,dtype=np.float32)
        if action.shape!=(2,) or not np.isfinite(action).all():raise ValueError('Finite ABSXY required')
        if kind!='trial' or self.ledger.trial_pending is None:self.ledger.reserve(**{kind+'_controls':1,kind+'_physics':50})
        data.mocap_pos[self.mocap,:2]=action
        for _ in range(50):
            data.ctrl[self.aids]=data.qpos[self.qadr];self.mj.mj_step(self.model,data)
            self.ledger.completed_physics[kind]+=1
            self.ledger.confirm_call(kind+'_physics')
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():raise ValueError('Nonfinite physics')
        self.ledger.confirm_call(kind+'_controls')
        return self.record(data)

    def images(self):
        if self.renderer is None:
            self.ledger.charge('renderer_constructors');self.renderer=self.mj.Renderer(self.model,height=224,width=224)
        before=self.integration(self.live)
        pixels={}
        for camera in ('top','side'):
            self.ledger.charge('renders');self.renderer.update_scene(self.live,camera=camera+'_view');pixels['cam_'+camera]=self.renderer.render().copy()
        if not np.array_equal(self.integration(self.live),before):raise ValueError('Observation advanced native integration')
        return pixels

    def close(self):
        if self.renderer is not None:
            self.renderer._gl_context.make_current()
            if self.renderer._mjr_context is not None:self.renderer._mjr_context.free();self.renderer._mjr_context=None
            self.renderer.close()
