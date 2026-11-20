"""Full native environment state, independent trial copies and physical parity.

The controller stores its own primitive queue/cursor alongside this packet.
Unlike an FTE queue, a primitive may end at any absolute control step.
"""
import copy
import hashlib
import json
import math
import numpy as np
from research.control_induced_transfer.native_entry import arrays, from_arrays
from research.rotation_reference.runner import arrays_digest, query_data
from research.teacher_state_effect.branch import integration
from spatial.core import yaw_error


class TechnicalError(RuntimeError): pass
class InvalidPhysics(RuntimeError): pass


def capture(backend, history):
    env=backend.env
    if len(history)!=2 or not 0<=env.current_step<=1000 or env.max_steps!=1000:
        raise TechnicalError('complete two-frame history and original absolute horizon required')
    window=copy.deepcopy(list(history))
    if arrays_digest(query_data([window[-1]]*2))!=arrays_digest(query_data([env._obs]*2)):
        raise TechnicalError('history is not the actual current observation')
    blob=env.data.__getstate__()
    if not isinstance(blob,bytes):raise TechnicalError('native byte codec unavailable')
    return dict(integration=integration(backend).copy(),native_data_bytes=blob,
        native_data_sha256=hashlib.sha256(blob).hexdigest(),body_pos=env.model.body_pos.copy(),
        body_quat=env.model.body_quat.copy(),current_step=int(env.current_step),absolute_horizon=1000,
        target_xy=copy.deepcopy(env.target_xy),rng=copy.deepcopy(env.np_random.bit_generator.state),
        window=window,input_sha256=arrays_digest(query_data(window)))


def fingerprint(backend, history):
    p=capture(backend,history)
    metadata=dict(step=p['current_step'],horizon=p['absolute_horizon'],rng=p['rng'],
        target=None if p['target_xy'] is None else np.asarray(p['target_xy']).tolist(),
        native=p['native_data_sha256'],input=p['input_sha256'])
    h=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode())
    for n in ('body_pos','body_quat','integration'):h.update(np.ascontiguousarray(p[n]).tobytes())
    return h.hexdigest()


def restore(backend, packet, charge):
    if packet['absolute_horizon']!=1000 or not 0<=packet['current_step']<1000:
        raise TechnicalError('nonterminal original-horizon packet required')
    blob=packet['native_data_bytes']
    if hashlib.sha256(blob).hexdigest()!=packet['native_data_sha256']:
        raise TechnicalError('native bytes changed')
    charge()
    env=backend.env
    cls=type(env.data);data=cls.__new__(cls);data.__setstate__(blob)
    env.model.body_pos[:]=packet['body_pos'];env.model.body_quat[:]=packet['body_quat']
    env.data=data;env.current_step=packet['current_step'];env.max_steps=1000
    env.target_xy=copy.deepcopy(packet['target_xy']);env.np_random.bit_generator.state=copy.deepcopy(packet['rng'])
    if not np.array_equal(integration(backend),packet['integration']):raise TechnicalError('full state restoration differs')
    current=env.get_observation();history=[copy.deepcopy(packet['window'][0]),current]
    if arrays_digest(query_data(history))!=packet['input_sha256']:
        raise TechnicalError('genuinely rerendered current input differs; no bank-pixel substitution')
    if (not np.array_equal(integration(backend),packet['integration'])
        or not np.array_equal(env.model.body_pos,packet['body_pos'])
        or not np.array_equal(env.model.body_quat,packet['body_quat'])
        or env.np_random.bit_generator.state!=packet['rng']):
        raise TechnicalError('observation changed restored environment state')
    return history


class World:
    """Adapter owns no reset, model constructor or private renderer."""
    def __init__(self, backend):
        self.backend=backend;self.env=backend.env;self.mj=backend.mj
        self.model=self.env.model
        timestep=float(self.model.opt.timestep)
        if abs(timestep-.002)>1e-15 or int(.1/timestep)!=50:
            raise TechnicalError('actual model timestep/substeps differ from proposed cost binding')
        self.substeps=50
        self.block=self.model.body('T_block').id;self.sign=self.model.body('T_sign').id
        self.ee=self.model.body('Fixed_Jaw').id;self.ids=np.asarray(self.env.act_ids)
        self.mocap=int(self.env.mocap_id)

    def truth(self, data=None):
        d=self.env.data if data is None else data
        block=d.xpos[self.block,:2].copy();goal=d.xpos[self.sign,:2].copy()
        by=math.atan2(d.xmat[self.block,3],d.xmat[self.block,0])
        gy=math.atan2(d.xmat[self.sign,3],d.xmat[self.sign,0])
        angle=math.atan2(math.sin(by-gy),math.cos(by-gy))
        result=dict(block_xy=block,target_xy=goal,block_yaw=by,target_yaw=gy,
            ee_xy=d.xpos[self.ee,:2].copy(),joint_state=d.qpos[self.ids].copy(),
            dxy=float(np.linalg.norm(block-goal)),yaw_error_deg=yaw_error(by,gy),
            signed_yaw_error_deg=float(np.degrees(angle)),mocap_xy=d.mocap_pos[self.mocap,:2].copy(),
            block_z=float(d.xpos[self.block,2]))
        if not all(np.isfinite(np.asarray(v)).all() for v in result.values()):
            raise InvalidPhysics('nonfinite physical truth')
        return result

    def trial(self):
        d=copy.copy(self.env.data)
        if (not np.array_equal(integration(self.backend,d),integration(self.backend))
            or hashlib.sha256(d.__getstate__()).digest()!=hashlib.sha256(self.env.data.__getstate__()).digest()):
            raise TechnicalError('trial is not a complete independent native copy')
        return d

    def advance(self, data, action, on_substep):
        value=np.asarray(action)
        if value.shape!=(2,) or value.dtype!=np.float32 or not np.isfinite(value).all():
            raise TechnicalError('trial requires finite physical float32 XY')
        data.mocap_pos[self.mocap,:2]=value
        for _ in range(self.substeps):
            data.ctrl[self.ids]=data.qpos[self.ids]
            self.mj.mj_step(self.model,data);on_substep()
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise InvalidPhysics('nonfinite trial physics')


def reached(state):return bool(state['dxy']<=.015 and state['yaw_error_deg']<=5.)
