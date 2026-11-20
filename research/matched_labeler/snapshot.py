"""Runtime state capture/restore; caller owns admission, counters and native budget."""
from collections import deque
import copy
import hashlib
import random
import numpy as np
from .packet import encode, fingerprint

JOINTS = ('Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll')
SCHEDULER_MUTABLE = ('timesteps', 'num_inference_steps', 'custom_timesteps')


def identity(value, torch):
    node, arrays = encode(value, tensor_module=torch)
    return fingerprint(node, arrays)


def rng_state(backend):
    torch = backend.torch
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch_cpu=torch.get_rng_state().clone(),
                torch_cuda=[state.clone() for state in torch.cuda.get_rng_state_all()],
                environment=copy.deepcopy(backend.env.np_random.bit_generator.state))


def restore_rng(backend, state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    backend.torch.set_rng_state(state['torch_cpu'].cpu())
    backend.torch.cuda.set_rng_state_all([state.cpu() for state in state['torch_cuda']])
    backend.env.np_random.bit_generator.state = copy.deepcopy(state['environment'])


def integration(backend, data=None):
    data = backend.env.data if data is None else data
    spec = backend.mj.mjtState.mjSTATE_INTEGRATION
    if int(spec) != 8191:
        raise ValueError('Pinned full integration mask changed')
    result = np.empty(backend.mj.mj_stateSize(backend.env.model, spec), dtype=np.float64)
    backend.mj.mj_getState(backend.env.model, data, result, spec)
    return result


def processor_state(processor):
    return [dict(class_name=type(step).__module__ + '.' + type(step).__name__,
                 state=copy.deepcopy(step.state_dict())) for step in processor.steps]


def controller_state(backend, controller_metadata):
    policy, pre, post, _ = backend.bundle
    scheduler = policy.diffusion.noise_scheduler
    return dict(queues=copy.deepcopy(policy._queues),
                scheduler={key: copy.deepcopy(getattr(scheduler, key)) for key in SCHEDULER_MUTABLE if hasattr(scheduler, key)},
                pre=processor_state(pre), post=processor_state(post),
                metadata=copy.deepcopy(controller_metadata))


def capture(backend, history, controller_metadata, charge):
    charge('packet_captures')
    torch, env = backend.torch, backend.env
    if len(history) != 2 or env._obs is None:
        raise ValueError('Actual two-frame history missing')
    if identity(history[-1], torch) != identity(env._obs, torch):
        raise ValueError('Latest history does not match actual environment observation')
    state = rng_state(backend)
    blob = env.data.__getstate__()
    if not isinstance(blob, bytes):
        raise ValueError('Native byte serialization unavailable')
    packet = dict(schema='matched-labeler-state-v1', native_bytes=blob,
                  native_sha256=hashlib.sha256(blob).hexdigest(), integration=integration(backend),
                  model_bytes_sha256=hashlib.sha256(env.model.__getstate__()).hexdigest(),
                  model_body_pos=env.model.body_pos.copy(), model_body_quat=env.model.body_quat.copy(),
                  wrapper=dict(current_step=int(env.current_step), max_steps=int(env.max_steps),
                               target_xy=copy.deepcopy(env.target_xy),
                               sign_home_xy=env.sign_home_xy.copy(), pos_random_range=float(env.pos_random_range),
                               key_id=int(env.key_id), act_names=list(env.act_names), act_ids=list(env.act_ids),
                               mocap_id=int(env.mocap_id)),
                  history=copy.deepcopy(history), obs=copy.deepcopy(env._obs), rng=state,
                  controller=controller_state(backend, controller_metadata))
    if identity(state, torch) != identity(rng_state(backend), torch):
        raise ValueError('Capture changed an admitted RNG')
    return packet


def restore_controller(backend, packet):
    policy, pre, post, _ = backend.bundle
    state = packet['controller']
    policy._queues = copy.deepcopy(state['queues'])
    for pipeline, saved in [(pre, state['pre']), (post, state['post'])]:
        if len(pipeline.steps) != len(saved):
            raise ValueError('Processor membership changed')
        for step, row in zip(pipeline.steps, saved):
            if type(step).__module__ + '.' + type(step).__name__ != row['class_name']:
                raise ValueError('Processor class identity changed')
            step.load_state_dict(copy.deepcopy(row['state']))
    for key, value in state['scheduler'].items():
        setattr(policy.diffusion.noise_scheduler, key, copy.deepcopy(value))
    if identity(controller_state(backend, state['metadata']), backend.torch) != identity(state, backend.torch):
        raise ValueError('Queue/processor/scheduler restoration differs')


def restore(backend, packet, charge, record_observed):
    """Restore then actually render, retaining mismatching images before refusing."""
    charge('packet_restores')
    torch, env = backend.torch, backend.env
    if packet['schema'] != 'matched-labeler-state-v1':
        raise ValueError('Unknown native/controller packet')
    if hashlib.sha256(packet['native_bytes']).hexdigest() != packet['native_sha256']:
        raise ValueError('Native bytes corrupt')
    if hashlib.sha256(env.model.__getstate__()).hexdigest() != packet['model_bytes_sha256']:
        raise ValueError('Compiled mutable model identity differs before restore')
    for key in ('act_names', 'act_ids', 'mocap_id', 'key_id', 'pos_random_range'):
        if getattr(env, key) != packet['wrapper'][key]:
            raise ValueError('Pinned wrapper identity differs: ' + key)
    if not np.array_equal(env.sign_home_xy, packet['wrapper']['sign_home_xy']):
        raise ValueError('Authored target home differs')
    env.model.body_pos[:] = packet['model_body_pos']
    env.model.body_quat[:] = packet['model_body_quat']
    charge('native_data_decodes')
    restored = type(env.data).__new__(type(env.data))
    restored.__setstate__(packet['native_bytes'])
    env.data = restored
    env.current_step = packet['wrapper']['current_step']
    env.max_steps = packet['wrapper']['max_steps']
    env.target_xy = copy.deepcopy(packet['wrapper']['target_xy'])
    restore_controller(backend, packet)
    restore_rng(backend, packet['rng'])
    before_rng = identity(rng_state(backend), torch)
    if not np.array_equal(integration(backend), packet['integration']):
        raise ValueError('Integration restoration differs before render')
    observation = env.get_observation()
    # Retain actual images even when the equality assertion fails.
    record_observed(observation)
    if identity(observation, torch) != identity(packet['obs'], torch):
        raise ValueError('Actual rerender differs; no saved-pixel substitution')
    if not np.array_equal(integration(backend), packet['integration']):
        raise ValueError('Restore observation advanced or changed native integration')
    if identity(rng_state(backend), torch) != before_rng:
        raise ValueError('Restore observation consumed RNG')
    if identity(controller_state(backend, packet['controller']['metadata']), torch) != identity(packet['controller'], torch):
        raise ValueError('Restore observation changed controller state')
    return [copy.deepcopy(packet['history'][0]), observation], copy.deepcopy(packet['controller']['metadata'])
