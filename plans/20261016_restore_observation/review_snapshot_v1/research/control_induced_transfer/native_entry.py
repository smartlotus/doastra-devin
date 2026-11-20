"""Full cut-state persistence and genuine two-frame branch-entry checks.

Requires an already owned/authorized backend supplied by the future worker.
No backend or model is constructed here. Actual CUDA qualification is pending.
"""
import copy
import json
import hashlib
import numpy as np
from research.teacher_state_effect.branch import integration
from research.rotation_reference.runner import query_data,arrays_digest


def capture(backend,history,*,pending_actions):
    env=backend.env
    if pending_actions or env.current_step%6 or len(history)<2:
        raise ValueError('cut must be an H6 boundary with empty queue and two real observations')
    window=copy.deepcopy(list(history)[-2:])
    if arrays_digest(query_data([window[-1],window[-1]]))!=arrays_digest(query_data([env._obs,env._obs])):
        raise ValueError('last genuine history frame differs from the live environment')
    blob=env.data.__getstate__()
    if not isinstance(blob,bytes):raise ValueError('complete native MjData byte serialization unavailable')
    return {'integration':integration(backend).copy(),'native_data_bytes':blob,
            'native_data_sha256':hashlib.sha256(blob).hexdigest(),'body_pos':env.model.body_pos.copy(),
            'body_quat':env.model.body_quat.copy(),'current_step':int(env.current_step),
            'absolute_horizon':int(env.max_steps),'target_xy':copy.deepcopy(env.target_xy),
            'rng':copy.deepcopy(env.np_random.bit_generator.state),'window':window,
            'input_sha256':arrays_digest(query_data(window))}


def arrays(packet):
    """Non-pickled snapshot arrays; JSON carries small wrapper/RNG metadata."""
    meta={k:packet[k] for k in ('current_step','absolute_horizon','rng','input_sha256','native_data_sha256')}
    meta['target_is_none']=packet['target_xy'] is None
    return {**query_data(packet['window']),'integration':packet['integration'].copy(),
            'body_pos':packet['body_pos'].copy(),'body_quat':packet['body_quat'].copy(),
            'target_xy':np.empty(0,dtype=np.float64) if packet['target_xy'] is None else np.asarray(packet['target_xy']).copy(),
            'native_data_bytes':np.frombuffer(packet['native_data_bytes'],dtype=np.uint8).copy(),
            'metadata_json':np.asarray(json.dumps(meta,sort_keys=True))}


def from_arrays(data):
    from research.student636_points_run import window as observed_window
    meta=json.loads(str(data['metadata_json'].item()))
    blob=data['native_data_bytes'].tobytes()
    if hashlib.sha256(blob).hexdigest()!=meta['native_data_sha256']:raise ValueError('complete native-data checksum differs')
    result={**meta,'native_data_bytes':blob,'integration':data['integration'].copy(),'body_pos':data['body_pos'].copy(),
            'body_quat':data['body_quat'].copy(),'target_xy':None if meta['target_is_none'] else data['target_xy'].copy(),
            'window':observed_window(data)}
    if arrays_digest(query_data(result['window']))!=result['input_sha256']:
        raise ValueError('persisted observation packet checksum differs')
    return result


def restore(backend,packet,reserve_restore):
    """Charge before mutation; restore native state and rerender current RGB.

    Historical previous RGB is genuine context. The current RGB must come
    from get_observation after native restoration, not the saved current image.
    """
    reserve_restore()
    env=backend.env
    if packet['current_step']%6 or packet['absolute_horizon']!=1000:
        raise ValueError('invalid H6 cut or changed absolute horizon')
    blob=packet['native_data_bytes']
    if hashlib.sha256(blob).hexdigest()!=packet['native_data_sha256']:raise ValueError('native-data bytes changed')
    # This is MuJoCo's own byte codec, not arbitrary Python pickle loading.
    # Full cached kinematics must survive: calling mj_forward after restoring
    # integration alone can change the legacy environment's rendered frame.
    cls=type(env.data);data=cls.__new__(cls);data.__setstate__(blob)
    env.model.body_pos[:]=packet['body_pos'];env.model.body_quat[:]=packet['body_quat']
    env.data=data
    env.current_step=packet['current_step'];env.max_steps=packet['absolute_horizon']
    env.target_xy=copy.deepcopy(packet['target_xy'])
    env.np_random.bit_generator.state=copy.deepcopy(packet['rng'])
    if not np.array_equal(integration(backend),packet['integration']):raise ValueError('native restoration not exact')
    current=env.get_observation()
    window=[copy.deepcopy(packet['window'][0]),current]
    if arrays_digest(query_data(window))!=packet['input_sha256']:
        raise ValueError('genuinely rerendered current input differs; do not substitute bank pixels')
    if (not np.array_equal(env.model.body_pos,packet['body_pos'])
        or not np.array_equal(env.model.body_quat,packet['body_quat'])
        or env.np_random.bit_generator.state!=packet['rng']
        or not np.array_equal(integration(backend),packet['integration'])):
        raise ValueError('observing restored cut changed its state')
    return window
