"""Recover two archived camera observations without advancing the simulator."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
TASK = HERE.parents[3]
WORK = ROOT / '.runtime/ab_b_local_20261110/archived_visual_reconstruction_cpu_001'
RESET = ROOT / '.runtime/ab_b_local_20261110/local_visual_reset_qualification_001'


def proof(raw):
    return dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def commit(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def imports():
    sys.path[:0] = [str(RESET / 'site'), str(RESET / 'scene/environment/src'), str(TASK)]
    helper_path = HERE.parent / 'local_visual_reset_qualification/probe_reset.py'
    spec = importlib.util.spec_from_file_location('reset_qualified_helper', helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper_identity = helper.load_native_helper(RESET / 'scene/environment/src/helper.py')
    import mujoco
    import numpy as np
    from env_gym_ee import PushT
    from research.ab_b.serving import prepare_history
    return mujoco, np, PushT, prepare_history, helper_identity


def apply_render_state(environment, mj, np, row):
    model, data = environment.model, environment.data
    data.qpos[:] = np.asarray(row['qpos'], dtype=np.float64)
    data.qvel[:] = np.asarray(row['qvel'], dtype=np.float64)
    data.time = row['time']
    data.xpos[:] = np.asarray(row['body_xpos'], dtype=np.float64)
    data.xquat[:] = np.asarray(row['body_xquat'], dtype=np.float64)
    for body in range(model.nbody):
        mj.mju_quat2Mat(data.xmat[body], data.xquat[body])
    local_rotation = np.empty(9, dtype=np.float64)
    for geom in range(model.ngeom):
        body = model.geom_bodyid[geom]
        rotation = data.xmat[body].reshape(3, 3)
        data.geom_xpos[geom] = data.xpos[body] + rotation @ model.geom_pos[geom]
        mj.mju_quat2Mat(local_rotation, model.geom_quat[geom])
        data.geom_xmat[geom] = (rotation @ local_rotation.reshape(3, 3)).reshape(9)
    data.site_xpos[:] = np.asarray(row['site_xpos'], dtype=np.float64)
    for site in range(model.nsite):
        body = model.site_bodyid[site]
        mj.mju_quat2Mat(local_rotation, model.site_quat[site])
        data.site_xmat[site] = (data.xmat[body].reshape(3, 3) @ local_rotation.reshape(3, 3)).reshape(9)
    environment.current_step = row['step']


def run():
    started = time.monotonic()
    require(sys.platform == 'linux' and sys.version_info[:3] == (3, 13, 15),
            'qualified Linux interpreter required')
    require(os.environ.get('MUJOCO_GL') == 'egl' and os.environ.get('LIBGL_ALWAYS_SOFTWARE') == '1',
            'qualified software EGL required')
    freeze = read(WORK / 'FREEZE_001.json')
    require(freeze['code'] == proof(Path(__file__).read_bytes())
            and freeze['input'] == proof((WORK / 'INPUT_001.json').read_bytes()),
            'frozen reconstruction identity changed')
    for relative, pin in freeze['supporting_files'].items():
        require(proof((ROOT / relative).read_bytes()) == pin,
                'qualified reconstruction dependency changed')
    require(not (WORK / 'ATTEMPT_001.json').exists(), 'original reconstruction attempt already exists')
    packet = read(WORK / 'INPUT_001.json')
    require(packet['frame_steps'] == [5, 6] and packet['root_id'] == 'ncal-r06', 'unexpected archived pair')
    for relative, pin in packet['scene'].items():
        require(proof((RESET / 'scene' / relative).read_bytes()) == pin, 'original scene changed')
    mj, np, PushT, prepare_history, helper = imports()
    library = Path(mj.__file__).parent / 'libmujoco.so.3.3.7'
    require(proof(library.read_bytes())['sha256'] == read(RESET / 'PREPARED_001.json')['library_sha256'],
            'qualified MuJoCo library changed')
    intent = dict(code=freeze['code'], input=freeze['input'], invoked_utc=datetime.now(timezone.utc).isoformat(),
                  helper=helper, limits=freeze['limits'])
    commit(WORK / 'ATTEMPT_001.json', intent)
    value = dict(intent, status='RENDERING_INCOMPLETE', resets=0, executed_actions=0,
                 physics_steps=0, derived_initializations=0, rendered_observations=0)
    environment = None
    try:
        environment = PushT(RESET / 'scene/environment/model/human_env.xml', max_steps=1000)
        environment.data.qpos[:] = np.asarray(packet['physics'][0]['qpos'], dtype=np.float64)
        environment.data.qvel[:] = np.asarray(packet['physics'][0]['qvel'], dtype=np.float64)
        mj.mj_forward(environment.model, environment.data)
        value['derived_initializations'] = 1
        frames = []
        for row in packet['physics']:
            require(time.monotonic() - started < 55, 'reconstruction deadline reached')
            apply_render_state(environment, mj, np, row)
            frames.append(environment.get_observation())
            value['rendered_observations'] += 1
        _, identity = prepare_history(*frames, previous_step=5, current_step=6)
        value.update(status='EXACT_ARCHIVED_PAIR_MATCH' if identity == packet['expected_history_sha256']
                     else 'ARCHIVED_PAIR_DIFFERS', history_sha256=identity,
                     expected_history_sha256=packet['expected_history_sha256'])
        from OpenGL import GL
        value['renderer'] = {key: GL.glGetString(flag).decode() for key, flag in
                             (('vendor', GL.GL_VENDOR), ('renderer', GL.GL_RENDERER), ('version', GL.GL_VERSION))}
    except Exception as error:
        value['failure'] = dict(type=type(error).__name__, detail=str(error)[:500])
    finally:
        if environment is not None:
            environment.close()
    value['elapsed_seconds'] = time.monotonic() - started
    commit(WORK / 'RESULT_001.json', value)
    print(json.dumps(value))


if __name__ == '__main__':
    run()
