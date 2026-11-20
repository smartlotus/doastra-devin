"""Recover exact original student observations without executing their actions."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from render_pair import ROOT, TASK, WORK, RESET, proof, read, require, commit, imports, apply_render_state


def run():
    started = time.monotonic()
    require(sys.platform == 'linux' and sys.version_info[:3] == (3, 13, 15), 'qualified Linux required')
    require(os.environ.get('MUJOCO_GL') == 'egl' and os.environ.get('LIBGL_ALWAYS_SOFTWARE') == '1',
            'qualified software EGL required')
    freeze = read(WORK / 'FREEZE_002.json')
    require(freeze['code'] == proof(Path(__file__).read_bytes())
            and freeze['input'] == proof((WORK / 'INPUT_002.json').read_bytes()), 'frozen identity changed')
    for relative, pin in freeze['supporting_files'].items():
        require(proof((ROOT / relative).read_bytes()) == pin, 'qualified dependency changed')
    require(not (WORK / 'ATTEMPT_002.json').exists(), 'original prefix render attempt exists')
    packet = read(WORK / 'INPUT_002.json')
    require(packet['schema'] == 'ab-b-archived-render-prefix-v1', 'unexpected packet')
    for relative, pin in packet['scene'].items():
        require(proof((RESET / 'scene' / relative).read_bytes()) == pin, 'original scene changed')
    mj, np, PushT, prepare_history, helper = imports()
    require(proof((Path(mj.__file__).parent / 'libmujoco.so.3.3.7').read_bytes())['sha256']
            == read(RESET / 'PREPARED_001.json')['library_sha256'], 'qualified library changed')
    sys.path.insert(0, str(HERE.parent / 'matched_visual_replay_cpu'))
    from replay import _mapping, _geometry, _centroids, _window
    intent = dict(code=freeze['code'], input=freeze['input'], invoked_utc=datetime.now(timezone.utc).isoformat(),
                  helper=helper, limits=freeze['limits'])
    commit(WORK / 'ATTEMPT_002.json', intent)
    result = dict(intent, schema='ab-b-archived-render-result-v1', status='INCOMPLETE',
                  source=packet['source'], source_archive=packet['original_archive'], roots=[],
                  counts=dict(resets=0, executed_actions=0, physics_steps=0, policy_queries=0,
                              teacher_queries=0, optimizer_updates=0, derived_initializations=0,
                              rendered_observations=0, exact_histories=0), failure=None)
    current = None
    environment = None
    try:
        for root, end in zip(packet['roots'], (81, 120), strict=True):
            planned, trace, physics = root['planned'], root['trace'], root['physics']
            require(len(trace) == len(physics) == end + 1 and len(root['actions']) == end, 'prefix length differs')
            current = dict(**planned, status='IN_PROGRESS', last_matched_step=None, frames=[], windows=[])
            result['roots'].append(current)
            environment = PushT(RESET / 'scene/environment/model/human_env.xml', max_steps=1000)
            environment.data.qpos[:] = np.asarray(physics[0]['qpos'], dtype=np.float64)
            environment.data.qvel[:] = np.asarray(physics[0]['qvel'], dtype=np.float64)
            mj.mj_forward(environment.model, environment.data)
            result['counts']['derived_initializations'] += 1
            geometry = _mapping(environment, mj, packet['native_mapping'])
            keep = {0, end}
            for boundary in range(6, end + 1, 6):
                keep.update((boundary - 6, boundary - 1, boundary))
            frames = {}
            previous = None
            observations, original_boundaries = sha256(), sha256()
            for step, (state, observed) in enumerate(zip(trace, physics, strict=True)):
                require(time.monotonic() - started < freeze['limits']['active_seconds'], 'render deadline reached')
                require(step == state['step'] == observed['step'], 'archived time index differs')
                apply_render_state(environment, mj, np, observed)
                frame = environment.get_observation()
                result['counts']['rendered_observations'] += 1
                _, actual = prepare_history(frame if previous is None else previous, frame,
                                             previous_step=max(0, step - 1), current_step=step)
                require(actual == state['observation_sha256'], f'original history differs: {planned["root_id"]}/{step}')
                result['counts']['exact_histories'] += 1
                observations.update(bytes.fromhex(actual))
                original_boundaries.update(bytes.fromhex(state['integration_sha256']))
                original_boundaries.update(bytes.fromhex(actual))
                current['last_matched_step'] = step
                previous = frame
                if step in keep:
                    frames[step] = dict(step=step, time=observed['time'],
                                        rgb_sha256=sha256(np.ascontiguousarray(frame['cam_top']).tobytes()).hexdigest(),
                                        dxy_m=state['dxy_m'], yaw_deg=state['yaw_deg'],
                                        success=bool(state.get('success', state.get('initially_successful'))),
                                        truncated=bool(state.get('truncated', False)),
                                        **_geometry(observed, *geometry), **_centroids(frame['cam_top']))
            current.update(status='EXACT_OBSERVATIONS', end_step=end, frames=list(frames.values()),
                           ordered_observation_sha256=observations.hexdigest(),
                           original_boundary_sha256=original_boundaries.hexdigest(),
                           windows=[_window(t, frames, root['actions']) for t in range(6, end + 1, 6)])
            from OpenGL import GL
            result['renderer'] = {key: GL.glGetString(flag).decode() for key, flag in
                                 (('vendor', GL.GL_VENDOR), ('renderer', GL.GL_RENDERER), ('version', GL.GL_VERSION))}
            environment.close()
            environment = None
        require(result['counts']['exact_histories'] == result['counts']['rendered_observations'] == 203,
                'full observation count differs')
        result['status'] = 'COMPLETE'
    except Exception as error:
        if current is not None:
            current['status'] = 'INCOMPLETE'
        result['failure'] = dict(type=type(error).__name__, detail=str(error)[:500])
    finally:
        if environment is not None:
            environment.close()
    result['elapsed_seconds'] = time.monotonic() - started
    require(len(json.dumps(result).encode()) <= 256 * 1024, 'compact result exceeds frozen limit')
    commit(WORK / 'RESULT_002.json', result)
    print(json.dumps({key: value for key, value in result.items() if key != 'roots'}))


if __name__ == '__main__':
    run()
