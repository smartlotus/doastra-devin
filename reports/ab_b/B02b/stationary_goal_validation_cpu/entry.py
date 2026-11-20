"""Freeze, recover and analyze four readout-disjoint archived prefixes."""
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[3]
ROOT = HERE.parents[5]
WORK = ROOT / '.runtime/ab_b_local_20261110/stationary_goal_validation_cpu_001'
PRIOR = HERE.parent / 'archived_visual_reconstruction_cpu'
sys.path.insert(0, str(PRIOR))
from render_pair import RESET, proof, read, require, commit, imports, apply_render_state


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def original_spec():
    return module(HERE.parent / 'matched_visual_replay_cpu/entry.py', 'original_replay_operator').load()[0]


def pinned():
    spec = read(WORK / 'CONTRACT_001.json')
    require(spec['code'] == proof(Path(__file__).read_bytes()), 'frozen validation program changed')
    for relative, expected in spec['supporting_files'].items():
        require(proof((ROOT / relative).read_bytes()) == expected, 'frozen dependency changed')
    canonical = json.dumps({key: value for key, value in spec.items() if key != 'contract_id'},
                           sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    require(sha256(canonical).hexdigest() == spec['contract_id'], 'frozen contract digest differs')
    return spec


def freeze():
    require(not WORK.exists(), 'existing validation must be retained')
    for path in (ROOT / 'STOP', WORK.parent / 'STOP'):
        require(not path.exists(), 'STOP is present')
    prior = read(PRIOR / 'ANALYSIS_003.json')
    require(prior['decision'] == 'EXPLORATORY_SIGNAL' and all(prior['checks'].values()),
            'preceding readout did not admit observation validation')
    old = original_spec()
    supporting = [HERE / 'PLAN_001.md', PRIOR / 'render_pair.py', PRIOR / 'ANALYSIS_003.json',
                  HERE.parent / 'local_visual_reset_qualification/probe_reset.py',
                  HERE.parent / 'matched_visual_replay_cpu/replay.py',
                  HERE.parent / 'direct_visual_progress_cpu/analyze.py',
                  TASK / 'research/ab_b/serving.py', TASK / 'research/ab_b/native_state.py',
                  RESET / 'PREPARED_001.json', RESET / 'RESET_RESULT_001.json']
    spec = dict(schema='ab-b-stationary-goal-validation-v1', frozen_utc=datetime.now(timezone.utc).isoformat(),
                authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; B resumption2026-11-14',
                code=proof(Path(__file__).read_bytes()), source=old['source'], environment=old['environment'],
                action_bounds_m=old['action_bounds_m'],
                roster=[dict(root_id=f'ncal-r{i:02d}', reset_seed=955113000 + i, max_controls=120)
                        for i in range(2, 6)],
                excluded_readout_roots=['ncal-r06', 'ncal-r01'],
                supporting_files={path.relative_to(ROOT).as_posix(): proof(path.read_bytes()) for path in supporting},
                limits=dict(observations=484, derived_initializations=4, resets=0, executed_actions=0,
                            physics_steps=0, policy_queries=0, teacher_queries=0, optimizer_updates=0,
                            model_fits=0, active_seconds=180, wall_seconds=210,
                            input_bytes=4 * 1024**2, result_bytes=256 * 1024),
                rules=dict(horizon=6, prediction_threshold_pixels=1., physical_threshold_m=.001,
                           min_count=25, max_count=10000, min_ratio=.5, max_ratio=2.,
                           coverage=.8, positive_exposure=3, neutral_exposure=6, min_auc=.75,
                           min_auc_gain=.10, min_detection=.5, max_neutral_error=.25), automatic_replay=False)
    spec['contract_id'] = sha256(json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    WORK.mkdir()
    commit(WORK / 'CONTRACT_001.json', spec)
    return dict(contract_id=spec['contract_id'], roster=spec['roster'], source_retrieval_started=False)


def prepare():
    spec = pinned()
    require(not (WORK / 'INPUT_001.json').exists(), 'original validation input exists')
    sys.path[:0] = [str(TASK), str(HERE.parent / 'matched_visual_replay_cpu')]
    import numpy as np
    from replay import _member_roster, _check_proof, _trajectory
    accepted = read(HERE.parent / 'native_calibration/formal002/shard_01/ARCHIVE_ACCEPTANCE.json')['uploaded']
    env = dict(os.environ, HTTP_PROXY='http://127.0.0.1:1089', HTTPS_PROXY='http://127.0.0.1:1089')
    fetched = subprocess.run(['rclone', 'cat', '--count', str(accepted['bytes'] + 1),
                              '--contimeout', '10s', '--timeout', '30s', '--retries', '1',
                              '--low-level-retries', '1', 'gdrive:doastra-ab-b-20261110/' + accepted['name']],
                             env=env, capture_output=True, timeout=65)
    require(fetched.returncode == 0, 'bounded original source retrieval failed')
    members = _member_roster(fetched.stdout, spec['source']['archive'])
    detail_pin = spec['source']['matrix_detail']
    _check_proof(members[detail_pin['path']], detail_pin, 'original shard detail')
    detail = json.loads(members[detail_pin['path']])
    require(detail['contract_id'] == spec['source']['contract_id'] and detail['shard'] == 1
            and detail['status'] == 'COMPLETE' and detail['failure'] is detail['pending'] is None,
            'original shard identity differs')
    rows = {row['evaluation_root_id']: row for row in detail['evaluations']}
    require(set(rows) == {f'ncal-r{i:02d}' for i in range(1, 7)} and len(detail['evaluations']) == 6,
            'original six-root inventory differs')
    packet = dict(contract_id=spec['contract_id'], original_archive=proof(fetched.stdout),
                  native_mapping=json.loads(members['PHYSICS_MODEL_MAP.json']), roots=[])
    fields = ('step', 'time', 'qpos', 'qvel', 'body_xpos', 'body_xquat', 'site_xpos')
    for pin in spec['roster']:
        row = rows[pin['root_id']]
        require(row['endpoint_id'] == spec['source']['endpoint_id'], 'original endpoint differs')
        planned = dict(**pin, source_status=row['status'], source_controls=row['controls'],
                       physical_root_sha256=detail['physical_roots'][pin['root_id']])
        trace, physics, actions = _trajectory(members, spec['source'], planned, row,
                                              tuple(map(np.asarray, spec['action_bounds_m'])))
        packet['roots'].append(dict(planned=planned, trace=trace, actions=[a.tolist() for a in actions],
                                    physics=[{key: item[key] for key in fields} for item in physics]))
    commit(WORK / 'INPUT_001.json', packet)
    pin = proof((WORK / 'INPUT_001.json').read_bytes())
    require(pin['bytes'] <= spec['limits']['input_bytes'], 'compact original input exceeds cap')
    receipt = dict(contract_id=spec['contract_id'], input=pin,
                   source_members=len(members), source_archive=packet['original_archive'],
                   observations=sum(len(row['trace']) for row in packet['roots']),
                   windows=sum(len(row['actions']) // 6 for row in packet['roots']))
    require(receipt['observations'] <= spec['limits']['observations'], 'observation cap exceeded')
    commit(WORK / 'PREPARED_001.json', receipt)
    return receipt


def original_input(spec):
    prepared = read(WORK / 'PREPARED_001.json')
    raw = (WORK / 'INPUT_001.json').read_bytes()
    require(prepared['contract_id'] == spec['contract_id'] and prepared['input'] == proof(raw),
            'prepared input changed')
    return prepared, json.loads(raw)


def render():
    spec = pinned()
    prepared, packet = original_input(spec)
    require(sys.platform == 'linux' and sys.version_info[:3] == (3, 13, 15), 'qualified Linux required')
    require(os.environ.get('MUJOCO_GL') == 'egl' and os.environ.get('LIBGL_ALWAYS_SOFTWARE') == '1',
            'qualified software EGL required')
    require(not (WORK / 'ATTEMPT_001.json').exists(), 'single original render attempt already exists')
    for relative, pin in spec['environment']['so100_files'].items():
        require(proof((RESET / 'scene' / relative).read_bytes()) == pin, 'original scene changed')
    mj, np, PushT, history, helper = imports()
    require(proof((Path(mj.__file__).parent / 'libmujoco.so.3.3.7').read_bytes())['sha256']
            == spec['environment']['mujoco_library_sha256'], 'original native library changed')
    sys.path.insert(0, str(HERE.parent / 'matched_visual_replay_cpu'))
    from replay import _mapping, _geometry, _centroids, _window
    started = time.monotonic()
    commit(WORK / 'ATTEMPT_001.json', dict(contract_id=spec['contract_id'], input=prepared['input'],
            invoked_utc=datetime.now(timezone.utc).isoformat(), helper=helper, limits=spec['limits']))
    counts = dict(observations=0, exact_histories=0, derived_initializations=0, resets=0,
                  executed_actions=0, physics_steps=0, policy_queries=0, teacher_queries=0, optimizer_updates=0)
    result = dict(contract_id=spec['contract_id'], input=prepared['input'], status='INCOMPLETE', counts=counts,
                  source_archive=packet['original_archive'], roots=[], failure=None)
    environment, current = None, None
    try:
        for root, pin in zip(packet['roots'], spec['roster'], strict=True):
            planned, trace, physics = root['planned'], root['trace'], root['physics']
            require(all(planned[key] == value for key, value in pin.items()), 'planned roster changed')
            end = min(planned['max_controls'], planned['source_controls'])
            require(len(trace) == len(physics) == end + 1, 'source prefix length differs')
            current = dict(**planned, status='IN_PROGRESS', last_matched_step=None, frames=[], windows=[])
            result['roots'].append(current)
            environment = PushT(RESET / 'scene/environment/model/human_env.xml', max_steps=1000)
            environment.data.qpos[:] = np.asarray(physics[0]['qpos'], dtype=np.float64)
            environment.data.qvel[:] = np.asarray(physics[0]['qvel'], dtype=np.float64)
            mj.mj_forward(environment.model, environment.data)
            counts['derived_initializations'] += 1
            geometry = _mapping(environment, mj, packet['native_mapping'])
            keep = {0, end}
            for boundary in range(6, end + 1, 6):
                keep.update((boundary - 6, boundary - 1, boundary))
            frames, previous = {}, None
            observation_digest, source_digest = sha256(), sha256()
            for step, (state, observed) in enumerate(zip(trace, physics, strict=True)):
                require(time.monotonic() - started < spec['limits']['active_seconds'], 'render deadline reached')
                require(not any(path.exists() for path in (ROOT / 'STOP', WORK.parent / 'STOP', WORK / 'STOP')),
                        'STOP observed before next render')
                require(step == state['step'] == observed['step'], 'original time index differs')
                apply_render_state(environment, mj, np, observed)
                frame = environment.get_observation()
                counts['observations'] += 1
                _, actual = history(frame if previous is None else previous, frame,
                                    previous_step=max(0, step - 1), current_step=step)
                require(actual == state['observation_sha256'], f'history mismatch: {pin["root_id"]}/{step}')
                counts['exact_histories'] += 1
                current['last_matched_step'] = step
                observation_digest.update(bytes.fromhex(actual))
                source_digest.update(bytes.fromhex(state['integration_sha256']))
                source_digest.update(bytes.fromhex(actual))
                previous = frame
                if step in keep:
                    frames[step] = dict(step=step, time=observed['time'], dxy_m=state['dxy_m'],
                                        rgb_sha256=sha256(np.ascontiguousarray(frame['cam_top']).tobytes()).hexdigest(),
                                        **_geometry(observed, *geometry), **_centroids(frame['cam_top']))
            # Restore the original action dtype for the compact window's byte digest.
            actions = [np.asarray(action, dtype=np.float32) for action in root['actions']]
            current.update(status='EXACT_OBSERVATIONS', end_step=end, frames=list(frames.values()),
                           ordered_observation_sha256=observation_digest.hexdigest(),
                           original_boundary_sha256=source_digest.hexdigest(),
                           windows=[_window(t, frames, actions) for t in range(6, end + 1, 6)])
            from OpenGL import GL
            result['renderer'] = {key: GL.glGetString(flag).decode() for key, flag in
                                 (('vendor', GL.GL_VENDOR), ('renderer', GL.GL_RENDERER), ('version', GL.GL_VERSION))}
            environment.close()
            environment = None
        require(counts['observations'] == counts['exact_histories'] == prepared['observations'],
                'complete history inventory differs')
        result['status'] = 'COMPLETE'
    except Exception as error:
        result['failure'] = dict(type=type(error).__name__, detail=str(error)[:500],
                                root=None if current is None else current['root_id'])
    finally:
        if environment is not None:
            environment.close()
    result['elapsed_seconds'] = time.monotonic() - started
    require(len(json.dumps(result).encode()) <= spec['limits']['result_bytes'], 'result exceeds compact cap')
    commit(WORK / 'RESULT_001.json', result)
    return {key: value for key, value in result.items() if key != 'roots'}


def analyze():
    spec = pinned()
    prepared, packet = original_input(spec)
    result = read(WORK / 'RESULT_001.json')
    require(result['status'] == 'COMPLETE' and result['failure'] is None
            and result['contract_id'] == spec['contract_id'] and result['input'] == prepared['input']
            and result['elapsed_seconds'] <= spec['limits']['active_seconds'], 'observation reconstruction not qualified')
    compare = module(HERE.parent / 'direct_visual_progress_cpu/analyze.py', 'registered_progress_metrics')
    points, drift, proofs = [], [], []
    for root, original in zip(result['roots'], packet['roots'], strict=True):
        require(root['status'] == 'EXACT_OBSERVATIONS'
                and root['last_matched_step'] == root['end_step'] == len(original['actions']), 'incomplete root')
        trace = original['trace']
        expected_obs = sha256(b''.join(bytes.fromhex(row['observation_sha256']) for row in trace)).hexdigest()
        expected_source = sha256(b''.join(bytes.fromhex(row['integration_sha256'])
                                         + bytes.fromhex(row['observation_sha256']) for row in trace)).hexdigest()
        require(root['ordered_observation_sha256'] == expected_obs
                and root['original_boundary_sha256'] == expected_source, 'ordered original prefix proof differs')
        proofs.append(dict(root_id=root['root_id'], exact_histories=len(trace),
                           ordered_observation_sha256=expected_obs, original_boundary_sha256=expected_source))
        frames = {frame['step']: frame for frame in root['frames']}
        require(len(frames) == len(root['frames']), 'duplicate stored frame')
        reset = frames[0]
        displacement = max(math.dist(reset['goal_anchor_xy_m'], frame['goal_anchor_xy_m']) for frame in frames.values())
        drift.append(dict(root_id=root['root_id'], physical_goal_max_displacement_m=displacement,
                          visible_goal_max_displacement_pixels=max(math.dist(reset['yellow']['xy'], frame['yellow']['xy'])
                              for frame in frames.values() if reset['yellow']['xy'] and frame['yellow']['xy'])))
        for timepoint, window in zip(range(6, root['end_step'] + 1, 6), root['windows'], strict=True):
            start = timepoint - 6
            require(window['start'] == start and window['end'] == timepoint, 'window time differs')
            truth = trace[start]['dxy_m'] - trace[timepoint]['dxy_m']
            require(truth == window['true_progress_m'] and math.isclose(truth, window['body_origin_progress_m'],
                                                                      abs_tol=1e-12), 'physical label differs')
            point = dict(root_id=root['root_id'], start=start, end=timepoint, truth=truth)
            for name, left in (('adjacent', frames[timepoint - 1]), ('memory', frames[start])):
                right = frames[timepoint]
                selected = reset['yellow']['available'] and all(
                    left[color]['available'] and right[color]['available']
                    and .5 <= right[color]['count'] / left[color]['count'] <= 2 for color in ('green', 'yellow'))
                point[name] = point['raw_' + name] = None
                if selected:
                    goal = reset['yellow']['xy']
                    point[name] = math.dist(left['green']['xy'], goal) - math.dist(right['green']['xy'], goal)
                    point['raw_' + name], _ = compare.direct([left, right])
            points.append(point)
    require(len(points) == prepared['windows'], 'planned window inventory differs')
    common = [point for point in points if point['adjacent'] is not None and point['memory'] is not None]
    fields = ('adjacent', 'memory', 'raw_adjacent', 'raw_memory')
    metrics = {field: compare.metrics(common, field, 1.) for field in fields}
    roots = {}
    for root in spec['roster']:
        name = root['root_id']
        full = [point for point in points if point['root_id'] == name]
        paired = [point for point in common if point['root_id'] == name]
        roots[name] = dict(planned=len(full), paired=len(paired), performance={
            field: compare.metrics(paired, field, 1.) for field in fields})
    memory, adjacent = metrics['memory'], metrics['adjacent']
    checks = dict(stationary_target=all(row['physical_goal_max_displacement_m'] <= 1e-12 for row in drift),
                  coverage=all(row['paired'] >= .8 * row['planned'] for row in roots.values()),
                  exposure=memory['positive'] >= 3 and memory['true_neutral'] >= 6,
                  rank=memory['auc'] is not None and adjacent['auc'] is not None
                       and memory['auc'] >= .75 and memory['auc'] - adjacent['auc'] >= .10,
                  detects_half=memory['positive'] > 0 and memory['missed_positive'] <= memory['positive'] / 2,
                  neutral_error=memory['true_neutral'] > 0
                                and memory['false_nonneutral'] <= memory['true_neutral'] / 4)
    answer = dict(contract_id=spec['contract_id'], status='EXACT_OBSERVATIONS_QUALIFIED',
                  decision='READOUT_VALIDATION_SIGNAL' if all(checks.values()) else 'READOUT_NOT_VALIDATED',
                  checks=checks, result=proof((WORK / 'RESULT_001.json').read_bytes()),
                  full_windows=len(points), paired_windows=len(common),
                  counts=result['counts'], metrics=metrics, roots=roots, drift=drift, proofs=proofs, rows=points,
                  scope='Four readout-disjoint roots from the same historical calibration; no new policy outcomes.')
    commit(WORK / 'ANALYSIS_001.json', answer)
    return {key: value for key, value in answer.items() if key not in ('rows', 'roots', 'proofs')}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('freeze', 'prepare', 'render', 'analyze'))
    operation = parser.parse_args().operation
    print(json.dumps(globals()[operation]()))
