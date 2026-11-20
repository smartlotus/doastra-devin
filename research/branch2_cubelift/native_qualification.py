"""One paired replay of fixed archived actions; no policy/teacher query or training.

Prepared only. Requires the new finite engineering contract and scientific
disposition before invocation by the B2 controller.
"""
from dataclasses import replace, asdict
import copy
import hashlib
import json
import sys
import time

import numpy as np

from .common import ROOT, LAB, RUN, REPORT, read, write, contract, alive, stopped, digest


def goal_inputs(goal_position, observation, stats):
    """Use the original normalizer on the actual eight-state policy input."""
    import torch
    from manipulation_lab.dataset import normalize, TASK_REFERENCE_CONTRACTS
    goal = np.asarray(goal_position, dtype=np.float32)
    state = np.concatenate([np.asarray(observation['observation.state'], dtype=np.float32), goal])
    batch = {'observation.state': torch.as_tensor(state[None].copy())}
    for key in ('observation.images.cam_top', 'observation.images.cam_side'):
        batch[key] = torch.as_tensor(observation[key].transpose(2, 0, 1)[None].copy())
    normalized = normalize(batch, stats, TASK_REFERENCE_CONTRACTS['goal_position_v1'])
    return goal, normalized['observation.state'][0, 6:8].cpu().numpy().copy()


def anchor_frame(actual, original):
    for key in ('joints', 'physical_goal_xy', 'goal_input_float32', 'goal_token'):
        np.testing.assert_array_equal(actual[key], original[key])
    for key in original['truth']:
        np.testing.assert_array_equal(actual['truth'][key], original['truth'][key])
    assert actual['top_sha256'] == original['top_sha256']
    assert actual['side_sha256'] == original['side_sha256']


def run(owner):
    c = contract()
    if not c.get('native_engineering_review_accepted'):
        raise RuntimeError('Native engineering scope not accepted in the scientific work package')
    if not alive(owner): raise RuntimeError('Parent owner not alive')
    sys.path.insert(0, str(LAB / 'src'))
    from manipulation_lab.env import CubeEnv
    from manipulation_lab.specs import TaskSpec
    from manipulation_lab.runtime import RunLock
    from .control import admission
    from .engine import reserve
    admission(owner)
    trace = LAB / 'runs/evaluation/cubeplace_placement_20261010_B_886102_baseline/episodes/000/trace.npz'
    assert hashlib.sha256(trace.read_bytes()).hexdigest() == c['native_prefix_source_sha256']
    with np.load(trace, allow_pickle=False) as blob:
        actions = blob['action'][:40].copy()
        archived = {k: blob[k][:41].copy() for k in ('observation.state', 'observation.images.cam_top',
                    'observation.images.cam_side', 'object_pose', 'goal_pose', 'ee_pose', 'linear_speed',
                    'angular_speed', 'fixed_contact', 'moving_contact', 'table_contact', 'jaw_open')}
    bundle = read(LAB / 'datasets/c_base_v2_pool_20261001/bundle.json')
    assert digest(bundle['payload']) == bundle['sha256']
    stats = bundle['payload']['stats']
    records, finish = {}, {}
    raw_vs_forward_pose_max = 0.
    started = time.monotonic()

    def save_partial(task, frames):
        payload = {**records, task: frames}
        serial = {name: [{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in row.items()}
                         for row in values] for name, values in payload.items()}
        write(RUN / 'PREFIX_CAPTURE_PARTIAL.json', {'contract_digest': c['digest'], 'frames': serial,
              'finish': finish, 'raw_vs_forward_pose_max_m': raw_vs_forward_pose_max,
              'scope': 'Original native prefix states and RGB hashes; still unqualified until comparison passes'}, replace=True)
    with RunLock(LAB / 'runs/evaluation/b2_qualification_20261019_v1'):
        for task in ('cube_place', 'cube_lift'):
            reserve('engineering', physics=250, renders=2, resets=1)
            frames = []
            with CubeEnv(TaskSpec(task=task), render=True) as env:
                obs = env.reset(918000)
                physical_goal = env.model.body_pos[env.goal_body][:2].copy()

                def frame():
                    nonlocal raw_vs_forward_pose_max
                    # Diagnostic copy only: never refresh or mutate the old
                    # pipeline's cached state/observation convention in place.
                    scan = copy.copy(env.data)
                    env.mj.mj_forward(env.model, scan)
                    raw_vs_forward_pose_max = max(raw_vs_forward_pose_max,
                        float(np.max(np.abs(env.data.xpos[env.cube_body] - scan.xpos[env.cube_body]))),
                        float(np.max(np.abs(env.data.site_xpos[env.site] - scan.site_xpos[env.site]))))
                    raw_goal, normalized_goal = goal_inputs(physical_goal, obs, stats)
                    return {'state': env.data.qpos.copy(), 'velocity': env.data.qvel.copy(), 'truth': asdict(env.truth()),
                            'physical_goal_xy': physical_goal.copy(), 'goal_input_float32': raw_goal,
                            'goal_token': normalized_goal, 'joints': obs['observation.state'].copy(),
                            'top_sha256': hashlib.sha256(obs['observation.images.cam_top'].tobytes()).hexdigest(),
                            'side_sha256': hashlib.sha256(obs['observation.images.cam_side'].tobytes()).hexdigest()}

                frames.append(frame())
                save_partial(task, frames)
                for action in actions:
                    if stopped() or time.monotonic() - started > c['qualification_wall_seconds'] - 5:
                        raise RuntimeError('Bounded qualification stopped before completion; no replay')
                    if env.tracker.success: break
                    reserve('engineering', controls=1, physics=50, renders=2)
                    obs, _, _, _, _ = env.step(action)
                    frames.append(frame())
                    save_partial(task, frames)
                finish[task] = {'accepted_controls': env.step_count, 'tracker': env.tracker.state()}
            records[task] = frames
            save_partial(task, frames)
    common = min(map(len, records.values()))
    maximum = 0.
    for a, b in zip(records['cube_place'][:common], records['cube_lift'][:common]):
        for key in ('state', 'velocity', 'physical_goal_xy', 'goal_input_float32', 'goal_token', 'joints'):
            np.testing.assert_array_equal(a[key], b[key])
            maximum = max(maximum, float(np.max(np.abs(a[key] - b[key]))))
        assert a['truth'] == b['truth']
        assert a['top_sha256'] == b['top_sha256'] and a['side_sha256'] == b['side_sha256']
    for index, actual in enumerate(records['cube_place']):
        original_obs = {k: archived[k][index] for k in ('observation.state', 'observation.images.cam_top', 'observation.images.cam_side')}
        original_goal = archived['goal_pose'][0, :2]
        raw_goal, normalized_goal = goal_inputs(original_goal, original_obs, stats)
        truth = {k: archived[k][index] for k in actual['truth']}
        original = {'joints': archived['observation.state'][index], 'physical_goal_xy': original_goal,
                    'goal_input_float32': raw_goal, 'goal_token': normalized_goal, 'truth': truth,
                    'top_sha256': hashlib.sha256(original_obs['observation.images.cam_top'].tobytes()).hexdigest(),
                    'side_sha256': hashlib.sha256(original_obs['observation.images.cam_side'].tobytes()).hexdigest()}
        anchor_frame(actual, original)
    assert finish['cube_lift']['tracker']['success'] and not finish['cube_place']['tracker']['success']
    write(RUN / 'NATIVE_QUALIFICATION.json', {'status': 'PASS', 'contract_digest': c['digest'],
          'frames_compared': common, 'maximum_state_difference': maximum, 'goals_joints_rgb_truth_equal': True,
          'termination_difference_only': True, 'finish': finish, 'wall_seconds': time.monotonic() - started,
          'historical_cubeplace_trace_anchored_frames': len(records['cube_place']), 'goal_token_normalizer': 'Original dataset.normalize; float32 8D joint+goal state; channels6:8',
          'policy_queries': 0, 'teacher_queries': 0, 'optimizer_updates': 0,
          'raw_vs_forward_pose_max_m': raw_vs_forward_pose_max,
          'limits': 'One known archived-action prefix, endpoint equivalence only. Original cached Truth/observation convention retained in both tasks; separate copy-forward delta is descriptive without a new threshold. No new learned ability or universal native cache/time correctness claim.'})


if __name__ == '__main__':
    run(read(RUN / 'owner.json'))
