"""Finite P02 engineering checks; no new P02 state or full episode is exposed."""
import argparse
import os
from dataclasses import replace
from functools import lru_cache
from unittest.mock import patch
import numpy as np

from manipulation_lab import env, evaluation
from manipulation_lab.storage import ROOT, inside, read_json, write_json, digest, file_hash
from manipulation_lab.horizon_runtime import ABLATION_PLAN_PATH, PLACEMENT_PLAN_PATH, load_plan, resource_policy
from manipulation_lab.operator import fingerprint
from manipulation_lab.cubeplace_operation import worker_environment
from manipulation_lab.placement_feedback import PlacementFeedback, DEFAULTS
from manipulation_lab.ee_fk import EeSiteFK
from manipulation_lab.specs import TaskSpec
from manipulation_lab.expert import ScriptedExpert
from manipulation_lab.runtime import preflight, should_stop


def late_feedback_probe(plan, modes):
    """An exposed-state expert prelude creates a real held-cube engineering state."""
    spec = TaskSpec(**plan['task_spec'])
    proposed = np.array([.2, -.1, -.4, -1])
    rows = []
    for mode in modes:
        controller = PlacementFeedback({'mode': mode, **DEFAULTS}, max_delta=spec.max_delta, fk=EeSiteFK(spec))
        with env.CubeEnv(spec, render=False) as e:
            obs = e.reset(910000)
            goal = np.asarray(e.model.body_pos[e.goal_body][:2], dtype=np.float32)
            expert = ScriptedExpert(spec)
            while not (controller.carry_command_seen and e.tracker.lifted):
                if e.step_count >= 100:
                    raise ValueError('Bounded expert prelude did not establish the commanded carry state')
                a = expert.action(e.truth(), e.target)
                actual, info = controller.apply(a, obs['observation.state'], goal)
                obs, *_ = e.step(actual)
                controller.commit(actual, info)
            prelude = e.step_count
            errors, cached_pose_errors = [], []
            for _ in range(2):
                a, info = controller.apply(proposed, obs['observation.state'], goal)
                if not info['override'] or a[3] != controller.last_closed_gripper:
                    raise ValueError('Real late-release feedback did not intervene')
                expected_xy = np.clip(DEFAULTS['gain'] * (np.asarray(goal, dtype=float) - info['ee_xy']) / spec.max_delta, -1, 1)
                corrected = not np.allclose(a[:2], proposed[:2], atol=1e-9)
                if mode == 'hold':
                    np.testing.assert_array_equal(a[:3], proposed[:3])
                if mode == 'xy_only':
                    np.testing.assert_allclose(a[:2], expected_xy, atol=1e-12)
                    assert corrected and a[2] == proposed[2], 'xy_only must move the plane and leave height to the student'
                if mode == 'height_only':
                    np.testing.assert_array_equal(a[:2], proposed[:2])
                    assert a[2] == 0., 'height_only must hold the commanded height'
                if mode == 'align':
                    np.testing.assert_allclose(a[:2], expected_xy, atol=1e-12)
                    assert corrected and a[2] == 0.
                reference = e.mj.MjData(e.model)
                reference.qpos[:] = e.data.qpos
                e.mj.mj_kinematics(e.model, reference)
                errors.append(float(np.max(np.abs(info['ee_xy'] - reference.site_xpos[e.site][:2]))))
                cached_pose_errors.append(float(np.max(np.abs(info['ee_xy'] - e.truth().ee_pose[:2]))))
                if (np.abs(a) > 1).any():
                    raise ValueError('Analytical correction violates bounded action semantics')
                obs, *_ = e.step(a)
                controller.commit(a, info)
            if e.tracker.success:
                raise ValueError('Engineering probe must not produce a full outcome')
            if max(errors) > 2e-6:
                raise ValueError('Joint-FK does not match the physical end effector')
            rows.append({'mode': mode, 'expert_prelude_steps': prelude, 'analytical_steps': 2,
                         'overrides': controller.overrides, 'max_joint_FK_error_m': max(errors),
                         'xy_component_changed': bool(corrected), 'height_command_after': float(a[2]),
                         'max_difference_from_cached_post_step_site_m': max(cached_pose_errors), 'complete_episode': False})
    return rows


PLANS = {'placement': (PLACEMENT_PLAN_PATH, ('baseline', 'hold', 'align'), 'reports/placement_preparation_20261010/REAL_INFERENCE.json', 'P02'),
         'ablation': (ABLATION_PLAN_PATH, ('xy_only', 'height_only'), 'reports/placement_ablation_preparation_20261010/REAL_INFERENCE.json', 'P03')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--plan', choices=sorted(PLANS), default='placement')
    parser.add_argument('--modes', help='Comma-separated controller modes; defaults to the frozen set for --plan')
    parser.add_argument('--cpu-recorded-rgb', action='store_true')
    parser.add_argument('--replace-output', action='store_true', help='Re-issue this preparation artifact')
    parser.add_argument('--reuse-existing-short-probes', action='store_true')
    args = parser.parse_args()
    path, default_modes, output_path, stage = PLANS[args.plan]
    modes = tuple(m.strip() for m in args.modes.split(',')) if args.modes else default_modes
    if not args.name.replace('_', '').isalnum():
        raise ValueError('Simple isolated name required')
    os.environ.update(worker_environment())
    os.environ['MANIPULATION_LAB_HORIZON_PLAN'] = str(path)
    os.environ.pop('MANIPULATION_LAB_RESOURCE_PROFILE', None)
    p = load_plan(path, verify_models=True)
    resource_policy(p)
    source = fingerprint()
    cp = inside(next(m['checkpoint'] for m in p['models'] if m['arm'] == 'B' and m['seed'] == 886102))
    original = env.CubeEnv
    images = None
    if args.cpu_recorded_rgb:
        prior = ROOT / '.runtime/evaluation/horizon_20261009_r4_H4_continuous/budget_partial_000.npz'
        with np.load(prior, allow_pickle=False) as blob:
            images = {key: blob[key].copy() for key in ('observation.images.cam_top', 'observation.images.cam_side')}
        # Engineering only: immutable weights on CPU, recorded cameras and CPU dynamics.
        # Formal P02 still requests CUDA, live cameras and full shared-resource admission.
        original_load = evaluation.load_checkpoint
        def cpu_state(path):
            state = dict(original_load(path))
            state['train_spec'] = {**state['train_spec'], 'device': 'cpu'}
            return state
        evaluation.load_checkpoint = cpu_state
        evaluation.require_dedicated_gpu = lambda device: {'device': 'cpu', 'engineering_recorded_rgb': True}
        evaluation.preflight = lambda **kw: preflight(render=False, scope='manipulation_lab', run=kw['run'])
        evaluation.should_stop = lambda run, **kw: should_stop(run, scope='manipulation_lab')
    # These immutable inputs are verified once within the engineering process only.
    evaluation.load_checkpoint = lru_cache(maxsize=1)(evaluation.load_checkpoint)
    evaluation.verify_dataset = lru_cache(maxsize=1)(evaluation.verify_dataset)
    rows = []
    for mode in modes:
        continuous = inside(f'.runtime/evaluation/{args.name}_{mode}_continuous')
        interrupted = inside(f'.runtime/evaluation/{args.name}_{mode}_interrupted')
        def run(path, boundary, resume=False):
            def factory(spec, render):
                instance = original(spec, render=render and images is None)
                if images is not None:
                    observe = instance.observe
                    def recorded_observe():
                        obs = observe()
                        if instance.step_count >= len(next(iter(images.values()))):
                            raise ValueError('Recorded-camera probe exceeds its four-step input window')
                        obs.update({k: v[instance.step_count].copy() for k, v in images.items()})
                        return obs
                    instance.observe = recorded_observe
                step = instance.step
                def bounded(action):
                    result = step(action)
                    if instance.step_count >= boundary:
                        write_json(path / 'STOP', {'reason': 'P02 bounded engineering pause'}, replace=True)
                    return result
                instance.step = bounded
                return instance
            with patch.object(env, 'CubeEnv', factory):
                result = evaluation.evaluate(path, cp, [910000], resume=resume, max_seconds=120,
                    execution_steps=4, disk_floor_bytes=256*1024**2, placement_feedback={'mode': mode, **DEFAULTS})
            if result['completed'] != 0 or read_json(path / 'progress.json')['status'] != 'PAUSED':
                raise ValueError('Engineering evaluation must pause without a full outcome')
        if not args.reuse_existing_short_probes:
            run(continuous, 4); run(interrupted, 2)
        else:
            for prior_run in (continuous, interrupted):
                evaluation.eval_report(prior_run)
                m = read_json(prior_run / 'manifest.json')
                if m['seeds'] != [910000] or m['identity']['placement_feedback'] != {'mode': mode, **DEFAULTS}:
                    raise ValueError('Reused short probe scope changed')
                if any(m['identity']['files'].get(k) != v for k, v in source.items()):
                    raise ValueError('Reused short probe execution source changed')
        before = None if args.reuse_existing_short_probes else read_json(interrupted / 'elapsed.json')['seconds']
        if not args.reuse_existing_short_probes:
            run(interrupted, 4, resume=True)
        after = read_json(interrupted / 'elapsed.json')['seconds']
        if before is not None and after < before:
            raise ValueError('Budget reset during replay')
        with np.load(continuous / 'budget_partial_000.npz') as a, np.load(interrupted / 'budget_partial_000.npz') as b:
            assert len(a['action']) == len(b['action']) == 4
            for key in a.files:
                if key in ('phase', 'time', 'query_offset', 'feedback_override', 'feedback_release_candidate', 'fixed_contact', 'moving_contact', 'table_contact', 'jaw_open'):
                    np.testing.assert_array_equal(a[key], b[key])
                elif key.startswith('observation.images.'):
                    delta = np.abs(a[key].astype(float)-b[key].astype(float))
                    if delta.mean() > .01 or np.mean(delta > 0) > .005:
                        raise ValueError('Short RGB replay tolerance exceeded')
                elif key != 'select_action_seconds':
                    np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-5 if key in ('action', 'proposed_action') else 2e-6)
        rows.append({'mode': mode, 'steps': 4, 'queries': 1, 'before_seconds': before, 'after_seconds': after,
            'continuous': str(continuous), 'interrupted': str(interrupted), 'short_replay_equivalent_within_tolerance': True,
            'continuous_sha256': file_hash(continuous / 'budget_partial_000.npz'), 'interrupted_sha256': file_hash(interrupted / 'budget_partial_000.npz')})
    late = late_feedback_probe(p, tuple(m for m in modes if m != 'baseline'))
    if fingerprint() != source:
        raise ValueError('Engineering source changed during verification')
    output = ROOT / output_path
    write_json(output, {'status': 'PASS', 'stage': stage, 'source_sha256': digest(source), 'plan_sha256': digest(p),
        'full_episodes_committed': 0, 'new_states_exposed': False, 'new_P02_states_exposed': False, 'exposed_seed': 910000,
        'results': rows, 'real_late_feedback': late,
        'compute_mode': 'CPU_with_recorded_RGB' if images is not None else 'CUDA_with_live_RGB',
        'recorded_camera_source': str(prior) if images is not None else None,
        'recorded_camera_source_sha256': file_hash(prior) if images is not None else None,
        'scope': 'Real ACT weights, dual128 input and H4 pause/replay plus CPU physical held-cube analytical intervention; expert prelude and recorded-camera CPU replay are engineering only'},
        replace=args.replace_output)
    print('PASS: ' + str(output))


if __name__ == '__main__':
    main()
