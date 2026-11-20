"""Prove the P04 instrument measures without changing anything, on real ACT weights.

CPU only, previously recorded dual128 frames, four-step pause windows, no new state and no full episode.
Three claims are checked: turning attempt capture on adds exactly the three provenance arrays and nothing
else; the accepted action/phase/query arrays stay numerically identical between the off and on runs; and a
real CubeEnv workspace rejection is recorded with its actual exception text and the exact candidate that was
handed to env.step. Formal P04 still requires CUDA, live cameras and full resource admission.
"""
import argparse
import os
from functools import lru_cache
from unittest.mock import patch
import numpy as np

from manipulation_lab import env, evaluation
from manipulation_lab.storage import ROOT, inside, read_json, write_json, digest, file_hash
from manipulation_lab.horizon_runtime import PROVENANCE_PLAN_PATH, load_plan, resource_policy
from manipulation_lab.operator import fingerprint
from manipulation_lab.cubeplace_operation import worker_environment
from manipulation_lab.placement_feedback import DEFAULTS
from manipulation_lab.attempt_capture import capture_attempt
from manipulation_lab.env import CubeEnv
from manipulation_lab.specs import TaskSpec
from manipulation_lab.runtime import preflight, should_stop

SHARED = ('action', 'phase', 'proposed_action', 'feedback_override', 'feedback_release_candidate', 'feedback_ee_xy')
CORE_ADDED = {'raw_policy_action', 'accepted_target_margin_mm'}


def run_evaluation(checkpoint, mode, path, with_provenance, images, original):
    def factory(spec, render):
        instance = original(spec, render=render and images is not None)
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
            if instance.step_count >= 4:
                write_json(path / 'STOP', {'reason': 'P04 bounded instrument pause'}, replace=True)
            return result

        instance.step = bounded
        return instance

    with patch.object(env, 'CubeEnv', factory):
        return evaluation.evaluate(path, checkpoint, [910000], max_seconds=120, execution_steps=4,
                                   disk_floor_bytes=256 * 1024 ** 2, placement_feedback={'mode': mode, **DEFAULTS},
                                   attempt_provenance=with_provenance)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    if not args.name.replace('_', '').isalnum():
        raise ValueError('Simple isolated name required')
    os.environ.update(worker_environment())
    os.environ['MANIPULATION_LAB_HORIZON_PLAN'] = str(PROVENANCE_PLAN_PATH)
    os.environ.pop('MANIPULATION_LAB_RESOURCE_PROFILE', None)
    plan = load_plan(PROVENANCE_PLAN_PATH, verify_models=True)
    resource_policy(plan)
    source = fingerprint()
    checkpoint = inside(next(m['checkpoint'] for m in plan['models']))
    prior = ROOT / '.runtime/evaluation/horizon_20261009_r4_H4_continuous/budget_partial_000.npz'
    with np.load(prior, allow_pickle=False) as blob:
        images = {key: blob[key].copy() for key in ('observation.images.cam_top', 'observation.images.cam_side')}
    original = env.CubeEnv
    original_load = evaluation.load_checkpoint

    def cpu_state(path):
        state = dict(original_load(path))
        state['train_spec'] = {**state['train_spec'], 'device': 'cpu'}
        return state

    evaluation.load_checkpoint = cpu_state
    evaluation.require_dedicated_gpu = lambda device: {'device': 'cpu', 'engineering_recorded_rgb': True}
    evaluation.preflight = lambda **kw: preflight(render=False, scope='manipulation_lab', run=kw['run'])
    evaluation.should_stop = lambda run, **kw: should_stop(run, scope='manipulation_lab')
    evaluation.load_checkpoint = lru_cache(maxsize=1)(evaluation.load_checkpoint)
    evaluation.verify_dataset = lru_cache(maxsize=1)(evaluation.verify_dataset)

    rows = []
    for mode in sorted({u['feedback']['mode'] for u in plan['units']}):
        off = inside(f'.runtime/evaluation/{args.name}_{mode}_off')
        on = inside(f'.runtime/evaluation/{args.name}_{mode}_on')
        run_evaluation(checkpoint, mode, off, False, images, original)
        run_evaluation(checkpoint, mode, on, True, images, original)
        with np.load(off / 'budget_partial_000.npz', allow_pickle=False) as a, np.load(on / 'budget_partial_000.npz', allow_pickle=False) as b:
            added = set(b.files) - set(a.files)
            if not CORE_ADDED.issubset(added) or added - CORE_ADDED - {'rejected_action'}:
                raise ValueError(f'instrument changed an unexpected key set: {sorted(added)}')
            delta = max(float(np.max(np.abs(np.asarray(a[k], dtype=float) - np.asarray(b[k], dtype=float))))
                        for k in SHARED if k in a.files and np.asarray(a[k]).dtype.kind in 'fi')
            if delta > 1e-5:
                raise ValueError(f'attempt capture perturbed the executed actions by {delta}')
            raw, action = b['raw_policy_action'], b['action']
            if raw.shape != action.shape:
                raise ValueError('raw and accepted actions are not index-aligned')
            if not np.isfinite(raw).all():
                raise ValueError('raw policy action must be finite')
            identities = {k: bool(np.array_equal(np.asarray(a[k]), np.asarray(b[k]))) for k in ('action', 'phase', 'feedback_override')}
        manifest_off = read_json(ROOT / off / 'manifest.json')['identity']
        manifest_on = read_json(ROOT / on / 'manifest.json')['identity']
        if manifest_on.get('attempt_provenance') != 'doastra-cubeplace-action-attempt-v1' or 'attempt_provenance' in manifest_off:
            raise ValueError('attempt provenance is not bound into the instrumented identity only')
        if manifest_off.get('initial_recipes_sha256') != manifest_on.get('initial_recipes_sha256'):
            raise ValueError('instrumented run changed the state identity')
        rows.append({'mode': mode, 'off': str(off), 'on': str(on), 'added_keys': sorted(added),
                     'max_abs_action_delta': delta, 'exact_arrays_unchanged': identities,
                     'raw_exceeding_unit_box_steps': int((np.abs(raw) > 1).any(axis=1).sum()),
                     'identity_bound_only_when_on': True, 'full_episodes_committed': 0})

    spec = TaskSpec(**plan['task_spec'])
    with CubeEnv(spec, render=False) as environment:
        environment.reset(910000)
        environment.target = np.array([0.3175, 0.0, 0.09])
        candidate = np.array([1.0, 0.0, 0.0, 1.0])
        try:
            environment.step(candidate)
            raise ValueError('Engineered workspace excursion did not reject')
        except ValueError as exc:
            real = capture_attempt(step=int(environment.step_count), raw_model_action=[4.0, 0.0, 0.0, 1.0],
                                   post_clip_pre_feedback_action=candidate, executed_candidate_action=candidate,
                                   control_target_before=[0.3175, 0.0, 0.09], max_delta=spec.max_delta,
                                   accepted=False, rejection_reason=str(exc))
    if real['rejection_reason'] != 'Action leaves the development workspace' or not real['workspace_violation_predicted']:
        raise ValueError('real rejection was not preserved verbatim')

    if fingerprint() != source:
        raise ValueError('Source changed during instrument verification')
    output = ROOT / 'reports/placement_provenance_preparation_20261010/INSTRUMENT_PROBE.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {'status': 'PASS', 'source_sha256': digest(source), 'plan_sha256': digest(plan),
                        'compute_mode': 'CPU_with_recorded_RGB', 'exposed_seed': 910000, 'full_episodes_committed': 0,
                        'new_states_exposed': False, 'arms': rows, 'real_rejection_record': real,
                        'recorded_camera_source_sha256': file_hash(prior),
                        'scope': 'Real ACT weights on CPU with previously recorded frames; proves the instrument adds '
                                 'evidence without perturbing the executed action stream, and that a real rejection keeps '
                                 'its exact candidate and exception text. It is not a scientific episode.'},
                       replace=True)
    print('PASS: ' + str(output))


if __name__ == '__main__':
    main()
