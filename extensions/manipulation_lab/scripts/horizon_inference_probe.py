"""Bounded real ACT/renderer pause/replay check on an already exposed development state.

Each pass stops after <=4 control steps and commits no full research episode.
No checkpoint, old run or reserved/new H01 reset is modified.
"""
import argparse
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from manipulation_lab import env, evaluation
from manipulation_lab.cubeplace_operation import worker_environment
from manipulation_lab.horizon_runtime import PLAN_PATH, load_plan, resource_policy
from manipulation_lab.learning import runtime_identity
from manipulation_lab.operator import fingerprint
from manipulation_lab.storage import ROOT, inside, read_json, write_json, file_hash, digest


def main():
    import os
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--reuse-h4-from', help='Explicit existing engineering probe prefix; never scans latest')
    args = parser.parse_args()
    if not args.name.replace('_', '').isalnum():
        raise ValueError('Simple isolated probe name required')
    os.environ.update(worker_environment())
    os.environ['MANIPULATION_LAB_HORIZON_PLAN'] = str(PLAN_PATH)
    os.environ.pop('MANIPULATION_LAB_RESOURCE_PROFILE', None)
    plan = load_plan(verify_models=True)
    resource_policy(plan)
    model = next(m for m in plan['models'] if m['arm'] == 'B' and m['seed'] == 886102)
    checkpoint = inside(model['checkpoint'])
    original = env.CubeEnv
    # Reuse already validated immutable inputs within this finite engineering process.
    # Formal evaluation retains its full verifier; physics/model/identity/preflight are real.
    evaluation.load_checkpoint = lru_cache(maxsize=1)(evaluation.load_checkpoint)
    evaluation.verify_dataset = lru_cache(maxsize=1)(evaluation.verify_dataset)
    results = []
    for horizon in (4, 1):
        reuse = horizon == 4 and args.reuse_h4_from
        prefix = args.reuse_h4_from if reuse else args.name
        baseline = inside('.runtime/evaluation/' + f'{prefix}_H{horizon}_continuous')
        interrupted = inside('.runtime/evaluation/' + f'{prefix}_H{horizon}_interrupted')
        if reuse:
            for run in (baseline, interrupted):
                evaluation.eval_report(run)
                m = read_json(run / 'manifest.json')
                if m['seeds'] != [910000] or m['identity']['execution_action_steps'] != 4 or m['identity']['checkpoint_sha256'] != model['checkpoint_sha256']:
                    raise ValueError('Reused engineering evidence has different input/model/horizon')
                if any(m['identity']['files'].get(k) != v for k, v in fingerprint().items()):
                    raise ValueError('Reused engineering evidence has changed execution source')
        def execute(run, boundary, resume=False):
            def factory(spec, render):
                instance = original(spec, render=render)
                step = instance.step
                def bounded(action):
                    returned = step(action)
                    if instance.step_count >= boundary:
                        write_json(run / 'STOP', {'reason': 'bounded engineering pause probe'}, replace=True)
                    return returned
                instance.step = bounded
                return instance
            with patch.object(env, 'CubeEnv', factory):
                r = evaluation.evaluate(run, checkpoint, [910000], resume=resume, max_seconds=120,
                    execution_steps=horizon, disk_floor_bytes=256 * 1024**2)
            if r['completed'] != 0 or read_json(run / 'progress.json')['status'] != 'PAUSED':
                raise ValueError('Probe must pause and produce no full evaluation outcome')
        if not reuse:
            execute(baseline, 4)
            execute(interrupted, 2)
        before = read_json(interrupted / 'elapsed.json')['seconds'] if not reuse else None
        partial_path = (next((interrupted / 'partial_history').glob('*.npz')) if reuse
                        else interrupted / 'budget_partial_000.npz')
        partial = np.load(partial_path, allow_pickle=False)
        assert len(partial['action']) == 2
        first_actions = partial['action'].copy()
        partial.close()
        if not reuse:
            execute(interrupted, 4, resume=True)
        after = read_json(interrupted / 'elapsed.json')['seconds']
        if before is not None and after < before:
            raise ValueError('Resume reset active budget')
        with np.load(baseline / 'budget_partial_000.npz') as a, np.load(interrupted / 'budget_partial_000.npz') as b:
            assert len(a['action']) == len(b['action']) == 4
            np.testing.assert_allclose(b['action'][:2], first_actions, rtol=0, atol=1e-5)
            differences = {}
            for key in a.files:
                if key in ('phase', 'time', 'query_offset', 'fixed_contact', 'moving_contact', 'table_contact', 'jaw_open'):
                    np.testing.assert_array_equal(a[key], b[key])
                elif key != 'select_action_seconds':
                    delta = np.abs(a[key].astype(float) - b[key].astype(float))
                    differences[key] = {'max_abs': float(delta.max()), 'mean_abs': float(delta.mean())}
                    if key.startswith('observation.images.'):
                        if delta.mean() > .01 or np.mean(delta > 0) > .005:
                            raise ValueError('Short-replay RGB variation exceeds the bounded engineering tolerance')
                    else:
                        np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-5 if key == 'action' else 2e-6)
                        np.testing.assert_array_equal(a[key][0], b[key][0]) if key in ('object_pose', 'goal_pose', 'ee_pose', 'observation.state') else None
            np.testing.assert_array_equal(b['query_offset'], np.arange(4) % horizon)
            queries = int((b['query_offset'] == 0).sum())
        results.append({'horizon': horizon, 'continuous': str(baseline), 'interrupted': str(interrupted),
                        'steps': 4, 'chunk_queries': queries, 'before_seconds': before, 'after_seconds': after,
                        'short_replay_equivalent_within_tolerance': True, 'differences': differences,
                        'continuous_partial_sha256': file_hash(baseline / 'budget_partial_000.npz'),
                        'interrupted_partial_sha256': file_hash(interrupted / 'budget_partial_000.npz'),
                        'reuse_existing_H4_evidence': bool(reuse)})
    output = ROOT / '.runtime/preparation' / args.name / 'REAL_INFERENCE.json'
    write_json(output, {'status': 'PASS', 'scope': 'real ACT CUDA + MuJoCo dual128 RGB, mid-episode pause/replay',
        'source_sha256': digest(fingerprint()), 'plan_sha256': digest(plan),
        'checkpoint_sha256': file_hash(checkpoint / 'state.pt'), 'runtime': runtime_identity(),
        'exposed_seed': 910000, 'full_episodes_committed': 0, 'new_H01_states_exposed': False, 'results': results})
    print('PASS: ' + str(output))


if __name__ == '__main__':
    main()
