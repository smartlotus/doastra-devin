"""Bounded original-train expert/replay check, invoked only by an authorized worker."""
import time

import numpy as np

from .control_memory import ControlMemory, RESET_TARGET
from .runner import append_state, packed, reset_for_profile, save_progress, restore_progress
from .runtime import RunLock, archive_dead_worker_lock, preflight, should_stop, stop_path
from .specs import TaskSpec
from .storage import ROOT, atomic_write, digest, file_hash, identity, inside, read_json, write_json, archive_sources
from .telemetry import durable_elapsed, progress


def run_cp1(run, freeze, *, resume=False, max_seconds=600):
    from .env import CubeEnv
    from .expert import ScriptedExpert
    run, freeze = inside(run), inside(freeze)
    envelope = read_json(freeze)
    plan = envelope['payload']
    if digest(plan) != envelope['sha256'] or len(plan['CP1']) != 4:
        raise ValueError('Invalid CP1 initial-state freeze')
    if not 60 <= max_seconds <= 600:
        raise ValueError('CP1 active budget must be between 60 and 600 seconds')
    spec = TaskSpec(**plan['task_spec'])
    if file_hash(ROOT / 'datasets/c_base_v2_pool_20261001/bundle.json') != plan['bundle_file_sha256']:
        raise ValueError('Original training bundle changed')
    if file_hash(ROOT / 'src/manipulation_lab/env.py') != plan['environment_sha256']:
        raise ValueError('Frozen environment changed')
    contract = {'code': identity(spec, False), 'freeze_sha256': file_hash(freeze), 'max_seconds': max_seconds,
                'jobs': [[row['id'], mode] for row in plan['CP1'] for mode in ('expert', 'replay')]}
    if resume:
        manifest = read_json(run / 'manifest.json')
        if manifest['identity'] != contract or file_hash(run / 'source.zip') != manifest['source_archive_sha256']:
            raise ValueError('CP1 recovery identity changed')
        archive_dead_worker_lock(run)
    with RunLock(run):
        if not resume:
            preflight(render=False, run=run)
            run.mkdir(parents=True, exist_ok=False)
            write_json(run / 'manifest.json', {'identity': contract, 'identity_hash': digest(contract),
                        'source_archive_sha256': archive_sources(run, contract['code'])})
        else:
            if stop_path(run).exists():
                stop_path(run).unlink()
            preflight(render=False, run=run)
        used, start = durable_elapsed(run), time.monotonic()
        for index, (episode_id, mode) in enumerate(contract['jobs']):
            dest = run / 'units' / f'{index:03d}'
            if dest.exists():
                receipt = read_json(dest / 'receipt.json')
                if receipt['identity'] != digest(contract) or file_hash(dest / 'trace.npz') != receipt['trace_sha256']:
                    raise ValueError('CP1 committed unit changed')
                if not receipt['passed']:
                    return receipt
                continue
            elapsed = used + time.monotonic() - start
            if should_stop(run) or max_seconds - elapsed < 60:
                progress(run, 'CP1', 'PAUSED' if should_stop(run) else 'BUDGET_EXHAUSTED', index, 8,
                         elapsed=elapsed, budget=max_seconds)
                return {'complete': False, 'done': index}
            row = next(r for r in plan['CP1'] if r['id'] == episode_id)
            source = inside(row['source_run'])
            if file_hash(source / 'manifest.json') != row['source_manifest_sha256']:
                raise ValueError('Original source manifest changed')
            original = source / 'episodes' / f"{row['source_index']:03d}" / 'trace.npz'
            if file_hash(original) != row['trace_sha256']:
                raise ValueError('Original train trajectory changed')
            with np.load(original, allow_pickle=False) as blob:
                actions, initial_state = blob['action'].copy(), blob['observation.state'][0].copy()
                goal, obj = blob['goal_pose'][0].copy(), blob['object_pose'][0].copy()
            history, maximum_error = {'action': [], 'phase': []}, 0.
            memory = ControlMemory('executed_target_v1', max_delta=spec.max_delta)
            expert = ScriptedExpert(spec)
            progress(run, 'CP1', 'RUNNING', index, 8, elapsed=elapsed, budget=max_seconds, episode=episode_id, mode=mode)
            with CubeEnv(spec, render=False) as env:
                checkpoint = run / f'checkpoint_{index:03d}.npz'
                if checkpoint.exists():
                    history, _ = restore_progress(checkpoint, env, expert)
                    for action in history['action']:
                        memory.commit(action)
                    np.testing.assert_allclose(RESET_TARGET + memory.displacement, env.target, rtol=0, atol=1e-6)
                else:
                    obs = reset_for_profile(env, row['seed'], 'default')
                    np.testing.assert_allclose(obs['observation.state'], initial_state, rtol=0, atol=1e-6)
                    np.testing.assert_allclose(env.truth().object_pose, obj, rtol=0, atol=1e-6)
                    np.testing.assert_allclose(env.truth().goal_pose, goal, rtol=0, atol=1e-6)
                    append_state(history, env, obs)
                while not env.tracker.success and env.step_count < spec.max_steps:
                    elapsed = used + time.monotonic() - start
                    if should_stop(run) or elapsed >= max_seconds:
                        save_progress(checkpoint, env, expert, history, elapsed)
                        write_json(run / 'elapsed.json', {'seconds': elapsed}, replace=True)
                        progress(run, 'CP1', 'PAUSED' if should_stop(run) else 'BUDGET_EXHAUSTED', index, 8,
                                 elapsed=elapsed, budget=max_seconds, episode_step=env.step_count)
                        return {'complete': False, 'done': index}
                    if mode == 'replay' and env.step_count >= len(actions):
                        break
                    action = actions[env.step_count] if mode == 'replay' else expert.action(env.truth(), env.target)
                    obs, *_ = env.step(action)
                    memory.commit(action)
                    error = float(np.max(np.abs(RESET_TARGET + memory.displacement - env.target)))
                    maximum_error = max(maximum_error, error)
                    if error > 1e-6:
                        raise ValueError('Causal target reconstruction exceeds frozen 1e-6 m tolerance')
                    history['action'].append(action.copy())
                    history['phase'].append(mode)
                    append_state(history, env, obs)
                    if env.step_count % 10 == 0:
                        elapsed = used + time.monotonic() - start
                        save_progress(checkpoint, env, expert, history, elapsed)
                        progress(run, 'CP1', 'RUNNING', index, 8, elapsed=elapsed, budget=max_seconds,
                                 episode=episode_id, mode=mode, episode_step=env.step_count)
                passed = bool(env.tracker.success and maximum_error <= 1e-6)
                arrays = {key: np.asarray(value) for key, value in history.items()}
                staging = run / 'units' / f'.pending-{index:03d}'
                staging.mkdir(parents=True, exist_ok=False)
                atomic_write(staging / 'trace.npz', packed(arrays))
                receipt = {'identity': digest(contract), 'index': index, 'episode': episode_id, 'mode': mode,
                           'steps': env.step_count, 'success': bool(env.tracker.success), 'max_target_error_m': maximum_error,
                           'passed': passed, 'trace_sha256': file_hash(staging / 'trace.npz')}
                write_json(staging / 'receipt.json', receipt)
                staging.rename(dest)
            elapsed = used + time.monotonic() - start
            write_json(run / 'elapsed.json', {'seconds': elapsed}, replace=True)
            progress(run, 'CP1', 'RUNNING' if passed else 'FAILED', index + 1, 8, elapsed=elapsed, budget=max_seconds)
            if not passed:
                return receipt
        result = {'complete': True, 'passed': True, 'episodes': 8}
        from .cubeplace_acceptance import verify_cp1
        result['verified_evidence'] = verify_cp1(run, freeze)
        write_json(run / 'CP1_RESULT.json', result, replace=True)
        progress(run, 'CP1', 'COMPLETE', 8, 8, elapsed=used + time.monotonic() - start, budget=max_seconds)
        return result
