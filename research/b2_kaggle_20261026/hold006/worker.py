"""Isolated hold005 executor. Native execution requires root's existing admission.

No transport, scheduler, credential or retry implementation. STOP inside an
episode is UNKNOWN/no replay; only completed-episode boundaries are resumable.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path[:0] = [str(PROJECT), str(HERE/'native_bundle'),
                str(HERE/'native_bundle/lab/src')]
from native_support import Store, Journal, NativeHooks, read, sha, encoded, claim, release, alive
from manipulation_lab.cloud_raw import append_state, packed, verify_episode
from manipulation_lab.specs import TaskSpec
from semantics import WorkspaceActionRejected, IKActionRejected, translate_step_error
from research.b2_kaggle_20261026.hold005.teacher import create_teacher
from research.b2_kaggle_20261026.predicate_core import predicates, FIELDS

PLAN = PROJECT/'reports/b2_kaggle_20261026/hold005/PLAN.json'
PLAN_SHA = 'cf482c94759577e768dfc69db37801c0e7c5acd4aa13c8188aba276f091ff920'
KNOWN = (WorkspaceActionRejected, IKActionRejected)


def freeze_check():
    if sha(PLAN) != PLAN_SHA:
        raise ValueError('HOLD005_PLAN_DRIFT')
    freeze = read(HERE/'FREEZE.json')
    for name, digest in freeze['files'].items():
        if sha(PROJECT/name) != digest:
            raise ValueError('SOURCE_INPUT_DRIFT:'+name)
    return read(PLAN), freeze


def diagnostic(history, spec):
    arrays = {k: [v.tolist() if hasattr(v, 'tolist') else v for v in history[k]]
              for k in (*FIELDS, 'time')}
    value = predicates(arrays, len(history['time'])-1, asdict(spec))
    if value['status'] != 'VALID':
        raise ValueError('PREDICATE_UNKNOWN:'+value['reason'])
    return value


def components(history, spec, diag):
    obj, goal, ee = [history[k][-1][:3] for k in FIELDS[:3]]
    grasp = bool(history['fixed_contact'][-1] and history['moving_contact'][-1])
    elevated = bool(obj[2] >= spec.cube_half_size+spec.lift_height)
    stable = bool(history['linear_speed'][-1] <= spec.max_linear_speed and
                  history['angular_speed'][-1] <= spec.max_angular_speed)
    return {'historical_lifted': diag['historical_lifted'], 'grasped': grasp,
            'elevated': elevated, 'speed_stable': stable,
            'lift_ready': bool(diag['historical_lifted'] and grasp and elevated and stable),
            'planar': math.hypot(obj[0]-goal[0], obj[1]-goal[1]) <= spec.place_tolerance,
            'supported': bool(history['table_contact'][-1] and abs(obj[2]-spec.cube_half_size) < .004),
            'released': bool(history['jaw_open'][-1] and not history['fixed_contact'][-1] and not history['moving_contact'][-1]),
            'retreat': math.dist(obj, ee) >= spec.retreat_distance}


class NativeBackend:
    synthetic = False

    def __init__(self, binding, run):
        # Admission stays with the existing root/controller. It must supply the
        # same finite resource/storage receipt fields as the original worker.
        import platform
        from importlib.metadata import version
        if platform.system() != 'Linux' or os.environ.get('MUJOCO_GL') != 'osmesa':
            raise ValueError('ORIGINAL_LINUX_OSMESA_REQUIRED')
        if sys.version_info[:2] != (3, 13):
            raise ValueError('ORIGINAL_PYTHON313_REQUIRED')
        if binding['status'] != 'LAUNCH_ADMITTED' or binding['run'] != str(run):
            raise ValueError('EXACT_NEW_RUN_ADMISSION_REQUIRED')
        if binding['plan_sha256'] != PLAN_SHA or binding['freeze_sha256'] != sha(HERE/'FREEZE.json'):
            raise ValueError('ADMISSION_SOURCE_DRIFT')
        if binding['boot_id'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip():
            raise ValueError('ADMISSION_BOOT_DRIFT')
        if binding['render_slot_exclusive'] is not True or binding['owner'] != '01a1697a-601b-7c50-bc59-0cda4d940adf':
            raise ValueError('RESOURCE_OWNER_REQUIRED')
        for field in ('public_storage_admission', 'public_resource_grant'):
            if sha(run/binding[field]) != binding[field+'_sha256']:
                raise ValueError('ADMISSION_RECEIPT_DRIFT')
        manifest = read(HERE/'native_bundle/BUNDLE_MANIFEST.json')
        expected = manifest.get('packages', manifest.get('package_versions', {}))
        if not expected:
            raise ValueError('ORIGINAL_PACKAGE_IDENTITY_MISSING')
        for package, wanted in expected.items():
            if version(package) != wanted:
                raise ValueError('PACKAGE_DRIFT:'+package)
        import mujoco
        from manipulation_lab.env import CubeEnv
        self.mj, self.Env = mujoco, CubeEnv
        self.identity = {'synthetic': False, 'packages': expected,
                         'boot_id': binding['boot_id'], 'python': sys.version}

    def hooks(self, journal):
        return NativeHooks(self.mj, journal)

    def construct(self, spec, unit, journal):
        env = self.Env(spec, render=True)
        original = env.solve_ik
        def solve(*args, **kwargs):
            import numpy as np
            journal.hit('IK_calls')
            q, residual = original(*args, **kwargs)
            if not np.isfinite(q).all() or not np.isfinite(residual):
                raise ValueError('NONFINITE_IK')
            return q, residual
        env.solve_ik = solve
        return env

    def boundary(self, run, index):
        pass


def accept_unit(run, unit, identity):
    """Rehash committed artifacts before skipping; never instantiate backend."""
    directory = run/'units'/unit['unit_id']
    commit = read(directory/'COMMITTED.json')
    if commit['unit'] != unit or commit['identity'] != identity:
        raise ValueError('COMMIT_IDENTITY_DRIFT')
    for name, digest in commit['files'].items():
        if sha(directory/name) != digest:
            raise ValueError('COMMITTED_BYTES_DRIFT:'+name)
    verify_episode(directory, read(directory/'manifest.json'))
    return commit


def execute(run, *, mode, resume=False, binding_path=None, fake_factory=None):
    import numpy as np
    import psutil
    run = Path(run).resolve()
    # All experimental output belongs to this revision, never a historical run.
    run.relative_to(PROJECT/'reports/b2_kaggle_20261026/hold006')
    plan, freeze = freeze_check()
    run.mkdir(parents=True, exist_ok=True)
    token = {'pid': os.getpid(), 'created': psutil.Process().create_time(), 'run': str(run)}
    lock = run/'OWNER.json'
    if lock.exists():
        old = read(lock)
        if alive(old):
            raise RuntimeError('OWNER_ALIVE')
        if not resume:
            raise RuntimeError('EXACT_RESUME_REQUIRED_FOR_DEAD_OWNER')
        # Preserve the dead owner's bytes; no deleting stale locks to replay.
        os.rename(lock, run/('OWNER_DEAD_'+str(time.time_ns())+'.json'))
    claim(lock, token)
    try:
        return _execute(run, mode, resume, binding_path, fake_factory, plan, freeze)
    finally:
        release(lock, token)


def _execute(run, mode, resume, binding_path, fake_factory, plan, freeze):
    import numpy as np
    store = Store(run, cap=plan['budget']['max_output_bytes'])
    if mode == 'native' and binding_path is None:
        raise ValueError('EXACT_NATIVE_BINDING_REQUIRED')
    binding = read(binding_path) if binding_path else {}
    identity = {'plan_sha256': PLAN_SHA, 'freeze_sha256': sha(HERE/'FREEZE.json'),
                'run': str(run), 'mode': mode,
                'binding_sha256': sha(binding_path) if binding_path else None}
    opened = run/'OPENED.json'
    if opened.exists():
        if not resume or read(opened)['identity'] != identity:
            raise ValueError('EXACT_RESUME_IDENTITY_REQUIRED')
    else:
        if resume:
            raise ValueError('NO_RUN_TO_RESUME')
        start = binding['wall_started_epoch'] if mode == 'native' else time.time()
        if not isinstance(start, (int, float)) or not math.isfinite(start) or start > time.time():
            raise ValueError('INVALID_ORIGINAL_WALL_START')
        store.write('OPENED.json', {'identity': identity, 'started_epoch': start})
    started = read(opened)['started_epoch']
    if (run/'UNKNOWN.json').exists():
        raise RuntimeError('UNKNOWN_NO_REPLAY_BATCH_CLOSED')
    commits = []
    for unit in plan['units']:
        directory = run/'units'/unit['unit_id']
        if (directory/'COMMITTED.json').exists():
            if len(commits) != plan['units'].index(unit):
                raise ValueError('NONPREFIX_COMMIT')
            commits.append(accept_unit(run, unit, identity))
        elif (directory/'OPENED.json').exists():
            store.write('UNKNOWN.json', {'unit': unit, 'reason': 'INTERRUPTED_OPEN_UNIT_NO_REPLAY'})
            raise RuntimeError('INTERRUPTED_OPEN_UNIT_NO_REPLAY')
    journal = Journal(store, plan['budget']['total_caps'])
    if commits and commits[-1]['calls'] != journal.state():
        raise ValueError('JOURNAL_COMMIT_BOUNDARY_DRIFT')
    def close_batch():
        value = {'identity': identity, 'units': [c['unit'] for c in commits],
            'unit_commits': {u['unit_id']: sha(run/'units'/u['unit_id']/'COMMITTED.json') for u in plan['units']},
            'calls': journal.state(), 'synthetic': mode == 'synthetic', 'independent_roots': 0}
        if (run/'COMMITTED.json').exists():
            if read(run/'COMMITTED.json') != value:
                raise ValueError('BATCH_COMMIT_DRIFT')
        else:
            store.write('COMMITTED.json', value)
        store.write('STATE.json', {'status': 'COMPLETE', 'committed': 8,
                                  'synthetic': mode == 'synthetic'}, replace=True)
        return {'status': 'COMPLETE', 'committed': 8, 'synthetic': mode == 'synthetic'}
    if len(commits) == 8:
        return close_batch()
    if (run/'STOP').exists():
        return {'status': 'PAUSED_BETWEEN_EPISODES', 'committed': len(commits)}
    # No constructor/import of native backend until completed/STOP checks pass.
    deadline = min(started+2400-600, binding.get('stop_new_work_at_epoch', started+2400-600))
    if time.time()+180 > deadline:
        raise RuntimeError('ORIGINAL_TOTAL_WALL_BUDGET_EXHAUSTED')
    try:
        if mode == 'synthetic':
            if fake_factory is None:
                from fake_backend import FakeBackend
                fake_factory = FakeBackend
            backend = fake_factory(plan)
        elif mode == 'native':
            backend = NativeBackend(binding, run)
        else:
            raise ValueError('UNKNOWN_BACKEND')
    except BaseException as exc:
        store.write('UNKNOWN.json', {'unit': None, 'reason': 'BACKEND_SETUP:'+repr(exc),
                    'committed': len(commits), 'not_run': [u['unit_id'] for u in plan['units'][len(commits):]],
                    'synthetic': mode == 'synthetic'})
        raise
    if time.time()-started > 360 and not commits:
        raise RuntimeError('ORIGINAL_SETUP_BUDGET_EXHAUSTED')
    spec = TaskSpec(**plan['task_spec'])
    original = read(PROJECT/'reports/branch1_fresh_batch04_20261023/runtime/ORIGINAL_UNIT_CONTRACT.json')
    store.write('ENVIRONMENT_IDENTITY.json', backend.identity, replace=(run/'ENVIRONMENT_IDENTITY.json').exists())
    for index, unit in enumerate(plan['units'][len(commits):], len(commits)):
        backend.boundary(run, index)
        if (run/'STOP').exists():
            return {'status': 'PAUSED_BETWEEN_EPISODES', 'committed': index}
        if time.time()+180 > deadline:
            raise RuntimeError('ORIGINAL_TOTAL_WALL_BUDGET_EXHAUSTED')
        prefix = 'units/'+unit['unit_id']+'/'
        unit_start = time.monotonic()
        unit_counts = dict(journal.charged)
        store.write(prefix+'OPENED.json', {'unit': unit, 'identity': identity, 'epoch': time.time()})
        env = None
        try:
            def check():
                if time.monotonic()-unit_start >= 170 or time.time() >= deadline:
                    raise RuntimeError('WALL_BUDGET_NO_REPLAY')
                if (run/'STOP').exists():
                    raise RuntimeError('STOP_IN_EPISODE_UNKNOWN_NO_REPLAY')
                store.check()
            def group(label, caps, known=()):
                for key, value in caps.items():
                    if journal.charged[key]-unit_counts[key]+value > plan['budget']['per_episode_caps'][key]:
                        raise RuntimeError('PER_EPISODE_CAP_'+key)
                return journal.group(unit['unit_id']+':'+label, caps, known)
            with backend.hooks(journal):
                try:
                    check()
                    with group('reset', original['reset_caps']):
                        env = backend.construct(spec, unit, journal)
                        journal.hit('resets')
                        obs = env.reset(unit['reset_seed'])
                    history = {}
                    append_state(history, env, obs)
                    reference = next(x for x in plan['inputs'] if x['root'] == unit['root'])['initial_state_reference']
                    actual = {k: np.asarray(history[k][0]).tolist() for k in reference}
                    if actual != reference:
                        raise ValueError('EXACT_INITIAL_STATE_DRIFT')
                    store.write(prefix+'INITIAL.json', actual)
                    for prior in commits:
                        if prior['unit']['root'] == unit['root'] and prior['initial'] != actual:
                            raise ValueError('PAIRED_INITIAL_STATE_DRIFT')
                    teacher = create_teacher(unit['arm'], spec)
                    termination, error = 'timeout', None
                    while env.step_count < 240 and not env.tracker.success:
                        check()
                        phase, target_before = teacher.phase, env.target.copy()
                        before = {k: np.asarray(history[k][-1]).tolist() for k in (*FIELDS, 'time')}
                        with group('query', {'teacher_queries': 1}):
                            journal.hit('teacher_queries')
                            action = teacher.action(env.truth(), env.target)
                        store.append(prefix+'PROPOSALS.jsonl', {'accepted_before': env.step_count,
                            'phase_before': phase, 'phase_after_query': teacher.phase,
                            'action': action.tolist(), 'target_before': target_before.tolist(), 'before': before})
                        try:
                            with group('step', original['step_caps'], KNOWN):
                                journal.hit('step_attempts')
                                try:
                                    obs, reward, done, truncated, info = env.step(action)
                                except ValueError as exc:
                                    translate_step_error(exc)
                                journal.hit('accepted_controls')
                        except KNOWN as exc:
                            termination, error = 'policy_failure', str(exc)
                            break
                        history.setdefault('action', []).append(action.copy())
                        history.setdefault('phase', []).append(phase)
                        append_state(history, env, obs)
                        if env.step_count != len(history['time'])-1:
                            raise ValueError('ACCEPTED_CLOCK_DRIFT')
                        diag = diagnostic(history, spec)
                        if bool(diag['full_success']) != bool(env.tracker.success):
                            raise ValueError('ORIGINAL_SUCCESS_PREDICATE_DISAGREEMENT')
                        store.append(prefix+'ACCEPTED_STEPS.jsonl', {'accepted_step': env.step_count,
                            'phase_before': phase, 'phase_after_query': teacher.phase,
                            'action': action.tolist(), 'target_before': target_before.tolist(),
                            'target_after': env.target.tolist(), 'before': before,
                            'after': {k: np.asarray(history[k][-1]).tolist() for k in (*FIELDS, 'time')},
                            'predicate': diag, 'components': components(history, spec, diag), 'wall_epoch': time.time()})
                        store.write('STATE.json', {'status': 'RUNNING', 'unit': unit['unit_id'],
                            'accepted': env.step_count, 'committed': index, 'elapsed_seconds': time.time()-started,
                            'calls': journal.state(), 'synthetic': backend.synthetic}, replace=True)
                        if done or truncated:
                            termination = 'success' if env.tracker.success else 'timeout'
                            break
                    check()
                    arrays = {k: np.asarray(v) for k, v in history.items()}
                    arrays['action'] = np.asarray(history.get('action', []), dtype=float).reshape(-1, 4)
                    arrays['phase'] = np.asarray(history.get('phase', []), dtype=str)
                    store.write(prefix+'trace.npz', packed(arrays))
                    manifest = {'identity_hash': hashlib.sha256(encoded(identity)).hexdigest(),
                                'identity': {'spec': plan['task_spec'], 'render': True, 'source': 'simulation_expert'}}
                    row = {'identity': manifest['identity_hash'], 'source': 'simulation_expert',
                           'synthetic': backend.synthetic, 'steps': env.step_count,
                           'success': bool(env.tracker.success), 'lifted': bool(env.tracker.lifted),
                           'termination': termination, 'error': error,
                           'trace_sha256': sha(run/prefix/'trace.npz'), 'unit': unit,
                           'predicate': diagnostic(history, spec)}
                    store.write(prefix+'manifest.json', manifest)
                    store.write(prefix+'episode.json', row)
                    verify_episode(run/prefix, manifest)
                finally:
                    if env is not None:
                        with group('close', {'renderer_close': 1}):
                            env.close()
            check()
            files = {name: sha(run/prefix/name) for name in ['trace.npz', 'episode.json',
                     'manifest.json', 'INITIAL.json', 'PROPOSALS.jsonl', 'ACCEPTED_STEPS.jsonl']
                     if (run/prefix/name).exists()}
            commit = {'unit': unit, 'identity': identity, 'initial': actual, 'files': files,
                      'calls': journal.state(), 'synthetic': backend.synthetic}
            store.write(prefix+'COMMITTED.json', commit)
            commits.append(accept_unit(run, unit, identity))
        except BaseException as exc:
            store.write('UNKNOWN.json', {'unit': unit, 'reason': repr(exc), 'committed': index,
                        'not_run': [x['unit_id'] for x in plan['units'][index+1:]],
                        'calls': journal.state(), 'synthetic': backend.synthetic})
            raise
    return close_batch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--mode', choices=['native', 'synthetic'], required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--binding')
    args = parser.parse_args()
    print(json.dumps(execute(args.run, mode=args.mode, resume=args.resume, binding_path=args.binding)))


if __name__ == '__main__':
    main()
