"""Frozen native A03 matrix. Unknown effects stop the shard and never replay.

The CLI has only a start operation. Native imports are intentionally confined
to main; run() supports small CPU fixtures without models or MuJoCo.
"""
from __future__ import annotations

from dataclasses import asdict
import gzip
import hashlib
import json
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .a03_baseline_qualification import (ambient, calibrate, envelope, numeric_truth,
                                         renderer_environment, summary, tree_fingerprint)
from .execution_arms import ARMS, ExecutionArm
from .native_interface import Budget, array_sha, commit, identity, sha, window
from .proposals import CAMERAS, JOINTS


class Boundary(RuntimeError):
    """A known boundary before the next operation, never a retry instruction."""


class MatrixBudget(Budget):
    """Use the frozen scientific evidence cap, rather than A02's 128 MiB cap."""

    def guard(self):
        if time.monotonic() >= self.spec['deadline_monotonic']:
            raise Boundary('ACTIVE_DEADLINE')
        for directory in (self.root, Path(self.spec.get('stop_root', '/kaggle/working'))):
            for name in ('STOP', 'STOP.json'):
                path = directory / name
                if not path.exists():
                    continue
                if name == 'STOP.json':
                    request = json.loads(path.read_bytes())
                    scope = request.get('run_id')
                    if scope is not None and scope != self.spec['run_id']:
                        continue
                raise Boundary('USER_STOP')
        if shutil.disk_usage(self.root).free < self.spec.get('min_free_bytes', 12*1024**3):
            raise Boundary('FREE_SPACE')
        # Reserve a little room for final summaries and the gzip footer.
        used = sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
        if used >= self.spec['evidence_cap_bytes'] - 1024**2:
            raise Boundary('EVIDENCE_CAP')


def physical_reset_sha(env):
    """Exact original retained-P1 / AB-B full reset-vector namespace."""
    fields = ('qpos', 'qvel', 'act', 'ctrl', 'mocap_pos', 'mocap_quat', 'qacc_warmstart')
    values = {name: np.asarray(getattr(env.data, name)) for name in fields}
    values.update(time=np.asarray(env.data.time, dtype=np.float64),
                  target_body_position=env.model.body_pos[env.sign_body],
                  wrapper_step=np.asarray(env.current_step, dtype=np.int64))
    hasher = hashlib.sha256()
    for key, value in sorted(values.items()):
        for field in (key, str(value.dtype), repr(value.shape)):
            hasher.update(field.encode())
        hasher.update(np.ascontiguousarray(value).tobytes())
    return hasher.hexdigest()


def refuse_replay(evidence):
    """Staged pinned inputs and scaffold receipts are not scientific attempts."""
    markers = ('BUDGET.json', 'ROOTS_MATERIALIZED.json', 'AB_A_MECHANISM_RESULT.json', 'EPISODES.json')
    if (any((evidence / name).exists() for name in markers)
            or any(evidence.glob('ROOT_*.npz')) or any(evidence.glob('TRACE_*.jsonl.gz'))):
        raise FileExistsError('Existing scientific evidence must be reconciled; no automatic replay')


def validate_spec(spec):
    roots, units = spec['roots'], spec['units']
    if not roots or len(roots) > 24 or not units or len(units) > 288:
        raise ValueError('Empty or oversized frozen matrix')
    ids = [r['root_id'] for r in roots]
    seeds = [r['reset_seed'] for r in roots]
    if len(set(ids)) != len(ids) or len(set(seeds)) != len(seeds):
        raise ValueError('Duplicate frozen root or seed')
    for root in roots:
        if root['condition'] != 'home' or type(root['reset_seed']) is not int:
            raise ValueError('Only explicit home reset seeds are registered')
        for item in spec['forbidden_seeds_ranges']:
            low, high = (item['start'], item['end']) if isinstance(item, dict) else item
            if low <= root['reset_seed'] <= high:
                raise ValueError('Root seed intersects exposed population')
    cells, names = set(), set()
    for position, unit in enumerate(units):
        name = str(unit['unit_id'])
        cell = (unit['root_id'], unit['head'], unit['arm'])
        if (not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name)
                or name in names or cell in cells or unit['root_id'] not in ids
                or unit['head'] not in (6101, 6102) or unit['arm'] not in ARMS
                or type(unit['order']) is not int
                or (position and unit['order'] <= units[position-1]['order'])):
            raise ValueError('Invalid, duplicate or unordered frozen unit')
        for key in ('query_seed', 'shadow_seed', 'lag_seed'):
            if type(unit[key]) is not int or unit[key] < 0:
                raise ValueError('Explicit nonnegative unit RNG seeds required')
        cells.add(cell)
        names.add(name)
    limits = spec['limits']
    if (limits['initial_controls'] != 0 or limits.get('optimizer_updates', limits.get('updates')) != 0
            or limits['restores'] != 0 or not 0 < spec.get('max_controls', 1000) <= 1000
            or limits['controls'] > 288000 or limits['physics_steps'] != 50*limits['controls']
            or not 0 < spec['active_seconds'] <= 14400
            or not 2*1024**2 <= spec['evidence_cap_bytes'] <= 2*1024**3
            or not math.isfinite(spec['deadline_monotonic'])
            or not spec['run_id'] or not spec['binding']):
        raise ValueError('Frozen matrix budget or identity differs')
    if spec['action_bounds_m'] != [[.075, -.17], [.39, .17]]:
        raise ValueError('Native action envelope differs')


class Journal:
    """One gzip stream per unit, sync every query and committed control."""

    def __init__(self, path):
        self.raw = path.open('xb')
        self.stream = gzip.GzipFile(filename='', mode='wb', fileobj=self.raw, mtime=0)
        self.logging_seconds = 0.

    def write(self, value):
        start = time.perf_counter()
        self.stream.write((json.dumps(value, allow_nan=False, separators=(',', ':'))+'\n').encode())
        self.stream.flush()
        self.raw.flush()
        os.fsync(self.raw.fileno())
        self.logging_seconds += time.perf_counter()-start

    def close(self):
        self.stream.close()
        self.raw.flush()
        os.fsync(self.raw.fileno())
        self.raw.close()


def reset(env, root, budget, label, success_predicate):
    budget.reserve(f'{label}:reset', resets=1, renders=1)
    env.target_xy = None
    observation, _ = env.reset(seed=root['reset_seed'])
    if (env.current_step != 0 or env.model.opt.timestep != .002
            or not np.isfinite(env.data.qpos).all()
            or not np.array_equal(env.model.body_pos[env.sign_body, :2], env.sign_home_xy)):
        raise ValueError('Native standard home reset differs or nonfinite qpos')
    initial = window([observation, observation], 0)
    row = dict(root_id=root['root_id'], reset_seed=root['reset_seed'], condition='home',
               physical_root_sha256=physical_reset_sha(env),
               initial_observation_sha256=initial.observation_sha256,
               initial_rgb_sha256={name: array_sha(observation[name]) for name in CAMERAS},
               initial_success=bool(success_predicate(env)), truth=numeric_truth(env))
    budget.completed()
    return observation, row


def materialize(spec, evidence, budget, env, success_predicate):
    rows, seen = [], set(spec['forbidden_root_sha256'])
    expected = spec.get('expected_roots', {})
    for index, root in enumerate(spec['roots']):
        observation, row = reset(env, root, budget, f'materialize{index}', success_predicate)
        if row['physical_root_sha256'] in seen:
            raise ValueError('Physical root collision; no substitution permitted')
        seen.add(row['physical_root_sha256'])
        if root['root_id'] in expected and any(row[key] != value for key, value in expected[root['root_id']].items()):
            raise ValueError('Cross-shard materialized root differs')
        path = evidence / f'ROOT_{index:02d}.npz'
        with path.open('xb') as stream:
            np.savez_compressed(stream, **{key: observation[key] for key in (*CAMERAS, *JOINTS)},
                                qpos=env.data.qpos, qvel=env.data.qvel,
                                mocap_pos=env.data.mocap_pos, mocap_quat=env.data.mocap_quat)
            stream.flush()
            os.fsync(stream.fileno())
        rows.append(row | dict(snapshot=path.name, snapshot_sha256=sha(path)))
    commit(evidence / 'ROOTS_MATERIALIZED.json', dict(run_id=spec['run_id'], binding=spec['binding'],
        roots=rows, namespace='ORIGINAL_P1_FULL_RESET_VECTOR', before_first_policy_episode=True))
    return {row['root_id']: row for row in rows}


def episode(spec, evidence, budget, env, mj, codec, policy, unit, root, physical,
            core, calibration, prepare_history, success_predicate):
    started, before = time.perf_counter(), budget.counts.copy()
    path = evidence / f"TRACE_{unit['unit_id']}.jsonl.gz"
    journal = Journal(path)
    trace_hash = hashlib.sha256()
    query_times, step_times = [], []
    controls, first_success, status, reason = 0, None, 'TECHNICAL_UNKNOWN', None
    reset_seconds = None
    arm = None
    component_events = dict(continue_old=0, replace=0, forced=0, shadow=0, invalid=0)
    try:
        observation, live = reset(env, root, budget, unit['unit_id'], success_predicate)
        if any(live[key] != physical[key] for key in (
                'physical_root_sha256', 'initial_observation_sha256', 'initial_rgb_sha256', 'initial_success')):
            raise ValueError('Episode reset differs from pre-materialized physical root or pixels')
        journal.write(dict(kind='initial', run_id=spec['run_id'], binding=spec['binding'],
                           unit=unit, root=live))
        reset_seconds = time.perf_counter()-started
        trace_hash.update((identity(live)+'\n').encode())
        kwargs = dict(source_id=f"fte{unit['head']}", layout='fte6', policy_seed=unit['query_seed'])
        if unit['arm'] == 'H6_shadow':
            kwargs.update(shadow_seed=unit['shadow_seed'], shadow_controls=range(spec.get('max_controls', 1000)))
        if unit['arm'] == 'RDE':
            kwargs['lag_seed'] = unit['lag_seed']
        if unit['arm'] == 'PACE':
            kwargs.update(pace_core=core, pace_calibration=calibration)
        arm = ExecutionArm(unit['arm'], **kwargs)
        current = window([observation, observation], 0)
        if live['initial_success']:
            status, reason = 'INVALID_INITIAL', 'ORIGINAL_NATIVE_INITIAL_SUCCESS'
        else:
            for control in range(spec.get('max_controls', 1000)):
                budget.guard()
                due = arm.queries_due(current)
                kinds, query_records, queried_frames = iter(due), [], []

                def predict(frames, generator):
                    kind = next(kinds)
                    charge = 'shadow_queries' if kind == 'shadow' else 'active_queries'
                    budget.reserve(f"{unit['unit_id']}:{control}:{kind}", **{charge: 1})
                    copied, _ = prepare_history(frames[0], frames[1],
                        previous_step=max(0, control-1), current_step=control)
                    prepared = identity(tree_fingerprint(copied))
                    rng_before = identity(ambient())
                    start = time.perf_counter()
                    feature, actions = policy.chunk(copied, return_feature=True)
                    seconds = time.perf_counter()-start
                    feature, actions = np.asarray(feature), np.asarray(actions)
                    if feature.shape != (266,) or not np.isfinite(feature).all():
                        raise ValueError('Expected finite post-encoder 266-vector')
                    if identity(ambient()) != rng_before:
                        raise ValueError('FTE changed ambient RNG')
                    # Envelope is checked only on the selected immediate action.
                    # Retain every future raw lane, including unexecuted violations.
                    raw = actions.tolist()
                    if actions.dtype != np.float32 or actions.shape != (6, 2) or not np.isfinite(actions).all():
                        raise ValueError('Malformed native FTE chunk')
                    record = dict(kind=kind, feature_sha256=array_sha(feature),
                        feature_scope='POST_ENCODER_266_FTE_INPUT', raw_actions=raw,
                        actions_sha256=array_sha(actions), copied_model_observation_sha256=prepared,
                        seconds=seconds)
                    query_records.append(record)
                    queried_frames.append(copied)
                    journal.write(dict(kind='query', control=control, query=record))
                    query_times.append(seconds)
                    budget.completed()
                    return actions

                decision = arm.decide(current, predict)
                actual = tuple('shadow' if query.shadow else 'active' for query in decision.queries)
                if actual != due or next(kinds, None) is not None:
                    raise ValueError('Query preview and execution differ')
                bindings = []
                for query, frames in zip(decision.queries, queried_frames, strict=True):
                    _, raw_sha = prepare_history(frames[0], frames[1],
                        previous_step=max(0, query.input_control-1), current_step=query.input_control)
                    bindings.append(dict(input_control=query.input_control,
                        query_control=query.query_control, available_control=query.available_control,
                        raw_model_input_sha256=raw_sha, shadow=query.shadow))
                decision_value = asdict(decision)
                try:
                    envelope(decision.action, spec['action_bounds_m'])
                except ValueError:
                    arm.ledger.record_invalid()
                    component_events['invalid'] += 1
                    journal.write(dict(kind='invalid', control=control, decision=decision_value,
                                       query_bindings=bindings,
                                       envelope_status='SELECTED_ACTION_OUTSIDE_ENVELOPE'))
                    trace_hash.update((identity(dict(control=control, action=decision.action,
                        queries=[asdict(q) for q in decision.queries if not q.shadow],
                        query_bindings=[b for b in bindings if not b['shadow']]))+'\n').encode())
                    status, reason = 'VALID_POLICY_FAILURE', 'SELECTED_ACTION_OUTSIDE_ENVELOPE'
                    break
                action = np.asarray(decision.action, dtype=np.float32)
                before_truth = numeric_truth(env)
                budget.reserve(f"{unit['unit_id']}:{control}:native", controls=1, physics_steps=50, renders=1)
                start = time.perf_counter()
                observation, reward, terminated, truncated, info = env.step(action)
                seconds = time.perf_counter()-start
                if (env.current_step != control+1
                        or not math.isclose(env.data.time-before_truth['time'], .1, abs_tol=1e-10, rel_tol=0)
                        or not np.array_equal(env.data.mocap_pos[env.mocap_id, :2].astype(np.float32), action)
                        or bool(terminated) != bool(success_predicate(env))):
                    raise ValueError('Native physical target, substeps, clock or success differs')
                if truncated and control+1 != 1000:
                    raise ValueError('Unexpected native early truncation')
                next_window = window([current.current.model_observation(), observation], control+1)
                arm.acknowledge(control)
                truth = dict(before=before_truth, after=numeric_truth(env),
                             dxy=float(info['dxy']), dyaw=float(info['dyaw']))
                events = dict(continue_old=decision.reason == 'CONTINUE_ALIGNED_OLD',
                              replace=decision.reason == 'REPLACE_REQUESTED', forced=decision.forced,
                              shadow='shadow' in actual, invalid=False)
                for key, occurred in events.items():
                    component_events[key] += int(occurred)
                record = dict(control=control, input_sha256=current.observation_sha256,
                    input_joints=[list(current.previous.joints), list(current.current.joints)],
                    decision=decision_value, action=action.tolist(), envelope_status='LEGAL',
                    observation_sha256=next_window.observation_sha256,
                    integration_sha256=array_sha(codec.integration(env, mj)), truth=truth,
                    reward=float(reward), terminated=bool(terminated), truncated=bool(truncated), events=events)
                record['query_bindings'] = bindings
                # Active scientific digest excludes arm names, shadow calls and timing.
                active = dict(record)
                active.pop('decision')
                active.pop('events')
                active['query_bindings'] = [b for b in bindings if not b['shadow']]
                active['queries'] = [asdict(q) for q in decision.queries if not q.shadow]
                active['inputs'] = [{k: v for k, v in q.items() if k not in ('seconds', 'kind')}
                                    for q in query_records if q['kind'] == 'active']
                active['contributions'] = [{k: v for k, v in asdict(c).items() if k != 'plan_id'}
                                           for c in decision.contributions]
                active['next_query_at'] = decision.next_query_at
                trace_hash.update((identity(active)+'\n').encode())
                journal.write(dict(kind='control', trace=record, native_seconds=seconds))
                budget.completed()
                controls += 1
                step_times.append(seconds)
                current = next_window
                if terminated:
                    first_success = controls
                    status, reason = 'SUCCESS', 'ORIGINAL_NATIVE_FULL_SUCCESS'
                    break
                if truncated:
                    status, reason = 'VALID_POLICY_FAILURE', 'NATIVE_HORIZON'
                    break
            else:
                status, reason = 'VALID_POLICY_FAILURE', 'CONTROL_HORIZON'
    except Exception as error:
        reason = f'{type(error).__name__}: {error}'[:1200]
        status = 'TECHNICAL_UNKNOWN'
        journal.write(dict(kind='technical_unknown', reason=reason, pending=budget.value['pending']))
    finally:
        journal.write(dict(kind='terminal', status=status, termination_reason=reason,
                           first_success_control=first_success, full_success=status == 'SUCCESS'))
        journal.close()
    counts = {key: budget.counts[key]-before[key] for key in before}
    trace_hash.update((identity(dict(status=status, reason=reason, controls=controls,
                                    first_success_control=first_success))+'\n').encode())
    return dict(**unit, status=status, attempt_status=status, termination_reason=reason,
        native_controls=controls, controls=controls, counts=counts,
        physical_root_sha256=physical['physical_root_sha256'], first_success_control=first_success,
        full_success=status == 'SUCCESS', policy_queries=counts['active_queries'],
        shadow_queries=counts['shadow_queries'], encoder_calls=counts['active_queries']+counts['shadow_queries'],
        component_events=component_events,
        controller_query_control_counts=({key: value for key, value in arm.ledger.snapshot().items()
            if key in ('query_count', 'shadow_query_count', 'control_count', 'invalid_count')} if arm else None),
        active_trace_sha256=trace_hash.hexdigest(), journal=path.name, journal_sha256=sha(path),
        output_bytes=path.stat().st_size, query_timing=summary(query_times), native_timing=summary(step_times),
        reset_seconds=reset_seconds, logging_seconds=journal.logging_seconds,
        wall_seconds=time.perf_counter()-started)


def run(spec, evidence, env_cls, mj, codec, policies, core, author_calibration,
        prepare_history, success_predicate):
    validate_spec(spec)
    # Start-only: never overwrite even completed evidence with another attempt.
    refuse_replay(evidence)
    started = time.monotonic()
    spec = dict(spec, deadline_monotonic=min(spec['deadline_monotonic'], started+spec['active_seconds']))
    budget = MatrixBudget(evidence, spec, False)
    rows, roots, pairs, failure = [], {}, [], None
    env = None
    try:
        budget.guard()
        calibration, _ = calibrate(spec, evidence, core, author_calibration)
        env = env_cls(spec['scene'], max_steps=1000)
        roots = materialize(spec, evidence, budget, env, success_predicate)
        if spec.get('render_vendor') == 'NVIDIA':
            from OpenGL.GL import GL_VENDOR, GL_RENDERER, glGetString
            vendor, renderer = ((glGetString(key) or b'').decode() for key in (GL_VENDOR, GL_RENDERER))
            if 'NVIDIA' not in vendor:
                raise ValueError('Frozen NVIDIA renderer unavailable')
            commit(evidence / 'RENDERER.json', dict(vendor=vendor, renderer=renderer))
        root_specs = {root['root_id']: root for root in spec['roots']}
        cache = {}
        for unit in spec['units']:
            budget.guard()
            row = episode(spec, evidence, budget, env, mj, codec, policies[unit['head']], unit,
                root_specs[unit['root_id']], roots[unit['root_id']], core, calibration,
                prepare_history, success_predicate)
            rows.append(row)
            # Compact whole-prefix checkpoint, no per-unit file explosion.
            commit(evidence / 'EPISODES.json', dict(run_id=spec['run_id'], binding=spec['binding'], episodes=rows))
            if row['status'] == 'TECHNICAL_UNKNOWN':
                failure = row['termination_reason']
                break
            if unit['arm'] in ('H6', 'H6_shadow'):
                key = (unit['root_id'], unit['head'])
                cache.setdefault(key, {})[unit['arm']] = row
                if len(cache[key]) == 2:
                    a, b = cache[key]['H6'], cache[key]['H6_shadow']
                    equal = (a['active_trace_sha256'] == b['active_trace_sha256']
                             and a['status'] == b['status'] and a['controls'] == b['controls']
                             and a['policy_queries'] == b['policy_queries']
                             and a['termination_reason'] == b['termination_reason'])
                    pairs.append(dict(root_id=key[0], head=key[1], equal=equal,
                        h6_active_sha256=a['active_trace_sha256'], shadow_active_sha256=b['active_trace_sha256']))
                    if not equal:
                        failure = 'H6_SHADOW_ACTIVE_TRAJECTORY_MISMATCH'
                        break
    except Exception as error:
        failure = f'{type(error).__name__}: {error}'[:1200]
    finally:
        if env is not None:
            env.close()
    completed_ids = {row['unit_id'] for row in rows}
    for unit in spec['units']:
        if unit['unit_id'] not in completed_ids:
            rows.append(dict(**unit, status='NOT_RUN', attempt_status='NOT_RUN', controls=0,
                             full_success=None, first_success_control=None))
    complete = failure is None and all(r['status'] not in ('TECHNICAL_UNKNOWN', 'NOT_RUN') for r in rows)
    result = dict(schema='ab-a-mechanism-matrix-v1',
        status='A03_MECHANISM_SHARD_COMPUTED' if complete else 'A03_MECHANISM_SHARD_INCOMPLETE',
        run_id=spec['run_id'], binding=spec['binding'], contract_id=spec.get('contract_id', spec['binding']),
        shard=spec.get('shard'), units_planned=len(spec['units']), units_attempted=len(completed_ids),
        whole_matrix_units_planned=288, whole_matrix_roots_planned=24,
        episodes=rows, roots=list(roots.values()), shadow_parity=pairs, counts=budget.value,
        failure=failure, elapsed_seconds=time.monotonic()-started, optimizer_updates=0,
        observed_utc=datetime.now(timezone.utc).isoformat(),
        source_hashes=dict(heads=spec.get('head_pins'), processors=spec.get('processor_pins'),
                           modules=spec.get('modules'), runtime=spec.get('runtime')),
        status_counts={status: sum(row['status'] == status for row in rows)
                       for status in sorted({row['status'] for row in rows})},
        replay_scope='NUMERIC_AND_FEATURES_ONLY', automatic_replay=False,
        envelope_semantics='SELECTED_IMMEDIATE_ACTION_ONLY_NO_CLIPPING', scientific_gate='NOT_ANALYZED')
    commit(evidence / 'AB_A_MECHANISM_RESULT.json', result)
    return 0 if complete else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (2, 3) or (len(argv) == 3 and argv[2] != 'start'):
        raise ValueError('Expected spec.json evidence [start]; no automatic replay')
    spec = json.loads(Path(argv[0]).read_bytes())
    evidence = Path(argv[1])
    evidence.mkdir(parents=True, exist_ok=True)
    validate_spec(spec)
    refuse_replay(evidence)
    import torch
    import mujoco
    from _shared import native_state as codec
    from _shared.native_policy import FTE6
    from _shared.serving import prepare_history
    from _pace import core, calibration as author_calibration
    for key, module in (('_pace/core.py', core), ('_pace/calibration.py', author_calibration)):
        if sha(Path(module.__file__)) != spec['modules'][key]:
            raise ValueError('Pinned author source differs')
    manifest = spec['calibration_manifest']
    if isinstance(manifest, dict):
        for filename, module in (('core.py', core), ('calibration.py', author_calibration)):
            if sha(Path(module.__file__)) != manifest['code_sha256'][filename]:
                raise ValueError('Training calibration author-code binding differs')
    if (mujoco.__version__ != '3.3.7' or os.environ.get('MUJOCO_GL') != 'egl'
            or sha(Path(mujoco.__file__).parent / 'libmujoco.so.3.3.7') != spec['runtime']['mujoco_library_sha256']
            or sha(Path(spec['env_source']) / 'env_gym_ee.py') != spec['runtime']['native_paths']['env']['sha256']):
        raise ValueError('Frozen native runtime differs')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if spec.get('device') != 'cuda:0' or not torch.cuda.is_available():
        raise ValueError('Frozen CUDA device unavailable')
    sys.path.insert(0, spec['env_source'])
    from env_gym_ee import PushT
    from helper import check_xy_pose_match

    def success(env):
        return check_xy_pose_match(env.model, env.data, 'T_sign_anchor', 'T_block_anchor',
                                   pos_tol=.015, yaw_tol_deg=5)[0]

    policies = {head: FTE6(spec['processors'], spec['heads'], spec['processor_pins'],
                         spec['head_pins'], head, 'cuda:0') for head in (6101, 6102)}
    environment = renderer_environment(PushT, mujoco, spec.get('render_settings'))
    return run(spec, evidence, environment, mujoco, codec, policies, core, author_calibration,
               prepare_history, success)


if __name__ == '__main__':
    raise SystemExit(main())
