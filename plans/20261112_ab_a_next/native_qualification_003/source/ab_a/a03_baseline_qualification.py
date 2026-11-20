"""One-process, zero-training A03 native baseline engineering qualification.

Native/model imports live in main. A failed reserved effect remains UNKNOWN in
BUDGET.json; this worker deliberately provides no replay or resume operation.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

from .execution_arms import ExecutionArm
from .native_interface import Budget, ambient as cpu_ambient, array_sha, commit, identity, sha, window
from .pace_pusht import calibrate_training_commands
from .proposals import CAMERAS, JOINTS


ARM_ORDER = ('H6', 'H1', 'TE', 'RDE', 'PACE', 'H6_shadow')
LIMITS = dict(controls=288, physics_steps=14400, resets=12, renders=300,
              restores=0, active_queries=288, shadow_queries=48,
              optimizer_updates=0, initial_controls=0)
SETTINGS = dict(min_distance=2, smoothing_window=5, polynomial_order=3,
                fps=10.0, percentile=5.0)


def ambient():
    import torch
    value = cpu_ambient()
    if torch.cuda.is_initialized():
        value['cuda0'] = torch.cuda.get_rng_state(0).cpu().numpy().tobytes().hex()
    return value


def renderer_environment(env_cls, mujoco, settings):
    """Apply an explicitly frozen rendering revision without editing simulator sources."""
    if not settings:
        return env_cls
    if settings != dict(offsamples=0, dither=False, multisample=False, finish=True):
        raise ValueError('Unknown rendering revision')

    class RenderRevision(env_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.renderer.close()
            self.model.vis.quality.offsamples = 0
            self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)

        def get_observation(self):
            from OpenGL.GL import GL_DITHER, GL_MULTISAMPLE, glDisable, glFinish
            self.renderer._gl_context.make_current()
            glDisable(GL_DITHER)
            glDisable(GL_MULTISAMPLE)
            glFinish()
            observation = super().get_observation()
            glFinish()
            return observation

    return RenderRevision


def validate_spec(spec):
    for name, value in LIMITS.items():
        actual = spec['limits'].get(name, spec['limits'].get('updates') if name == 'optimizer_updates' else None)
        if type(actual) is not int or actual != value:
            raise ValueError(f'Frozen baseline budget differs: {name}')
    if (spec['branch_controls'] != 24 or spec['reset_seed'] != 46005
            or spec['active_seconds'] != 1800
            or spec['policy_seed'] != 93001 or spec['shadow_seed'] != 94001
            or spec['lag_seed'] != 95001
            or spec['action_bounds_m'] != [[.075, -.17], [.39, .17]]):
        raise ValueError('Frozen baseline scope differs')
    if not math.isfinite(spec['deadline_monotonic']) or not spec['binding'] or not spec['run_id']:
        raise ValueError('Missing baseline identity or deadline')


def calibrate(spec, evidence, core, author_calibration):
    manifest = spec['calibration_manifest']
    rows = manifest.get('episodes') if isinstance(manifest, dict) else manifest
    if not isinstance(rows, list) or len(rows) != 24:
        raise ValueError('Exactly 24 frozen training episodes are required')
    root = Path(spec['calibration_root']).resolve()
    episodes, seen = [], set()
    for row in rows:
        episode = row['episode_id']
        if (row['split'] != 'train' or episode in seen
                or row['file'] != f'{episode}.npy'
                or Path(row['file']).name != row['file']):
            raise ValueError('Calibration manifest must contain unique train-only episode files')
        seen.add(episode)
        path = (root / row['file']).resolve()
        if path.parent != root or path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('Calibration file identity differs')
        array = np.load(path, allow_pickle=False)
        if (type(row['steps']) is not int or row['steps'] < 2
                or row.get('stored_rows', row['steps']+1) != row['steps']+1
                or array.shape != (row['steps']+1, 2) or array.dtype != np.float32
                or not np.isfinite(array).all()):
            raise ValueError('Expected finite float32 (T+1,2) command targets')
        episodes.append(('train', array[:-1].copy()))
    manifest_sha = identity(manifest)
    calibration, stats = calibrate_training_commands(core, author_calibration, episodes, manifest_sha)
    record = dict(schema='ab-a-pace-calibration-v1', run_id=spec['run_id'], binding=spec['binding'],
                  manifest=manifest, manifest_sha256=manifest_sha, settings=SETTINGS,
                  terminal_pseudo_rows_removed=24, calibration=asdict(calibration), stats=stats)
    commit(evidence / 'CALIBRATION.json', record)
    return calibration, record


def tree_fingerprint(value):
    """Hash prepared model inputs without recording image tensors per step."""
    if isinstance(value, dict):
        return {str(key): tree_fingerprint(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [tree_fingerprint(item) for item in value]
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise ValueError('Unhashable prepared model input')
    return dict(shape=list(array.shape), dtype=str(array.dtype), sha256=array_sha(array))


def envelope(value, bounds):
    array = np.asarray(value)
    low, high = np.asarray(bounds)
    if array.shape[-1:] != (2,) or not np.isfinite(array).all() or np.any(array < low) or np.any(array > high):
        raise ValueError('CODE_NOT_QUALIFIED: physical target outside frozen action envelope')


def numeric_truth(env):
    """Ground truth is evidence only and is never passed into policy inference."""
    return dict(qpos=np.asarray(env.data.qpos).tolist(), qvel=np.asarray(env.data.qvel).tolist(),
                mocap_pos=np.asarray(env.data.mocap_pos).tolist(),
                time=float(env.data.time), control=int(env.current_step))


def summary(values):
    return dict(count=len(values), total_seconds=sum(values),
                mean_seconds=statistics.mean(values) if values else None,
                median_seconds=statistics.median(values) if values else None)


def episode(spec, evidence, budget, env, mj, codec, policy, head, arm_name,
            core, calibration, prepare_history, success_predicate):
    name = f'{head}_{arm_name}'
    before_counts = budget.counts.copy()
    started = time.perf_counter()
    arm_kwargs = dict(source_id=f'fte{head}', layout='fte6', policy_seed=spec['policy_seed'])
    if arm_name == 'H6_shadow':
        arm_kwargs.update(shadow_seed=spec['shadow_seed'], shadow_controls=range(24))
    if arm_name == 'RDE':
        arm_kwargs['lag_seed'] = spec['lag_seed']
    if arm_name == 'PACE':
        arm_kwargs.update(pace_core=core, pace_calibration=calibration)
    arm = ExecutionArm(arm_name, **arm_kwargs)
    budget.reserve(f'{name}:reset', resets=1, renders=1)
    env.target_xy = None
    observation, _ = env.reset(seed=spec['reset_seed'])
    if spec.get('render_vendor') == 'NVIDIA':
        from OpenGL.GL import GL_RENDERER, GL_VENDOR, glGetString
        vendor = (glGetString(GL_VENDOR) or b'').decode()
        renderer = (glGetString(GL_RENDERER) or b'').decode()
        if 'NVIDIA' not in vendor:
            raise ValueError('Frozen GPU renderer is unavailable')
        commit(evidence / f'RENDERER_{name}.json', dict(vendor=vendor, renderer=renderer))
    if (env.current_step != 0 or env.model.opt.timestep != .002
            or not np.array_equal(env.model.body_pos[env.sign_body, :2], env.sign_home_xy)):
        raise ValueError('Native standard home reset identity differs')
    current = window([observation, observation], 0)
    np.savez_compressed(evidence / f'RESET_{name}.npz',
                        **{key: observation[key] for key in (*CAMERAS, *JOINTS)})
    reset_sha = sha(evidence / f'RESET_{name}.npz')
    reset_integration = array_sha(codec.integration(env, mj))
    journal = evidence / f'TRACE_{name}.jsonl'
    with journal.open('xb'):
        pass
    budget.completed()
    reset_seconds = time.perf_counter()-started
    trace, scientific, query_times, step_times = [], [], [], []
    for control in range(24):
        budget.guard()
        due = arm.queries_due(current)
        kinds = iter(due)
        query_records, queried_frames = [], []

        def predict(frames, generator):
            kind = next(kinds)  # Preview order owns the durable query category.
            charge = 'shadow_queries' if kind == 'shadow' else 'active_queries'
            budget.reserve(f'{name}:control{control}:{kind}', **{charge: 1})
            # RDE chooses its input anchor internally. Validate/copy the raw
            # pair now; bind the authoritative anchor returned by decide below.
            copied, _ = prepare_history(frames[0], frames[1],
                                       previous_step=max(0, control-1), current_step=control)
            prepared_sha = identity(tree_fingerprint(copied))
            before_rng = identity(ambient())
            tick = time.perf_counter()
            feature, actions = policy.chunk(copied, return_feature=True)
            elapsed = time.perf_counter()-tick
            if identity(ambient()) != before_rng:
                raise ValueError('FTE query changed ambient RNG')
            feature, actions = np.asarray(feature), np.asarray(actions)
            if feature.shape != (266,) or not np.isfinite(feature).all():
                raise ValueError('FTE conditioning must contain 266 finite features')
            if actions.dtype != np.float32 or actions.shape != (6, 2):
                raise ValueError('FTE must return six physical float32 XY targets')
            envelope(actions, spec['action_bounds_m'])
            query_records.append(dict(kind=kind, copied_model_observation_sha256=prepared_sha,
                                      feature_sha256=array_sha(feature), feature=feature.tolist(),
                                      feature_scope='Post-encoder 266-vector input to the FTE head',
                                      seconds=elapsed, actions_sha256=array_sha(actions)))
            queried_frames.append(copied)
            query_times.append(elapsed)
            budget.completed()
            return actions

        tick = time.perf_counter()
        decision = arm.decide(current, predict)
        decision_seconds = time.perf_counter()-tick
        if tuple('shadow' if item.shadow else 'active' for item in decision.queries) != due or next(kinds, None) is not None:
            raise ValueError('Query preview and actual calls differ')
        for query in decision.queries:
            envelope(query.raw_actions, spec['action_bounds_m'])
            envelope(query.served_actions, spec['action_bounds_m'])
        for query, frames, record in zip(decision.queries, queried_frames, query_records, strict=True):
            _, raw_sha = prepare_history(frames[0], frames[1],
                                        previous_step=max(0, query.input_control-1),
                                        current_step=query.input_control)
            record['raw_model_input_sha256'] = raw_sha
        envelope(decision.action, spec['action_bounds_m'])
        action = np.asarray(decision.action, dtype=np.float32)
        input_sha = current.observation_sha256
        input_joints = [list(frame.joints) for frame in (current.previous, current.current)]
        pre_truth = numeric_truth(env)
        budget.reserve(f'{name}:control{control}:native', controls=1, physics_steps=50, renders=1)
        tick = time.perf_counter()
        observation, reward, terminated, truncated, info = env.step(action)
        step_seconds = time.perf_counter()-tick
        if (env.current_step != control+1
                or not math.isclose(float(env.data.time)-pre_truth['time'], 50*.002, rel_tol=0, abs_tol=1e-10)
                or not np.array_equal(env.data.mocap_pos[env.mocap_id, :2].astype(np.float32), action)):
            raise ValueError('Native target, fifty-substep integration or control clock differs')
        if bool(terminated) != bool(success_predicate(env)):
            raise ValueError('Native original raw-yaw success predicate differs')
        next_window = window([current.current.model_observation(), observation], control+1)
        integration_sha = array_sha(codec.integration(env, mj))
        truth = numeric_truth(env)
        arm.acknowledge(control)
        record = dict(control=control, input_sha256=input_sha, input_joints=input_joints,
                      observation_sha256=next_window.observation_sha256,
                      integration_sha256=integration_sha, truth_before=pre_truth, truth_after=truth,
                      action=action.tolist(), reward=float(reward), terminated=bool(terminated),
                      truncated=bool(truncated), dxy=float(info['dxy']), dyaw=float(info['dyaw']))
        # Plan IDs contain the arm label. Compare their scientific coordinates,
        # all active raw chunks and features, and physical truth instead.
        active_queries = [asdict(query) for query in decision.queries if not query.shadow]
        terms = [{key: value for key, value in asdict(term).items() if key != 'plan_id'}
                 for term in decision.contributions]
        active_inputs = [{key: value for key, value in item.items() if key not in ('seconds', 'kind')}
                         for item in query_records if item['kind'] == 'active']
        scientific.append(record | dict(queries=active_queries, contributions=terms,
                                       active_inputs=active_inputs, next_query_at=decision.next_query_at))
        trace.append(record | dict(decision=asdict(decision), query_records=query_records,
                                   decision_seconds=decision_seconds, native_seconds=step_seconds))
        journal_row = dict(run_id=spec['run_id'], binding=spec['binding'], head=head, arm=arm_name,
                           trace=trace[-1], scientific=scientific[-1])
        with journal.open('ab') as stream:
            stream.write((json.dumps(journal_row, allow_nan=False, separators=(',', ':'))+'\n').encode())
            stream.flush()
            os.fsync(stream.fileno())
        budget.completed()
        step_times.append(step_seconds)
        current = next_window
        # Truncation is not successful early termination; preserve it as failure.
        if truncated:
            raise ValueError('Unexpected native truncation inside the fixed baseline prefix')
        if terminated:
            break
    counts = {key: budget.counts[key]-before_counts[key] for key in before_counts}
    ledger = arm.ledger.snapshot()
    if (counts['controls'] != len(trace) or counts['active_queries'] != ledger['query_count']
            or counts['shadow_queries'] != ledger['shadow_query_count'] or ledger['control_count'] != len(trace)):
        raise ValueError('Native and controller counts do not reconcile')
    row = dict(head=head, arm=arm_name, controls=len(trace), native_controls=len(trace),
               policy_queries=counts['active_queries'], shadow_queries=counts['shadow_queries'],
               terminated=trace[-1]['terminated'], truncated=trace[-1]['truncated'],
               trace_sha256=identity(scientific), counts=counts, controller_counts=ledger,
               reset_input_sha256=reset_sha, reset_integration_sha256=reset_integration,
               trace=trace, scientific_trace=scientific, scientific_trace_sha256=identity(scientific),
               evidence_mode='NUMERIC_AND_FEATURES_ONLY', per_step_rgb_omitted=True,
               reset_seconds=reset_seconds, query_timing=summary(query_times),
               native_timing=summary(step_times), wall_seconds=time.perf_counter()-started)
    row['timing'] = dict(query=row['query_timing'], native=row['native_timing'],
                         reset_seconds=reset_seconds, wall_seconds=row['wall_seconds'])
    commit(evidence / f'EPISODE_{name}.json', row)
    return row


def run(spec, evidence, env_cls, mj, codec, policies, core, author_calibration,
        prepare_history, success_predicate):
    validate_spec(spec)
    started = time.monotonic()
    spec = dict(spec, deadline_monotonic=min(spec['deadline_monotonic'], started+spec['active_seconds']))
    budget = Budget(evidence, spec, False)
    budget.guard()
    calibration, calibration_record = calibrate(spec, evidence, core, author_calibration)
    rows, pairs = [], []
    for head in (6101, 6102):
        for arm_name in ARM_ORDER:
            budget.guard()
            env = env_cls(spec['scene'], max_steps=1000)
            try:
                rows.append(episode(spec, evidence, budget, env, mj, codec, policies[head], head,
                                    arm_name, core, calibration, prepare_history, success_predicate))
            finally:
                env.close()
        baseline, shadow = rows[-6], rows[-1]
        if (baseline['scientific_trace'] != shadow['scientific_trace']
                or baseline['counts']['active_queries'] != shadow['counts']['active_queries']
                or baseline['reset_integration_sha256'] != shadow['reset_integration_sha256']):
            raise ValueError(f'H6 shadow polluted active native trace for FTE{head}')
        pairs.append(dict(head=head, equal=True, controls=baseline['controls'],
                          active_queries=baseline['counts']['active_queries'],
                          active_trace_sha256=baseline['scientific_trace_sha256'],
                          shadow_active_trace_sha256=shadow['scientific_trace_sha256'],
                          scientific_trace_sha256=baseline['scientific_trace_sha256']))
    expected = dict(controls=sum(row['controls'] for row in rows), resets=12, restores=0,
                    renders=12+sum(row['controls'] for row in rows), optimizer_updates=0,
                    active_queries=sum(row['counts']['active_queries'] for row in rows),
                    shadow_queries=sum(row['counts']['shadow_queries'] for row in rows))
    expected['physics_steps'] = 50*expected['controls']
    if budget.counts != expected or budget.value['pending'] is not None:
        raise ValueError('Whole-run baseline ledger does not reconcile')
    queries = [item['seconds'] for row in rows for step in row['trace'] for item in step['query_records']]
    native = [step['native_seconds'] for row in rows for step in row['trace']]
    wall = time.monotonic()-spec.get('started_monotonic', started)
    compact_rows = [{key: value for key, value in row.items() if key not in ('trace', 'scientific_trace')}
                    | dict(evidence=f"EPISODE_{row['head']}_{row['arm']}.json") for row in rows]
    commit(evidence / 'AB_A_BASELINE_RESULT.json', dict(schema='ab-a-baseline-qualification-v1',
        status='A03_BASELINE_QUALIFICATION_PASS_ENGINEERING_ONLY', run_id=spec['run_id'],
        binding=spec['binding'], counts=budget.value, calibration=calibration_record,
        episodes=compact_rows, shadow_parity=pairs, optimizer_updates=0, a03_open=False,
        timing=dict(query=summary(queries), native=summary(native), wall_seconds=wall,
                    prefix_wall_forecast_seconds=wall*288/expected['controls'],
                    forecast_scope='Engineering prefix wall forecast; not a scientific effect'),
        automatic_replay=False))
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (2, 3) or (len(argv) == 3 and argv[2] != 'start'):
        raise ValueError('Expected spec.json evidence [start]; no automatic replay')
    spec_path, evidence = Path(argv[0]), Path(argv[1])
    evidence.mkdir(parents=True, exist_ok=True)
    spec = json.loads(spec_path.read_bytes())
    try:
        validate_spec(spec)
        import torch
        import mujoco
        from _shared import native_state as codec
        from _shared.native_policy import FTE6
        from _shared.serving import prepare_history
        from _pace import core, calibration as author_calibration
        for key, module in (('_pace/core.py', core), ('_pace/calibration.py', author_calibration)):
            if sha(Path(module.__file__)) != spec['modules'][key]:
                raise ValueError(f'Pinned author source bytes differ: {key}')
        manifest = spec['calibration_manifest']
        if isinstance(manifest, dict):
            for filename, module in (('core.py', core), ('calibration.py', author_calibration)):
                if sha(Path(module.__file__)) != manifest['code_sha256'][filename]:
                    raise ValueError('Training calibration author-code binding differs')
        if mujoco.__version__ != '3.3.7' or os.environ.get('MUJOCO_GL') != 'egl':
            raise ValueError('Frozen native runtime differs')
        if sha(Path(mujoco.__file__).parent / 'libmujoco.so.3.3.7') != spec['runtime']['mujoco_library_sha256']:
            raise ValueError('Native MuJoCo library bytes differ')
        if sha(Path(spec['env_source']) / 'env_gym_ee.py') != spec['runtime']['native_paths']['env']['sha256']:
            raise ValueError('Native environment source bytes differ')
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        sys.path.insert(0, spec['env_source'])
        from env_gym_ee import PushT
        from helper import check_xy_pose_match

        def success(env):
            return check_xy_pose_match(env.model, env.data, 'T_sign_anchor', 'T_block_anchor',
                                       pos_tol=.015, yaw_tol_deg=5)[0]

        device = spec.get('device', 'cpu')
        if device not in ('cpu', 'cuda:0') or (device == 'cuda:0' and not torch.cuda.is_available()):
            raise ValueError('Frozen inference device unavailable')
        policies = {seed: FTE6(spec['processors'], spec['heads'], spec['processor_pins'],
                              spec['head_pins'], seed, device) for seed in (6101, 6102)}
        environment = renderer_environment(PushT, mujoco, spec.get('render_settings'))
        return run(spec, evidence, environment, mujoco, codec, policies, core, author_calibration,
                   prepare_history, success)
    except Exception as error:
        commit(evidence / 'WORKER_FAILURE.json', dict(status='CODE_NOT_QUALIFIED',
            run_id=spec.get('run_id'), binding=spec.get('binding'), error_type=type(error).__name__,
            error=str(error)[:2000], automatic_replay=False, a03_open=False))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

