"""Data increment option B: teacher corrections on student-visited states.

Rewritten for the 2026-10-07 plan (§5.D, F12–F14): corrections are collected
**in situ**. The student runs its normal closed loop; at every replan moment
the actual two-frame window the student planned from is handed to the frozen
teacher - no state capture, no state restore, no replay - and the teacher's
raw 16-lane chunk contributes its EXECUTED slice ``[1:7]`` as the six-step
label aligned with the student's six executed lanes ``[0:6]``. The previous
draft captured full simulator states up front and truncated
``captures[:queries]`` afterwards, which concentrated every query on the
earliest failing episodes; quotas are now enforced AT COLLECTION TIME.

Boundaries registered here:

* at most ``--episodes`` student rollout attempts (plan ceiling 12), at most
  ``--queries-per-episode`` queries inside one episode (ceiling 8) and at most
  ``--queries-total`` across the run (ceiling 96); per-phase caps
  (``--phase-per-episode`` / ``--phase-total``) force coverage across
  pre-contact, first contact, lost contact, maintained contact and
  near-target-angle-hold instead of letting the first episode eat the budget;
* a query attempt is charged against the caps whether or not the teacher
  output turns out finite - validity is reported, never assumed;
* ``label_valid`` means the ``[6, 2]`` slice is finite. Whether the teacher
  actually IMPROVES or completes the task from that state is
  ``recovery_effect`` and is NOT measured here; the receipt keeps it null
  with an explicit note instead of letting "finite" masquerade as "qualified
  recovery" (F13);
* final-evaluation resets never enter this path; the seed window is this
  collector's own and is documented in the receipt;
* episodes that end in success keep their queries in the record (they are
  student-visited states too) but are flagged ``on_policy_success`` so the
  training view can exclude them;
* the full-state capture/restore helpers are kept ONLY for the explicit
  same-state fork experiment the plan describes; their equivalence with a
  live episode has never been demonstrated (F14) and nothing in the default
  path depends on them.

Requires a user authorization (``--cap-hours`` / ``--user-note``).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

ACTION = 'student-state-relabel-collection'
DEFAULT_SEED_BASE = 47000
DEFAULT_CELLS = ('home', 'target_x_m020', 'target_x_p020',
                 'target_y_m020', 'target_y_p020')

#: The contact phases the plan asks the queries to cover (§5.D), plus
#: ``contact_maintained`` so the classifier is total. Assignment happens at
#: collection time; the per-phase caps are what keep the queries spread.
PHASES = ('pre_contact', 'first_contact', 'contact_maintained',
          'lost_contact', 'near_target_angle_hold')

#: Plan ceilings, overridable downward, never upward by this module.
PLAN_CEILINGS = {'episodes': 12, 'queries_per_episode': 8,
                 'queries_total': 96, 'phase_per_episode': 2,
                 'phase_total': 24}

TEACHER_RAW_SLICE = (1, 7)   # the teacher's executed six lanes inside raw 16
STUDENT_SLICE = (0, 6)       # the student's executed six lanes


def write_json(path, payload):
    from research.skill_recovery.common import write_json as write
    write(path, payload)


def read_json(path):
    from research.skill_recovery.common import read_json as read
    return read(path)


def classify_query_phase(*, dxy_m, yaw_error_deg, contact_now, had_contact):
    """The contact phase of one replan moment.

    Priority: the near-target angle hold dominates (position closed but the
    rotation open - the rotation_completion behaviour the dev loops fail in);
    then the contact transitions; then maintained contact / pre-contact.
    This is a sampling bucket, not a mechanism claim.
    """
    from research.skill_recovery.common import SUCCESS_DXY_M, SUCCESS_YAW_DEG
    if dxy_m <= SUCCESS_DXY_M and yaw_error_deg > SUCCESS_YAW_DEG:
        return 'near_target_angle_hold'
    if contact_now:
        return 'first_contact' if not had_contact else 'contact_maintained'
    return 'lost_contact' if had_contact else 'pre_contact'


class QueryQuota:
    """Per-episode / per-phase / total caps enforced at collection time (F12).

    ``admit`` is consulted before each query; ``record`` spends one attempt.
    An attempt counts against the caps even when its teacher output turns out
    non-finite - the cap bounds *attempts*, validity is a reported outcome.
    """

    def __init__(self, *, per_episode, total, phase_per_episode, phase_total):
        self.per_episode = int(per_episode)
        self.total = int(total)
        self.phase_per_episode = int(phase_per_episode)
        self.phase_total = int(phase_total)
        self.episode_count = 0
        self.total_count = 0
        self.episode_phase = {}
        self.total_phase = {}

    def reset_episode(self):
        self.episode_count = 0
        self.episode_phase = {}

    def admit(self, phase):
        if self.episode_count >= self.per_episode:
            return False
        if self.total_count >= self.total:
            return False
        if self.episode_phase.get(phase, 0) >= self.phase_per_episode:
            return False
        if self.total_phase.get(phase, 0) >= self.phase_total:
            return False
        return True

    def record(self, phase):
        self.episode_count += 1
        self.total_count += 1
        self.episode_phase[phase] = self.episode_phase.get(phase, 0) + 1
        self.total_phase[phase] = self.total_phase.get(phase, 0) + 1

    def state(self):
        return {'episode_count': self.episode_count, 'total_count': self.total_count,
                'episode_phase': dict(self.episode_phase),
                'total_phase': dict(self.total_phase)}


def capture_full_state(backend):
    """Everything a same-state fork would have to restore - not only qpos.

    Kept for the explicit fork experiment only (plan §5.D: only when two
    action branches from one physical state must be compared). That the
    restored state is behaviourally equivalent to the live episode has NOT
    been demonstrated (F14: wrapper counters, target caches, mocap bodies,
    solver warm-start are all unverified); the in-situ default path never
    calls this.
    """
    env = backend.env
    return {
        'qpos': np.asarray(env.data.qpos).copy(),
        'qvel': np.asarray(env.data.qvel).copy(),
        'ctrl': np.asarray(env.data.ctrl).copy(),
        'time': float(env.data.time),
        'sign_body_pos': np.asarray(
            env.model.body_pos[env.sign_body]).copy(),
        'act': (np.asarray(env.data.act).copy()
                if getattr(env.data, 'act', None) is not None
                and env.data.act.size else None),
    }


def restore_full_state(backend, state):
    """Restore a captured full state and re-derive the physics (see above)."""
    import mujoco
    env = backend.env
    env.data.qpos[:] = state['qpos']
    env.data.qvel[:] = state['qvel']
    env.data.ctrl[:] = state['ctrl']
    env.data.time = float(state['time'])
    env.model.body_pos[env.sign_body] = state['sign_body_pos']
    if state.get('act') is not None:
        env.data.act[:] = state['act']
    mujoco.mj_forward(env.model, env.data)


def load_teacher_protocol():
    from research.deployment_efficiency.g05_protocol import load_protocol
    return load_protocol(ROOT / 'reports/deployment_direction_20261003/'
                         'G05_PROTOCOL.json')


def student_horizon(student):
    from research.skill_recovery.rollout import SERVED_HORIZON
    return SERVED_HORIZON[student]


def collect(*, episodes=PLAN_CEILINGS['episodes'],
            queries_per_episode=PLAN_CEILINGS['queries_per_episode'],
            queries_total=PLAN_CEILINGS['queries_total'],
            phase_per_episode=PLAN_CEILINGS['phase_per_episode'],
            phase_total=PLAN_CEILINGS['phase_total'],
            seed_base=DEFAULT_SEED_BASE, cells=DEFAULT_CELLS,
            student='rbc', rbc_config=None, rbc_checkpoint=None,
            old_bc_checkpoint=None, fte6_config=None, fte6_checkpoint=None,
            run, device='cuda', budget, max_steps=1000, mode='h6'):
    """Roll the student out; query the teacher in situ at quota-admitted replans."""
    from research.deployment_efficiency.g05_teacher_cache import TeacherChunkServer
    from research.skill_recovery import common
    from research.skill_recovery import rollout as rollout_mod

    for name, value in (('episodes', episodes),
                        ('queries_per_episode', queries_per_episode),
                        ('queries_total', queries_total),
                        ('phase_per_episode', phase_per_episode),
                        ('phase_total', phase_total)):
        if int(value) > PLAN_CEILINGS[name]:
            raise SystemExit(f'{name}={value} exceeds the plan ceiling '
                             f'{PLAN_CEILINGS[name]}')

    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    server = rollout_mod.build_server(
        student, device=device,
        config=rbc_config if student == 'rbc'
        else (fte6_config if student == 'fte6' else None),
        checkpoint=rbc_checkpoint if student == 'rbc'
        else (fte6_checkpoint if student == 'fte6' else old_bc_checkpoint),
        run_dir=None)
    horizon = student_horizon(student)

    teacher = TeacherChunkServer(load_teacher_protocol(), device=device)
    teacher.load()
    quota = QueryQuota(per_episode=queries_per_episode, total=queries_total,
                       phase_per_episode=phase_per_episode,
                       phase_total=phase_total)
    query_rows = []
    labels = []
    student_chunks = []
    rollout_rows = []
    backend = None
    try:
        from spatial.backend import RealBackend
        backend = RealBackend(device)
        for episode_index in range(episodes):
            key = f'{student}|{seed_base + episode_index}|{mode}'
            saved = common.episode_unit(run, 'relabel', key)
            if saved is not None:
                record, material = saved
                query_rows.extend(record['queries'])
                rollout_rows.append(record['rollout'])
                labels.extend(material['labels'])
                student_chunks.extend(material['student_chunks'])
                quota.total_count = record['quota']['total_count']
                quota.total_phase = dict(record['quota']['total_phase'])
                continue
            if budget.exhausted() or quota.total_count >= quota.total:
                break
            if (run / 'STOP').exists():
                write_json(run / 'PAUSE_REQUEST.json',
                           {'episode_index': episode_index,
                            'at': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                time.gmtime())})
                break
            condition = common.condition_for_cell(
                cells[episode_index % len(cells)])
            seed = int(seed_base + episode_index)
            quota.reset_episode()
            episode_rows_before = len(query_rows)
            labels_before = len(labels)
            query_seconds = 0.0

            def on_replan(event):
                nonlocal query_seconds
                if budget.exhausted():
                    return
                if (event['truth']['dxy'] <= common.SUCCESS_DXY_M and
                        event['truth']['yaw_error_deg'] <= common.SUCCESS_YAW_DEG):
                    return
                phase = classify_query_phase(
                    dxy_m=event['truth']['dxy'],
                    yaw_error_deg=event['truth']['yaw_error_deg'],
                    contact_now=event['contact_now'],
                    had_contact=event['had_contact'])
                if not quota.admit(phase):
                    return
                phase_start = budget.clock()
                index = len(query_rows)
                row = {'query_index': index, 'episode_index': episode_index,
                       'condition': condition['id'], 'reset_seed': seed,
                       'step': int(event['step']), 'phase': phase,
                       'dxy_m': float(event['truth']['dxy']),
                       'yaw_error_deg': float(event['truth']['yaw_error_deg']),
                       'contact_now': bool(event['contact_now']),
                       'label_valid': False, 'label_shape': [6, 2], 'error': None}
                try:
                    query_window = [dict(frame,
                        cam_top=np.asarray(frame['cam_top']).copy(),
                        cam_side=np.asarray(frame['cam_side']).copy()) for frame in event['window']]
                    chunk = teacher.chunk(query_window,
                                          seed=7000003 + 1000 * episode_index
                                          + int(event['step']))
                    raw = np.asarray(chunk, dtype=np.float32)
                    start, stop = TEACHER_RAW_SLICE
                    label = raw[start:stop]          # (6, 2) executed slice
                    student_chunk = np.asarray(
                        event['chunk'][STUDENT_SLICE[0]:STUDENT_SLICE[1]],
                        dtype=np.float32)
                    if label.shape != (6, 2) or student_chunk.shape != (6, 2):
                        raise ValueError('teacher/student executed chunk shape mismatch')
                    prev, now = event['window'][0], event['window'][1]
                    common.atomic_npz(
                        run / f'correction_{index:04d}.npz',
                        teacher_chunk_raw=raw, label=label,
                        student_chunk6=student_chunk,
                        cam_top_prev=np.asarray(prev['cam_top']),
                        cam_side_prev=np.asarray(prev['cam_side']),
                        cam_top=np.asarray(now['cam_top']),
                        cam_side=np.asarray(now['cam_side']),
                        joint_state_prev=np.asarray(
                            [float(prev[name]) for name in common.STATE_NAMES],
                            dtype=np.float32),
                        joint_state=np.asarray(
                            [float(now[name]) for name in common.STATE_NAMES],
                               dtype=np.float32))
                    row['label_valid'] = bool(np.isfinite(label).all())
                    row['query_file_sha256'] = common.sha256_file(run / f'correction_{index:04d}.npz')
                    labels.append(label)
                    student_chunks.append(student_chunk)
                except Exception as error:  # a failed query is a recorded outcome
                    row['error'] = f'{type(error).__name__}: {error}'
                    row['label_valid'] = False
                finally:
                    quota.record(phase)
                    query_rows.append(row)
                    elapsed = budget.clock() - phase_start
                    query_seconds += elapsed
                    budget.charge('relabel-query', elapsed)

            phase_start = budget.clock()
            trajectory_row, arrays = rollout_mod.trajectory(
                backend, server, condition=condition, reset_seed=seed,
                inference_seed=1000000 + seed, mode=mode, horizon=horizon,
                record_images=False, max_steps=max_steps, on_replan=on_replan)
            budget.charge(f'relabel-rollout:{condition["id"]}:{seed}',
                          max(0.0, budget.clock() - phase_start - query_seconds))
            trajectory_row['student'] = student
            trajectory_row['queries_this_episode'] = \
                len(query_rows) - episode_rows_before
            rollout_rows.append(trajectory_row)
            common.episode_unit(run, 'relabel', key,
                row={'queries': query_rows[episode_rows_before:], 'rollout': trajectory_row,
                     'quota': quota.state()},
                arrays={'labels': np.asarray(labels[labels_before:]).reshape(-1, 6, 2),
                        'student_chunks': np.asarray(student_chunks[labels_before:]).reshape(-1, 6, 2),
                        **{f'trajectory__{name}': value for name, value in arrays.items()}})
            write_json(run / 'heartbeat.json', {
                'status': 'RUNNING', 'stage': 'relabel-in-situ',
                'episodes_done': len(rollout_rows),
                'episodes_requested': episodes,
                'query_attempts': len(query_rows), 'query_cap': queries_total,
                'budget_spent_s': round(budget.state['spent_seconds'], 1),
                'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
            print(f'relabel rollout {episode_index + 1}/{episodes} '
                  f"{condition['id']}: success={trajectory_row['success']} "
                  f"queries={trajectory_row['queries_this_episode']}", flush=True)
    finally:
        if backend is not None:
            backend.close()
        teacher.close()

    if labels:
        common.atomic_npz(
            run / 'TEACHER_CORRECTION_LABELS.npz',
            labels=np.stack(labels).astype(np.float32),          # [N, 6, 2]
            student_chunks6=np.stack(student_chunks).astype(np.float32),
            query_index=np.asarray([row['query_index'] for row in query_rows
                                    if row.get('error') is None], dtype=np.int64),
            phase=np.asarray([row['phase'] for row in query_rows
                              if row.get('error') is None]),
            label_valid=np.asarray([row['label_valid'] for row in query_rows
                                    if row.get('error') is None], dtype=bool))

    label_valid = sum(1 for row in query_rows if row.get('label_valid'))
    per_phase = {}
    for phase in PHASES:
        attempts = sum(1 for row in query_rows if row.get('phase') == phase)
        valid = sum(1 for row in query_rows
                    if row.get('phase') == phase and row.get('label_valid'))
        if attempts:
            per_phase[phase] = {'attempts': attempts, 'label_valid': valid}
    per_episode = {}
    for row in rollout_rows:
        per_episode[str(row['reset_seed'])] = {
            'condition': row['condition'], 'success': bool(row['success']),
            'queries': row['queries_this_episode'],
            'on_policy_success': bool(row['success'])}
    receipt = {
        'schema': 'rbc-relabel-receipt-v2',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'collection_mode': 'in_situ_online_query',
        'student': student,
        'query_alignment': {'teacher_raw_slice': list(TEACHER_RAW_SLICE),
                            'student_executed_slice': list(STUDENT_SLICE),
                            'label_shape': [6, 2],
                            'note': 'the teacher raw chunk stores lane0 = the '
                                    'previous action; its executed slice [1:7] '
                                    'aligns with the student lanes [0:6]'},
        'caps': {'episodes': episodes,
                 'queries_per_episode': queries_per_episode,
                 'queries_total': queries_total,
                 'phase_per_episode': phase_per_episode,
                 'phase_total': phase_total,
                 'plan_ceilings': dict(PLAN_CEILINGS)},
        'rollout_attempts': len(rollout_rows),
        'rollout_failures_used': sum(1 for row in rollout_rows
                                     if not row['success']
                                     and not row['initial_success']),
        'query_attempts': len(query_rows),
        'label_valid_queries': label_valid,
        'per_phase': per_phase,
        'per_episode': per_episode,
        'quota_final_state': quota.state(),
        'labels_npz': ('TEACHER_CORRECTION_LABELS.npz' if labels else None),
        'seed_window': [int(seed_base), int(seed_base) + episodes - 1],
        'disjointness': {'training_seed_base': 42000, 'dev_reset_base': 20261301,
                         'final_eval_base': 20261201,
                         'note': 'collection never touches the evaluation window'},
        'label_valid_definition': 'the [6, 2] teacher label slice is finite',
        'recovery_effect': None,
        'recovery_effect_note': 'NOT measured by this collection: whether the '
                                'teacher improves or completes the task from '
                                'these student-visited states must come from '
                                'training/eval behaviour (F13); finite output '
                                'is only label_valid',
        'state_capture': 'none in the default path: queries use the live '
                         'two-frame window; capture_full_state/restore_full_'
                         'state remain only for an explicit same-state fork '
                         'experiment whose equivalence is unverified (F14)',
        'rollout_rows': rollout_rows,
        'budget_spent_seconds': round(budget.state['spent_seconds'], 2),
        'note': 'these are correction labels on student-visited states, not '
                'success demonstrations. Actual executed actions and low-dimensional '
                'episode trajectories are committed per episode; no RL training is implied.',
    }
    write_json(run / 'RELABEL_RECEIPT.json', receipt)
    return receipt


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    collect_parser = sub.add_parser('collect')
    collect_parser.add_argument('--episodes', type=int,
                                default=PLAN_CEILINGS['episodes'],
                                help='student rollout attempts (plan ceiling 12)')
    collect_parser.add_argument('--queries-per-episode', type=int,
                                default=PLAN_CEILINGS['queries_per_episode'])
    collect_parser.add_argument('--queries-total', type=int,
                                default=PLAN_CEILINGS['queries_total'])
    collect_parser.add_argument('--phase-per-episode', type=int,
                                default=PLAN_CEILINGS['phase_per_episode'])
    collect_parser.add_argument('--phase-total', type=int,
                                default=PLAN_CEILINGS['phase_total'])
    collect_parser.add_argument('--seed-base', type=int, default=DEFAULT_SEED_BASE)
    collect_parser.add_argument('--cells', default=','.join(DEFAULT_CELLS))
    collect_parser.add_argument('--student', default='rbc',
                                choices=['rbc', 'old_bc', 'fte6'])
    collect_parser.add_argument('--rbc-run', default=None)
    collect_parser.add_argument('--fte6-run', default=None)
    collect_parser.add_argument('--old-bc-checkpoint', default=None)
    collect_parser.add_argument('--mode', default='h6')
    collect_parser.add_argument('--run', required=True)
    collect_parser.add_argument('--device', default='cuda')
    collect_parser.add_argument('--cap-hours', type=float, default=None)
    collect_parser.add_argument('--user-note', default=None)
    args = parser.parse_args(argv)

    if args.command != 'collect':
        parser.print_help()
        return 0

    from research.deployment_efficiency import execution
    from research.skill_recovery import common
    run = Path(args.run)

    rbc_config = rbc_checkpoint = fte6_config = fte6_checkpoint = None
    if args.student == 'rbc':
        if not args.rbc_run:
            raise SystemExit('student=rbc needs --rbc-run (config_used.json and '
                             'its selected checkpoint)')
        from research.skill_recovery.train import selected_checkpoint
        rbc_run = Path(args.rbc_run)
        rbc_checkpoint = selected_checkpoint(rbc_run)
        rbc_config = common.read_json(rbc_run / 'config_used.json')
    elif args.student == 'fte6':
        if not args.fte6_run:
            raise SystemExit('student=fte6 needs --fte6-run (BRIDGE_CONFIG.json '
                             'and the selected head checkpoint)')
        from research.skill_recovery.teacher_feature_bridge import \
            selected_head_checkpoint, bridge_config_digest
        fte_run = Path(args.fte6_run)
        fte6_checkpoint = selected_head_checkpoint(fte_run)
        fte6_config = common.read_json(fte_run / 'BRIDGE_CONFIG.json')
        if bridge_config_digest(fte6_config) != fte6_config['config_digest']:
            raise SystemExit('BRIDGE_CONFIG digest mismatch')
        fte6_config['_run_dir'] = str(fte_run)

    source_checkpoint = (fte6_checkpoint if args.student == 'fte6' else rbc_checkpoint
                         if args.student == 'rbc' else args.old_bc_checkpoint)
    if not source_checkpoint:
        from research.skill_recovery.rollout import resolve_old_bc_checkpoint
        source_checkpoint = resolve_old_bc_checkpoint()
        args.old_bc_checkpoint = source_checkpoint
    source_path = Path(source_checkpoint)
    checkpoint_files = ({p.name: common.sha256_file(p) for p in sorted(source_path.iterdir()) if p.is_file()}
                        if source_path.is_dir() else {source_path.name: common.sha256_file(source_path)})
    contract = {'schema': 'fte-in-situ-query-config-v1', 'student': args.student,
                'checkpoint': str(source_path.resolve()), 'checkpoint_files': checkpoint_files,
                'source_config_digest': (fte6_config or rbc_config or {}).get('config_digest'),
                'episodes': args.episodes, 'queries_per_episode': args.queries_per_episode,
                'queries_total': args.queries_total, 'phase_per_episode': args.phase_per_episode,
                'phase_total': args.phase_total, 'seed_base': args.seed_base,
                'cells': args.cells, 'mode': args.mode, 'teacher_raw_slice': [1, 7]}
    contract_path = run / 'RELABEL_CONFIG.json'
    if contract_path.exists() and common.read_json(contract_path) != contract:
        raise ValueError('frozen relabel inputs or sampling contract drift')
    if not contract_path.exists():
        common.write_json(contract_path, contract)
    from research.skill_recovery.teacher_feature_bridge import digest
    if args.cap_hours is None or not args.user_note:
        raise SystemExit('relabel requires --cap-hours and --user-note')
    budget = common.StageBudget(run, 'relabel', args.cap_hours, digest(contract),
                                args.user_note, ACTION)

    receipt = collect(episodes=args.episodes,
                      queries_per_episode=args.queries_per_episode,
                      queries_total=args.queries_total,
                      phase_per_episode=args.phase_per_episode,
                      phase_total=args.phase_total,
                      seed_base=args.seed_base,
                      cells=tuple(part.strip() for part in args.cells.split(',')),
                      student=args.student, rbc_config=rbc_config,
                      rbc_checkpoint=rbc_checkpoint, fte6_config=fte6_config,
                      fte6_checkpoint=fte6_checkpoint,
                      old_bc_checkpoint=args.old_bc_checkpoint, run=run,
                      device=args.device, budget=budget)
    receipt['student_identity'] = contract
    common.write_json(run / 'RELABEL_RECEIPT.json', receipt)
    print(json.dumps({key: receipt[key] for key in
                      ('rollout_attempts', 'query_attempts',
                       'label_valid_queries')}, indent=2))
    return 0


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or '--help' in args:
        return _main(args)
    from research.skill_recovery.common import detach_entry, worker_session
    if detach_entry('research.skill_recovery.relabel', args, ROOT / 'runs/rbc_relabel_20261007'):
        return 0
    run = Path(args[args.index('--run') + 1])
    device = args[args.index('--device') + 1] if '--device' in args else 'cuda'
    with worker_session(run, stage='relabel', device=device):
        return _main(args)


if __name__ == '__main__':
    raise SystemExit(main())
