"""Data increment option A: teacher-executed trajectories from training states.

The recovery plan's first data option is not "query the teacher on the script
expert's observations" again - it is letting the frozen DDPM-100 teacher
actually close the loop from *training-condition* resets and recording what it
really did: every executed observation, action and state of a coherent,
completed trajectory. Chunk labels then come from the real executed sequence
``a[t..t+15]`` of that episode, not from stitched cross-replan predictions.

Boundaries registered here:

* budget: at most ``--attempts`` rollout attempts (plan ceiling 40); the
  receipt reports attempts and *qualified* episodes separately - a fixed
  number of successes is never claimed;
* failed episodes are kept as terminal-state statistics only (final distance and
  final yaw error) for describing how the teacher fails. They are NOT RL
  transitions - there is no (s, a, r, s', terminated, truncated) tuple here, so a
  Q function cannot be trained on them (plan 2026-10-07 sec. 6.3). The file keeps
  its historical name ``FAILED_TRANSITIONS.npz`` because already-collected runs
  on disk carry it; the receipt now labels the contents honestly. They are never
  relabelled as expert demonstrations either;
* resets come from a new training seed window (``--seed-base``), disjoint
  from the training seeds (42000+), the dev window (20261301) and the
  registered evaluation base (20261201, never touched);
* qualified episodes are written in the student-cache layout so they can be
  appended to a *new* bundle (``build-extended-bundle``); the frozen G05
  bundle is never modified.

Requires a user authorization (``--cap-hours`` / ``--user-note``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

ACTION = 'teacher-rollout-collection'
DEFAULT_SEED_BASE = 46000
#: Cells the teacher is rolled out from: the registered training conditions.
DEFAULT_CELLS = ('home', 'target_x_m020', 'target_x_p020',
                 'target_y_m020', 'target_y_p020')


def write_json(path, payload):
    from research.skill_recovery.common import write_json as write
    write(path, payload)


def read_json(path):
    from research.skill_recovery.common import read_json as read
    return read(path)


def _cache_json(folder, source_sha256, files):
    return {'schema': 'student-cache-v1', 'source': source_sha256,
            'files': files}


def episode_id_for(condition_id, seed):
    payload = f'rbc-teacher-rollout|{condition_id}|{seed}'
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def collect(*, attempts=40, seed_base=DEFAULT_SEED_BASE, cells=DEFAULT_CELLS,
            run, device='cuda', budget, max_steps=1000):
    """Run the frozen teacher from training-condition resets; record everything."""
    import numpy as np
    from spatial.backend import RealBackend
    from research.skill_recovery import common

    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    backend = None
    rows = []
    try:
        backend = RealBackend(device)
        backend.load('diffusion')
        block_body = backend.env.model.body('T_block').id
        ee_body = backend.ee
        qualified = []
        failed = []
        for attempt in range(attempts):
            if budget.exhausted():
                write_json(run / 'BUDGET_EXHAUSTED.json',
                           {'attempts_done': attempt})
                break
            if (run / 'STOP').exists():
                write_json(run / 'PAUSE_REQUEST.json',
                           {'attempts_done': attempt,
                            'at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
                break
            condition = common.condition_for_cell(cells[attempt % len(cells)])
            seed = int(seed_base + attempt)
            phase_start = budget.clock()
            observation = backend.reset(condition, seed)
            initial = backend.truth(observation)
            initial_success = (initial['dxy'] <= 0.015
                               and initial['yaw_error_deg'] <= 5)
            frames = {'cam_top': [], 'cam_side': [], 'joint_state': [],
                      'action_xy': [], 'qpos': [], 'dxy': [], 'yaw_error_deg': [],
                      'signed_yaw_deg': [], 'block_xy': [], 'target_xy': [],
                      'block_yaw': [], 'target_yaw': [], 'ee_xy': []}
            success = False
            steps = 0
            backend.bundle[0].reset()  # teacher queue reset before the episode
            for step in range(max_steps):
                action, _ms = backend.action(observation)
                frames['cam_top'].append(np.asarray(observation['cam_top']).copy())
                frames['cam_side'].append(np.asarray(observation['cam_side']).copy())
                frames['joint_state'].append([float(observation[name])
                                              for name in common.STATE_NAMES])
                frames['action_xy'].append(np.asarray(action, dtype=np.float32))
                truth = backend.truth(observation)
                frames['qpos'].append(np.asarray(backend.env.data.qpos).copy())
                frames['dxy'].append(truth['dxy'])
                frames['yaw_error_deg'].append(truth['yaw_error_deg'])
                frames['block_xy'].append(truth['block_xy'])
                frames['target_xy'].append(truth['target_xy'])
                frames['block_yaw'].append(truth['block_yaw'])
                frames['target_yaw'].append(truth['target_yaw'])
                frames['ee_xy'].append(truth['ee_xy'])
                observation, _reward, terminated, truncated, _info = \
                    backend.env.step(action)
                steps = step + 1
                current = backend.truth(observation)
                success = (current['dxy'] <= 0.015
                           and current['yaw_error_deg'] <= 5)
                if success or truncated:
                    frames['cam_top'].append(np.asarray(observation['cam_top']).copy())
                    frames['cam_side'].append(np.asarray(observation['cam_side']).copy())
                    frames['joint_state'].append([float(observation[name])
                                                  for name in common.STATE_NAMES])
                    truth_final = backend.truth(observation)
                    frames['dxy'].append(truth_final['dxy'])
                    frames['yaw_error_deg'].append(truth_final['yaw_error_deg'])
                    frames['block_xy'].append(truth_final['block_xy'])
                    frames['target_xy'].append(truth_final['target_xy'])
                    frames['block_yaw'].append(truth_final['block_yaw'])
                    frames['target_yaw'].append(truth_final['target_yaw'])
                    frames['ee_xy'].append(truth_final['ee_xy'])
                    frames['qpos'].append(np.asarray(backend.env.data.qpos).copy())
                    frames['action_xy'].append(np.asarray(action, dtype=np.float32))
                    break
            budget.charge(f'teacher-rollout:{condition["id"]}:{seed}',
                          budget.clock() - phase_start)
            # signed yaw from the recorded absolute yaws
            import math
            frames['signed_yaw_deg'] = [
                math.degrees(math.atan2(math.sin(b - t), math.cos(b - t)))
                for b, t in zip(frames['block_yaw'], frames['target_yaw'])]
            row = {'condition': condition['id'], 'reset_seed': seed,
                   'steps': steps, 'success': bool(success),
                   'initial_success': bool(initial_success),
                   'valid': not initial_success,
                   'final_dxy': float(frames['dxy'][-1]),
                   'final_yaw_error_deg': float(frames['yaw_error_deg'][-1]),
                   'budget_spent_s': round(budget.state['spent_seconds'], 1)}
            rows.append(row)
            if success and not initial_success:
                episode_id = episode_id_for(condition['id'], seed)
                folder = run / 'material' / episode_id
                folder.mkdir(parents=True, exist_ok=True)
                arrays = {
                    'cam_top': np.asarray(frames['cam_top'], dtype=np.uint8),
                    'cam_side': np.asarray(frames['cam_side'], dtype=np.uint8),
                    'joint_state': np.asarray(frames['joint_state'],
                                              dtype=np.float32),
                    'action_xy': np.asarray(frames['action_xy'], dtype=np.float32),
                    'qpos': np.asarray(frames['qpos'], dtype=np.float32),
                    'dxy': np.asarray(frames['dxy'], dtype=np.float32),
                    'yaw_error_deg': np.asarray(frames['yaw_error_deg'],
                                                dtype=np.float32),
                    'signed_yaw_deg': np.asarray(frames['signed_yaw_deg'],
                                                 dtype=np.float32),
                    'block_xy': np.asarray(frames['block_xy'], dtype=np.float32),
                    'target_xy': np.asarray(frames['target_xy'], dtype=np.float32),
                    'block_yaw': np.asarray(frames['block_yaw'], dtype=np.float32),
                    'target_yaw': np.asarray(frames['target_yaw'], dtype=np.float32),
                    'ee_xy': np.asarray(frames['ee_xy'], dtype=np.float32),
                    't': np.arange(len(frames['dxy'])) * 0.1,
                }
                np.savez_compressed(folder / 'episode.npz', **arrays)
                files = {}
                for name in ('cam_top', 'cam_side', 'joint_state', 'action_xy'):
                    np.save(folder / f'{name}.npy', arrays[name])
                    from research.skill_recovery.common import sha256_file
                    files[f'{name}.npy'] = sha256_file(folder / f'{name}.npy')
                source_sha = hashlib.sha256(
                    (folder / 'episode.npz').read_bytes()).hexdigest()
                write_json(folder / 'cache.json',
                           _cache_json(folder, source_sha, files))
                write_json(folder / 'episode_meta.json', {
                    'episode_id': episode_id, 'cell': condition['id'],
                    'split': 'train', 'seed': seed, 'frames': int(len(arrays['dxy'])),
                    'action_frames': steps,
                    'action_rows_stored': int(arrays['action_xy'].shape[0]),
                    'action_frames_note': 'action_frames is the true executed '
                                          'count; the terminal frame repeats '
                                          'the last action and is excluded '
                                          'from training views (plan 2026-10-07 '
                                          '§6.2)',
                    'source': 'teacher_executed_trajectory',
                    'condition': condition, 'success': True})
                qualified.append(dict(row, episode_id=episode_id))
            elif not initial_success:
                failed.append(row)
            write_json(run / 'heartbeat.json', {
                'status': 'RUNNING', 'attempts_done': attempt + 1,
                'qualified': len(qualified), 'failed': len(failed),
                'budget_spent_s': round(budget.state['spent_seconds'], 1),
                'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
            print(f"teacher rollout {attempt + 1}/{attempts} "
                  f"{condition['id']} seed={seed}: success={success}", flush=True)
    finally:
        if backend is not None:
            backend.close()

    receipt = {
        'schema': 'rbc-teacher-rollout-receipt-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'attempts': len(rows), 'attempts_requested': attempts,
        'qualified': len(qualified), 'failed_kept': len(failed),
        'initial_success_skipped': sum(1 for row in rows if row['initial_success']),
        'seed_window': [int(seed_base), int(seed_base) + max(0, len(rows) - 1)],
        'disjointness': {'training_seed_base': 42000, 'dev_reset_base': 20261301,
                         'final_eval_base': 20261201,
                         'note': 'this collection window must not overlap any of '
                                 'those; final-evaluation resets never enter '
                                 'training or selection'},
        'rows': rows, 'qualified_rows': qualified,
        'budget_spent_seconds': round(budget.state['spent_seconds'], 2),
        'note': 'failed episodes are stored as TERMINAL statistics only '
                '(final_dxy, final_yaw_error_deg). They are not (s, a, r, s\', '
                'terminated, truncated) transitions and cannot train a Q '
                'function - plan 2026-10-07 sec. 6.3. They are not '
                'demonstrations and are never relabelled as success.',
        'failed_record_stored_fields': ['final_dxy', 'final_yaw_error_deg'],
        'failed_record_rl_usable': False,
    }
    write_json(run / 'TEACHER_ROLLOUT_RECEIPT.json', receipt)
    if failed:
        np_path = run / 'FAILED_TRANSITIONS.npz'
        import numpy as np
        np.savez_compressed(np_path, **{
            f'{index}|{key}': np.asarray(row[key], dtype=np.float32)
            for index, row in enumerate(failed)
            for key in ('final_dxy', 'final_yaw_error_deg')})
    return receipt


def build_extended_bundle(run, *, base_bundle_path=None, out_path=None):
    """Append the qualified teacher episodes to a NEW bundle file.

    The frozen G05 bundle is read-only; the extension is a separate document
    with the teacher episodes added to ``train_ids`` and ``catalog``, pointing
    at this run's material folders.

    Terminal-frame correction (2026-10-07 plan §6.2): the collector appends one
    final observation frame and, with it, a COPY of the last executed action,
    so the stored ``action_xy`` array is one row longer than the number of
    actually executed actions. The catalog therefore records the TRUE executed
    count ``action_frames = steps`` (from the receipt) - not the array length -
    and ``frames = steps + 1`` observations. Window pools slice targets by
    ``action_frames``, which keeps the pseudo label out of every training
    window. The raw material bytes are not modified.
    """
    import numpy as np
    from research.skill_recovery.common import BUNDLE_PATH, sha256_file, write_json
    base_bundle_path = Path(base_bundle_path) if base_bundle_path else BUNDLE_PATH
    bundle = read_json(base_bundle_path)
    run = Path(run).resolve()  # catalog entries need ROOT-relative paths
    receipt = read_json(run / 'TEACHER_ROLLOUT_RECEIPT.json')
    steps_by_episode = {row['episode_id']: int(row['steps'])
                        for row in receipt['qualified_rows']}
    added = 0
    for row in receipt['qualified_rows']:
        folder = run / 'material' / row['episode_id']
        meta = read_json(folder / 'episode_meta.json')
        if row['episode_id'] in bundle['catalog']:
            continue
        steps = steps_by_episode[row['episode_id']]
        actions = np.load(folder / 'action_xy.npy', mmap_mode='r')
        joint = np.load(folder / 'joint_state.npy', mmap_mode='r')
        if int(joint.shape[0]) != steps + 1:
            raise ValueError(
                f"episode {row['episode_id'][:12]}… carries {joint.shape[0]} "
                f'observation frames but the receipt records steps={steps}; '
                'refusing to build a bundle on inconsistent material')
        if int(actions.shape[0]) not in (steps, steps + 1):
            raise ValueError(
                f"episode {row['episode_id'][:12]}… carries {actions.shape[0]} "
                f'action rows but the receipt records steps={steps} (expected '
                'T or T+1 with the terminal duplicate); refusing to guess the '
                'true executed-action count')
        cache_rel = folder.relative_to(ROOT).as_posix()
        bundle['catalog'][row['episode_id']] = {
            'id': row['episode_id'], 'cell': meta['cell'], 'split': 'train',
            'seed': meta['seed'], 'frames': steps + 1,
            'cache': cache_rel, 'cache_hash': sha256_file(folder / 'cache.json'),
            'source_sha256': meta['episode_id'],
            'action_frames': steps}
        bundle['train_ids'].append(row['episode_id'])
        added += 1
    bundle['train_ids'] = sorted(bundle['train_ids'])
    bundle['schema'] = 'rbc-extended-data-bundle-v1'
    bundle['extension'] = {
        'base_bundle': str(base_bundle_path.relative_to(ROOT)),
        'base_bundle_sha256': sha256_file(base_bundle_path),
        'teacher_rollout_run': str(run.relative_to(ROOT)),
        'added_episodes': added,
        'terminal_action_handling': 'action_frames is the receipt steps (true '
                                    'executed count); the terminal frame '
                                    'duplicates the last action and is excluded '
                                    'from every training window',
        'note': 'teacher-executed trajectories from training-condition resets; '
                'the original 40 train episodes are unchanged; validation '
                'episodes are untouched'}
    out_path = Path(out_path) if out_path else run / 'EXTENDED_BUNDLE.json'
    write_json(out_path, bundle)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    collect_parser = sub.add_parser('collect')
    collect_parser.add_argument('--attempts', type=int, default=40)
    collect_parser.add_argument('--seed-base', type=int, default=DEFAULT_SEED_BASE)
    collect_parser.add_argument('--cells', default=','.join(DEFAULT_CELLS))
    collect_parser.add_argument('--run', required=True)
    collect_parser.add_argument('--device', default='cuda')
    collect_parser.add_argument('--cap-hours', type=float, default=None)
    collect_parser.add_argument('--user-note', default=None)
    extend = sub.add_parser('build-extended-bundle')
    extend.add_argument('--run', required=True)
    extend.add_argument('--base-bundle', default=None)
    extend.add_argument('--out', default=None)
    args = parser.parse_args(argv)

    if args.command == 'collect':
        from research.deployment_efficiency import execution
        from research.skill_recovery import common
        run = Path(args.run)
        auth_path = run / 'authorization.json'
        if args.cap_hours is not None and args.user_note:
            from research.skill_recovery.train import build_config, \
                freeze_authorization
            config = build_config()
            freeze_authorization(config['config_digest'],
                                 cap_hours=args.cap_hours,
                                 user_note=args.user_note, run_root=run,
                                 actions=[ACTION, 'build-extended-bundle'])
        if not auth_path.is_file():
            raise SystemExit(f'no authorization at {auth_path}; pass --cap-hours '
                             'with --user-note (the user launch instruction)')
        auth = common.read_json(auth_path)
        from research.skill_recovery.train import build_config
        config = build_config()
        cap_s = execution.check_authorization(auth, action=ACTION,
                                              protocol_digest=config['config_digest'],
                                              run_root=run)
        from research.skill_recovery.common import assert_not_running
        assert_not_running(run)
        budget = execution.Budget(run, cap_s)
        receipt = collect(attempts=args.attempts, seed_base=args.seed_base,
                          cells=tuple(part.strip() for part in args.cells.split(',')),
                          run=run, device=args.device, budget=budget)
        print(json.dumps({key: receipt[key] for key in
                          ('attempts', 'qualified', 'failed_kept')}, indent=2))
        return 0
    if args.command == 'build-extended-bundle':
        out = build_extended_bundle(args.run, base_bundle_path=args.base_bundle,
                                    out_path=args.out)
        print(json.dumps({'out': str(out)}, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
