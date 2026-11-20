"""Plan 2026-10-07 branch E1: is the six-step target learnable AT ALL?

The chain stops with ``STOPPED_E1_UNDERFIT`` when the FTE-6 head cannot fit the
fixed 64 windows below the working thresholds. Before concluding anything about
vision, capacity or the teacher representation, the plan asks one question with
a deliberately unfair model:

    feed the privileged ground-truth state (object offset, yaw error, joint
    positions) and train a small head to reproduce the SAME executed six-step
    action chunks. If that head also fails, the problem is the targets, masks,
    optimizer or the data view - not the camera. If it succeeds, the ceiling
    exists and the loss really is in perception/representation.

This module is a DIAGNOSTIC UPPER BOUND. Its inputs are simulator ground truth
that a deployed student never has, so nothing produced here may be reported as
a deployment capability, a visual result, or a student success rate; the output
JSON carries ``privileged_input: true`` and ``deployment_claim: false`` and the
code refuses to run without them.

Two stages, both resumable and both honouring the run directory's STOP marker:

    collect  replay each selected TRAIN episode's real executed actions and
             cache (state -> six-action chunk) pairs at replan boundaries;
    fit      train a small MLP on those pairs and report the unified physical
             action errors next to the constant-action baseline.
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

DEFAULT_RUN = ROOT / 'runs/fte_bridge_20261007'
HORIZON = 6
#: The plan's E1 branch is a small diagnostic, so it inherits the same four
#: training episodes the replay stage uses - never the dev resets.
EPISODES = 4
#: Joint positions are legitimately observable; everything the simulator knows
#: and a camera would have to infer is marked privileged in the report.
OBSERVABLE_PREFIX = 'joint_'


def now_utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def write_json(path, payload):
    from research.skill_recovery.common import write_json as write
    write(path, payload)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def state_from_truth(truth, joint_state, state_names):
    """Build a fixed-order numeric state vector from one truth snapshot.

    ``state_names`` is frozen by the first episode that runs, so a later frame
    missing a key cannot silently shift the feature columns.
    """
    if state_names is None:
        state_names = sorted(str(name) for name in truth) + [
            f'{OBSERVABLE_PREFIX}{index}' for index in range(len(joint_state))]
    values = []
    for name in state_names:
        if name.startswith(OBSERVABLE_PREFIX):
            index = int(name.split(OBSERVABLE_PREFIX, 1)[1])
            values.append(float(joint_state[index]))
        else:
            if name not in truth:
                raise ValueError(f'state column {name!r} is absent from a '
                                 'later truth snapshot; the cache would drift')
            values.append(float(np.asarray(truth[name]).item()))
    return state_names, np.asarray(values, dtype=np.float64)


def boundary_pairs(steps, horizon=HORIZON):
    """Replan boundaries with a FULL horizon of real executed actions left.

    ``steps`` is the true executed-action count T (terminal frames repeat the
    last action and must not extend the target), so the anchors are exactly the
    ones where the six-step label is entirely real.
    """
    from research.skill_recovery.common import replan_boundaries
    return [anchor for anchor in replan_boundaries(steps, horizon=horizon)]


def collect(*, run, device='cuda', budget=None, episodes=EPISODES):
    """Cache (privileged state, six-step target) pairs per train episode."""
    from spatial.backend import RealBackend
    from research.skill_recovery import common
    from research.skill_recovery.teacher_feature_bridge import (
        _select_replay_episodes, load_episode_arrays, read_json as tf_read)
    run = Path(run)
    split = tf_read(run / 'FTE_SPLIT.json')
    config = tf_read(run / 'BRIDGE_CONFIG.json')
    receipt_path = Path(config['source']['receipt'])
    out_path = run / 'TRUTH_STATE_PAIRS.npz'
    manifest_path = run / 'TRUTH_STATE_MANIFEST.json'
    manifest = read_json(manifest_path) if manifest_path.is_file() else {
        'schema': 'truth-state-pairs-v1', 'episodes': {}, 'state_names': None,
        'horizon': HORIZON, 'privileged_input': True, 'deployment_claim': False}
    state_names = manifest['state_names']
    columns = {key: [] for key in ('state', 'target', 'meta_episode',
                                   'meta_anchor', 'meta_success_frame')}
    if out_path.is_file():
        cached = np.load(out_path, allow_pickle=False)
        for key in columns:
            if key in cached:
                columns[key] = [row for row in cached[key]]
        columns = {key: np.asarray(value) for key, value in columns.items()}
        done = set(manifest['episodes'])
    else:
        columns = {key: np.asarray([]) for key in columns}
        done = set()

    backend = None
    try:
        backend = RealBackend(device)
        for entry in _select_replay_episodes(split, episodes):
            episode_key = entry['episode_id'][:12]
            if episode_key in done:
                continue
            if budget is not None and budget.exhausted():
                write_json(run / 'BUDGET_EXHAUSTED.json',
                           {'stage': 'truth-state-collect',
                            'last_episode': episode_key})
                break
            if (run / 'STOP').exists():
                write_json(run / 'PAUSE_REQUEST.json',
                           {'stage': 'truth-state-collect',
                            'last_episode': episode_key, 'at': now_utc()})
                break
            arrays, steps = load_episode_arrays(receipt_path, entry)
            actions = np.asarray(arrays['action_xy'][:steps], dtype=np.float64)
            observation = backend.reset(common.condition_for_cell(
                entry['condition']), int(entry['reset_seed']))
            states = []
            truth = backend.truth(observation)
            state_names, first = state_from_truth(
                truth, np.asarray(arrays['joint_state'][0], dtype=np.float64),
                state_names)
            states.append(first)
            for position in range(1, steps + 1):
                observation, _r, _t, truncated, _i = backend.env.step(
                    actions[min(position - 1, len(actions) - 1)])
                states.append(state_from_truth(
                    backend.truth(observation),
                    np.asarray(arrays['joint_state'][min(position,
                                                         steps)],
                               dtype=np.float64), state_names)[1])
                if truncated:
                    break
            states = np.asarray(states, dtype=np.float32)
            anchors = [anchor for anchor in boundary_pairs(steps)
                       if anchor + HORIZON <= len(states) - 1]
            new_states = np.asarray([states[anchor] for anchor in anchors],
                                    dtype=np.float32)
            new_targets = np.asarray(
                [actions[anchor:anchor + HORIZON] for anchor in anchors],
                dtype=np.float32)
            new_meta_episode = np.asarray([episode_key] * len(anchors))
            new_meta_anchor = np.asarray(anchors, dtype=np.int32)
            columns = _append_rows(columns, {
                'state': new_states, 'target': new_targets,
                'meta_episode': new_meta_episode,
                'meta_anchor': new_meta_anchor})
            manifest['episodes'][episode_key] = {
                'episode_id': entry['episode_id'],
                'condition': entry['condition'],
                'reset_seed': int(entry['reset_seed']),
                'executed_actions': int(steps),
                'frames_observed': int(len(states) - 1),
                'windows': len(anchors)}
            manifest['state_names'] = list(state_names)
            manifest['updated_utc'] = now_utc()
            np.savez_compressed(out_path, **columns)
            write_json(manifest_path, manifest)
            write_json(run / 'heartbeat.json', {'status': 'RUNNING',
                                                'stage': 'truth-state-collect',
                                                'episodes_done': len(done) + 1,
                                                'updated_utc': now_utc()})
            print(f'truth-state pairs {entry["condition"]} '
                  f'seed={entry["reset_seed"]}: {len(anchors)} windows',
                  flush=True)
            done.add(episode_key)
    finally:
        if backend is not None:
            backend.close()
    return manifest, columns


def _append_rows(columns, added):
    merged = {}
    for key, values in columns.items():
        fresh = added[key]
        if values.size == 0:
            merged[key] = fresh
        else:
            merged[key] = np.concatenate([values, fresh], axis=0)
    return merged


def build_mlp(input_dim, hidden=256, output_units=HORIZON * 2):
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
        nn.Linear(hidden, output_units))


def fit(*, run, device='cpu', budget=None, updates=1000, batch=16, seed=7):
    """Train the privileged diagnostic head and report physical errors."""
    run = Path(run)
    manifest_path = run / 'TRUTH_STATE_MANIFEST.json'
    if not manifest_path.is_file():
        raise SystemExit('collect the truth-state pairs first (subcommand '
                         'collect); there is no diagnostic input yet')
    manifest = read_json(manifest_path)
    pairs = np.load(run / 'TRUTH_STATE_PAIRS.npz', allow_pickle=False)
    state = np.asarray(pairs['state'], dtype=np.float32)
    target = np.asarray(pairs['target'], dtype=np.float32)
    episode_of = np.asarray(pairs['meta_episode'])
    if state.shape[0] == 0:
        raise SystemExit('the truth-state cache holds no windows')

    # E1 asks "can ANY head fit these targets", so the screen is fit-on-the-
    # collected-windows. collect() only replays TRAIN episodes, so inventing a
    # held-out split here would be fake: the numbers below are explicitly a
    # fitting screen, never a generalization result.
    from research.skill_recovery.teacher_feature_bridge import ActionStats
    stats = ActionStats(read_json(run / 'ACTION_STATS.json'))
    # ACTION_STATS min/max are per (x, y) coordinate, so normalization happens
    # on the (window * step, 2) view and is reshaped back afterwards.
    normalized = stats.normalize(target.reshape(-1, 2)
                                 ).reshape(len(target), -1).astype(np.float32)

    state_mean, state_std = state.mean(0), state.std(0)
    state_std = np.where(state_std < 1e-6, 1.0, state_std)
    scaled = (state - state_mean) / state_std

    import torch
    torch.manual_seed(seed)
    model = build_mlp(scaled.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    tensor_state = torch.from_numpy(scaled)
    tensor_target = torch.from_numpy(normalized)
    index_all = np.arange(len(state))
    rng = np.random.default_rng(seed)
    started = time.monotonic()
    step = -1
    model.train()
    for step in range(updates):
        if (run / 'STOP').exists():
            write_json(run / 'PAUSE_REQUEST.json', {'stage': 'truth-state-fit',
                                                   'step': step,
                                                   'at': now_utc()})
            break
        if budget is not None and budget.exhausted():
            write_json(run / 'BUDGET_EXHAUSTED.json',
                       {'stage': 'truth-state-fit', 'step': step})
            break
        pick = rng.choice(index_all, size=min(batch, len(index_all)),
                          replace=False)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(tensor_state[pick].to(device))
        loss = torch.nn.functional.smooth_l1_loss(
            prediction, tensor_target[pick].to(device))
        loss.backward()
        optimizer.step()
    if budget is not None:
        budget.charge('truth-state-fit', time.monotonic() - started)

    from research.skill_recovery.common import action_error_metrics
    from research.skill_recovery.teacher_feature_bridge import constant_baseline

    model.eval()
    with torch.inference_mode():
        raw = model(tensor_state.to(device)).cpu().numpy()
    prediction = stats.unnormalize(raw.reshape(-1, 2)
                                   ).reshape(len(state), HORIZON, 2)
    mask = np.ones(target.shape[:2])
    fit_metrics = action_error_metrics(prediction, target, mask)
    baseline_metrics = constant_baseline(target, target)
    payload = {
        'schema': 'truth-state-diagnostic-v1',
        'purpose': 'plan 2026-10-07 E1: learnability upper bound with '
                   'privileged state, used only to localise the loss',
        'privileged_input': True,
        'deployment_claim': False,
        'claim_note': 'inputs include simulator ground truth (object offset and '
                      'yaw error) that a deployed visual student does not have; '
                      'this is NOT a student result and NOT a visual result',
        'metrics_scope': 'fit screen on the collected train-episode windows; '
                         'collect() never replays validation or dev episodes, '
                         'so no number here is held-out generalization',
        'state_names': manifest['state_names'],
        'observable_columns': [name for name in manifest['state_names']
                               if name.startswith(OBSERVABLE_PREFIX)],
        'privileged_columns': [name for name in manifest['state_names']
                               if not name.startswith(OBSERVABLE_PREFIX)],
        'windows': int(len(state)),
        'episodes': sorted(set(episode_of.tolist())),
        'head_parameters': int(sum(p.numel() for p in model.parameters())),
        'updates_requested': int(updates),
        'updates_done': int(step + 1),
        'batch': int(batch),
        'constant_baseline_same_targets': baseline_metrics,
        'learned_head_fit_screen': fit_metrics,
        'wall_seconds': round(time.monotonic() - started, 2),
        'measured_utc': now_utc()}
    write_json(run / 'TRUTH_STATE_DIAGNOSTIC.json', payload)
    return payload


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')

    collect_cmd = sub.add_parser('collect')
    collect_cmd.add_argument('--run', default=str(DEFAULT_RUN))
    collect_cmd.add_argument('--episodes', type=int, default=EPISODES)
    collect_cmd.add_argument('--device', default='cuda')
    collect_cmd.add_argument('--cap-hours', type=float, default=None)
    collect_cmd.add_argument('--user-note', default=None)

    fit_cmd = sub.add_parser('fit')
    fit_cmd.add_argument('--run', default=str(DEFAULT_RUN))
    fit_cmd.add_argument('--updates', type=int, default=1000)
    fit_cmd.add_argument('--batch', type=int, default=16)
    fit_cmd.add_argument('--device', default='cpu')
    fit_cmd.add_argument('--cap-hours', type=float, default=None)
    fit_cmd.add_argument('--user-note', default=None)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    run = Path(args.run)
    budget = None
    if args.command == 'collect' or args.cap_hours is not None:
        if args.cap_hours is None or not args.user_note:
            raise SystemExit('GPU collection requires --cap-hours and --user-note')
        from research.skill_recovery.common import StageBudget
        config = read_json(run / 'BRIDGE_CONFIG.json')
        budget = StageBudget(run, f'truth_state_{args.command}', args.cap_hours,
                             config['config_digest'], args.user_note,
                             f'truth-state-{args.command}')

    if args.command == 'collect':
        manifest, columns = collect(run=run, device=args.device, budget=budget,
                                   episodes=args.episodes)
        print(json.dumps({'episodes': len(manifest['episodes']),
                          'windows': int(np.asarray(columns['state']).shape[0])
                          if np.asarray(columns['state']).size else 0},
                         indent=2))
        return 0
    payload = fit(run=run, device=args.device, budget=budget,
                  updates=args.updates, batch=args.batch)
    print(json.dumps({'windows': payload['windows'],
                      'metrics_scope': payload['metrics_scope'],
                      'learned_head_fit_screen': payload['learned_head_fit_screen'],
                      'constant_baseline_same_targets':
                          payload['constant_baseline_same_targets']},
                     indent=2))
    return 0


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or '--help' in args:
        return _main(args)
    run = Path(args[args.index('--run') + 1]) if '--run' in args else DEFAULT_RUN
    device = args[args.index('--device') + 1] if '--device' in args else ('cuda' if args[0] == 'collect' else 'cpu')
    from research.skill_recovery.common import worker_session
    with worker_session(run, stage='truth_state_' + args[0], device=device):
        return _main(args)


if __name__ == '__main__':
    raise SystemExit(main())
