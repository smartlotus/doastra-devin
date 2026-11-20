"""Read-only mechanism analysis over captured predicted chunks.

A predicted chunk is only useful offline if it is provably the one the student
executed. For the ensemble arm the executed action is reconstructed from every
overlapping chunk, so a match is evidence that the capture is lossless.

No episode, model query or teacher call happens here.
"""
from __future__ import annotations

import math

import numpy as np

HORIZON = 6
COEFFICIENT = 0.01


def _as_arrays(steps, chunks):
    steps = np.asarray(steps, dtype=np.int64)
    chunks = np.asarray(chunks, dtype=np.float64)
    if steps.ndim != 1 or chunks.ndim != 3 or chunks.shape[0] != steps.shape[0]:
        raise ValueError('expected one row per replan step')
    if chunks.shape[1:] != (HORIZON, 2):
        raise ValueError('expected chunks of shape (calls, %d, 2)' % HORIZON)
    if steps.size and (steps[0] != 0 or np.any(np.diff(steps) <= 0)):
        raise ValueError('replan steps must start at zero and strictly increase')
    if not np.isfinite(chunks).all():
        raise ValueError('nonfinite captured chunk')
    return steps, chunks


def ensemble_weights(*, coefficient=COEFFICIENT, horizon=HORIZON):
    """Weights rollout.TemporalEnsemble applies over one covered window.

    Age is counted in absolute steps from the newest prediction, and a per-step
    replan makes that age equal to the lane index, so lane five is only five
    percent down-weighted.
    """
    return [round(math.exp(-coefficient * lane), 6) for lane in range(horizon)]


def normalized_weights(*, coefficient=COEFFICIENT, horizon=HORIZON):
    weights = np.asarray(ensemble_weights(coefficient=coefficient, horizon=horizon))
    return [round(float(w / weights.sum()), 6) for w in weights]


def ensemble_replay(steps, chunks, executed, *, coefficient=COEFFICIENT, atol=1e-9):
    """Rebuild every ensemble action from the captured chunks alone."""
    steps, chunks = _as_arrays(steps, chunks)
    executed = np.asarray(executed, dtype=np.float64)
    if executed.ndim != 2 or executed.shape[1] != 2 or not np.isfinite(executed).all():
        raise ValueError('expected an executed (steps, 2) array')
    if steps.size == 0 or steps[-1] >= len(executed):
        raise ValueError('capture does not cover the executed episode')
    if np.any(np.diff(steps) > 1):
        raise ValueError('ensemble replay needs a prediction for every step')
    if not np.any(steps == 0):
        raise ValueError('ensemble replay needs the initial prediction')
    numerator = np.zeros((len(executed), 2), dtype=np.float64)
    denominator = np.zeros(len(executed), dtype=np.float64)
    covering = np.zeros(len(executed), dtype=np.int64)
    for index, start in enumerate(steps):
        for lane in range(min(HORIZON, len(executed) - int(start))):
            step = int(start) + lane
            weight = math.exp(-coefficient * lane)
            numerator[step] += weight * chunks[index][lane]
            denominator[step] += weight
            covering[step] += 1
    if np.any(denominator <= 0.0):
        raise ValueError('captured chunks leave a step uncovered')
    delta = np.abs(numerator / denominator[:, None] - executed)
    inner = covering[:len(executed) - HORIZON + 1] if len(executed) > HORIZON else covering
    return {
        'steps': int(len(executed)),
        'predictions': int(len(steps)),
        'max_abs_error': float(delta.max()),
        'mean_abs_error': float(delta.mean()),
        'matches': bool(delta.max() <= atol),
        'atol': atol,
        'mean_covering_predictions': round(float(inner.mean()), 4),
        'max_covering_predictions': int(covering.max()),
    }


def plan_shift(steps, chunks):
    """How far the model moves its own plan when it re-conditions.

    Lane ``L+1`` of one chunk and lane ``L`` of the next predict the same
    absolute step, once before and once after a fresh observation.
    """
    steps, chunks = _as_arrays(steps, chunks)
    if len(steps) < 2:
        raise ValueError('plan shift needs at least two replans')
    if np.any(np.diff(steps) != 1):
        raise ValueError('plan shift compares adjacent per-step replans only')
    shift = np.abs(chunks[1:, :HORIZON - 1] - chunks[:-1, 1:]).mean(axis=2)
    return {
        'pairs': int(len(steps) - 1),
        'mean_lane_abs_shift': [round(float(shift[:, lane].mean()), 6) for lane in range(HORIZON - 1)],
        'mean_abs_shift': round(float(shift.mean()), 6),
        'max_abs_shift': round(float(shift.max()), 6),
    }


def discarded_tail(steps, chunks, executed_lanes):
    """Magnitude of the plan a per-step arm throws away on each call."""
    steps, chunks = _as_arrays(steps, chunks)
    if executed_lanes < 1 or executed_lanes >= HORIZON:
        raise ValueError('executed lanes must be inside the horizon')
    tail = np.abs(chunks[:, executed_lanes:] - chunks[:, executed_lanes - 1:executed_lanes])
    return {
        'calls': int(len(steps)),
        'executed_lanes': int(executed_lanes),
        'discarded_lanes': int(HORIZON - executed_lanes),
        'mean_abs_discarded': round(float(tail.mean()), 6),
        'p95_abs_discarded': round(float(np.percentile(tail, 95)), 6),
        'max_abs_discarded': round(float(tail.max()), 6),
    }


EXECUTED_LANES = {'baseline_h6': HORIZON, 'baseline_h1': 1, 'baseline_te': 1}


def unit_report(npz_path, arm):
    """Analyse one committed unit; the ensemble replay proves the capture."""
    with np.load(npz_path, allow_pickle=False) as blob:
        steps, chunks = blob['captured_replan_steps'], blob['captured_predicted_chunks']
        executed = blob['action_xy']
    out = {'arm': arm, 'lanes_executed_per_call': EXECUTED_LANES[arm]}
    if EXECUTED_LANES[arm] < HORIZON:
        out['discarded_tail'] = discarded_tail(steps, chunks, EXECUTED_LANES[arm])
    if np.all(np.diff(np.asarray(steps, dtype=np.int64)) == 1):
        out['plan_shift'] = plan_shift(steps, chunks)
        out['ensemble_replay'] = ensemble_replay(steps, chunks, executed)
    return out


def main(argv=None):
    import argparse
    import json
    from datetime import datetime, timezone
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-run', required=True, help='run/model_<seed> directory')
    ap.add_argument('--output', required=True, help='new JSON under reports/')
    opts = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    model = Path(opts.model_run).resolve(strict=True)
    dest = (root / opts.output).resolve()
    reports = (root / 'reports').resolve()
    if not dest.is_relative_to(reports) or dest.suffix.lower() != '.json':
        raise ValueError('output must be a JSON path under reports/')
    if dest.exists():
        raise ValueError('refuse to overwrite an existing report')
    rows = []
    for receipt in sorted((model / 'units/diagnostic').glob('*.json')):
        arm = json.loads(receipt.read_text(encoding='utf-8'))['row']['arm']
        rows.append(unit_report(receipt.with_suffix('.npz'), arm))
    by_arm = {}
    for arm in sorted({row['arm'] for row in rows}):
        group = [row for row in rows if row['arm'] == arm]
        replays = [row.get('ensemble_replay') for row in group if row.get('ensemble_replay')]
        shifts = [row['plan_shift'] for row in group if row.get('plan_shift')]
        tails = [row['discarded_tail'] for row in group if row.get('discarded_tail')]
        by_arm[arm] = {
            'units': len(group),
            'mean_abs_discarded_normalized_action': round(float(np.mean(
                [t['mean_abs_discarded'] for t in tails])), 6) if tails else None,
            'mean_plan_shift': round(float(np.mean([s['mean_abs_shift'] for s in shifts])), 6) if shifts else None,
            'per_lane_plan_shift': [round(float(np.mean([s['mean_lane_abs_shift'][lane] for s in shifts])), 6)
                                    for lane in range(HORIZON - 1)] if shifts else None,
            'ensemble_replay_exact_units': int(sum(bool(r['matches']) for r in replays)),
            'ensemble_replay_max_abs_error': round(float(max([r['max_abs_error'] for r in replays])), 12)
                                             if replays else None,
            'mean_covering_predictions': round(float(np.mean([r['mean_covering_predictions']
                                                              for r in replays])), 4) if replays else None,
        }
    report = {
        'schema': 'doastra-pusht-queue-staleness-v1',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'model_run': str(model),
        'source_contract_digest': json.loads(
            (model / 'P1_IDENTITY.json').read_text(encoding='utf-8'))['contract_digest'],
        'episodes_executed': 0, 'model_queries': 0, 'teacher_action_queries': 0, 'new_training_updates': 0,
        'ensemble_weights_over_one_window': ensemble_weights(),
        'normalized_ensemble_weights': normalized_weights(),
        'per_arm': by_arm,
        'claim_scope': 'offline re-reading of captured chunks from a completed run; it adds no evidence '
                       'about success rates and does not requalify any frozen decision',
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
    print('Created new offline report: %s' % dest)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
