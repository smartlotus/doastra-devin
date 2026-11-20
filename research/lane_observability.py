"""CPU-only, read-only lane-observability audit for the mainline F1/F2 identities.

Answers one question with evidence: can the source lane of each executed PushT/FTE action be recovered
from what is already committed? It verifies receipts through the real reader, measures the executed command
stream, and refuses to invent anything. It never simulates, loads weights, queries a teacher or launches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from research.g2_diagnostic.runner import verified_unit


def _audit_arm(label, run_dir, model_cfg, arm, resets, seed):
    keys_seen, chunks, actions, digests, invalid = set(), 0, [], set(), 0
    for entry in resets:
        saved = verified_unit(Path(run_dir) / f'model_{seed}', f'{seed}|{arm}|{entry["seed"]}', model_cfg)
        if saved is None:
            raise ValueError('missing committed unit for %s seed %s' % (arm, entry['seed']))
        row, arrays = saved
        digests.add(row['contract_digest'])
        invalid += not row['valid']
        keys_seen |= set(arrays)
        actions.append(np.asarray(arrays['action_xy'], dtype=np.float64))
    series = [a for a in actions if a.size]
    identical = [float(np.mean(np.all(np.diff(a, axis=0) == 0, axis=1))) for a in series if len(a) > 1]
    distinct = [float(len({tuple(r) for r in a}) / len(a)) for a in series]
    runs = []
    for a in series:
        best = cur = 1
        for i in range(1, len(a)):
            cur = cur + 1 if np.array_equal(a[i], a[i - 1]) else 1
            best = max(best, cur)
        runs.append(best)
    return {
        'arm': arm, 'label': label, 'model_seed': seed,
        'episodes_verified': len(actions), 'distinct_contract_digests': sorted(digests),
        'invalid_initial_states': invalid,
        'mean_steps': round(float(np.mean([len(a) for a in series])), 2),
        'array_keys_present': sorted(keys_seen),
        'predicted_chunk_array_present': sorted(k for k in keys_seen if 'chunk' in k and 'noise' not in k),
        'raw_pixels_present': sorted(k for k in keys_seen if k in ('cam_top', 'cam_side')),
        'identical_adjacent_commands_pct': round(100.0 * float(np.mean(identical)), 2) if identical else None,
        'distinct_commands_per_step': round(float(np.mean(distinct)), 4) if distinct else None,
        'median_longest_identical_run': int(np.median(runs)) if runs else None,
        'max_identical_run': int(max(runs)) if runs else None,
        'mean_adjacent_command_displacement': round(float(np.mean(
            [np.mean(np.linalg.norm(np.diff(a, axis=0), axis=1)) for a in series if len(a) > 1])), 6)
            if len(series) else None,
    }


def build(project_root: Path) -> dict:
    from research.feedback_cycle import config as f1
    from research.execution_split import config as f2

    root = Path(project_root).resolve(strict=True)
    cfg1 = f1.load()
    cfg2 = f2.load()
    payload = f2.rollout_cfg(cfg2)
    resets = payload['diagnostic']['reset_payload']['resets']
    f1_run = root / 'runs/feedback_cycle_20261010'
    f2_run = root / 'runs/execution_split_20261010'
    arms = []
    for seed in cfg2['diagnostic']['train_seeds']:
        bound1 = f1.model_cfg(f1.effective_cfg(cfg1, f1.common.read_json(f1_run / 'RESETS_MATERIALIZED.json')), seed)
        for arm, run in (('baseline_h6', f1_run), ('baseline_h1', f1_run), (f2.ARM, f2_run)):
            cfg = bound1 if run is f1_run else f2.model_cfg(payload, seed)
            arms.append(_audit_arm('F1' if run is f1_run else 'F2', run, cfg, arm, resets, seed))
    unknown = ['source lane index of each executed action', 'full generated chunk per replan',
               'what lanes 1..5 would have commanded at a past state']
    return {
        'schema': 'doastra-lane-observability-v1', 'project_root': str(root),
        'new_episodes_executed': 0, 'new_training_updates': 0, 'new_teacher_queries': 0,
        'gpu_used': False, 'simulator_used': False,
        'receipt_integrity': 'every audited unit was read through g2_diagnostic.runner.verified_unit, which '
                             're-hashes the npz and rejects a contract-digest change',
        'arms': arms,
        'classification': {
            'OBSERVED': ['executed action stream per step, step counts, success and failure stage, camera '
                         'hash per policy call, and the executed-command statistics in this file'],
            'UNKNOWN': unknown,
            'NEED_NEW_INSTRUMENT': ['research/lane_provenance.py instrument() + ChunkCapture on a newly '
                                    'authorized identity that passes on_replan and commits '
                                    'captured_replan_steps/captured_predicted_chunks'],
        },
        'why_replay_is_not_a_substitute': 'closed-loop replay of a committed action stream is not '
                                         'camera-faithful on this stack, so unexecuted lanes cannot be '
                                         'recovered by re-stepping old episodes; recorded separately in '
                                         'reports/execution_split_20261010/RESULT_REPORT.md section 7',
        'claim_scope': 'observability audit of already committed mainline receipts; not a cause, not a '
                       'behavioural result, and not independent confirmation',
    }


def _table(report: dict) -> str:
    lines = ['arm                        src episodes identical_adj%  distinct/step  longest_run  mean|da|   chunk_array  pixels']
    for a in report['arms']:
        lines.append('%-26s %-3s %8d %12s %13s %11s %9s %11s %7s' % (
            a['arm'][:26], a['src'] if 'src' in a else a['label'], a['episodes_verified'],
            a['identical_adjacent_commands_pct'], a['distinct_commands_per_step'],
            a['median_longest_identical_run'], a['mean_adjacent_command_displacement'],
            ','.join(a['predicted_chunk_array_present']) or 'none',
            ','.join(a['raw_pixels_present']) or 'none'))
    return '\n'.join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root', type=Path, default=Path('.'))
    ap.add_argument('--output', help='new JSON only under reports/; omit for stdout and zero writes')
    opts = ap.parse_args(argv)
    root = Path(opts.project_root).resolve(strict=True)
    try:
        report = build(root)
    except Exception as exc:
        print('REFUSED: %s: %s' % (type(exc).__name__, exc), file=sys.stderr)
        return 2
    print(_table(report))
    print('\nUNKNOWN (unrecoverable from committed receipts): ' + '; '.join(report['classification']['UNKNOWN']))
    print('episodes verified:', sum(a['episodes_verified'] for a in report['arms']))
    if opts.output is None:
        return 0
    dest = (root / opts.output).resolve()
    reports = (root / 'reports').resolve()
    if not dest.is_relative_to(reports) or dest.suffix.lower() != '.json':
        print('REFUSED: outputs must be new JSON files under project_root/reports/', file=sys.stderr)
        return 2
    if dest.exists():
        print('REFUSED: refusing to overwrite %s' % dest, file=sys.stderr)
        return 2
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    print('created %s sha256=%s' % (dest, hashlib.sha256(dest.read_bytes()).hexdigest()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
