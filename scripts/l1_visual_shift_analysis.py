"""V5: recompute the pilot matrix, paired effects and the frozen screen from recorded receipts.

Reads only the frozen manifests and the committed per-episode records of the completed cells. It
writes PAIRED_EFFECTS.csv, PILOT_DECISION.json, PILOT_DECISION.md, CELL_COMPLETENESS.csv,
TRAINING_COMPLETENESS.csv and OUTPUT_HASHES.json under
reports/l1_visual_shift/<protocol_digest>/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import visual_shift_pilot as pilot  # noqa: E402
from research.generalization import visual_shift_analysis as analysis  # noqa: E402


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_records(run_root, cfg):
    """Every committed episode of every cell, re-verified against its frozen job identity."""
    from spatial.workflow import load_record
    cells = read_json(Path(run_root) / 'manifests' / 'EVALUATION_CELLS.json')
    jobs = read_json(Path(run_root) / 'manifests' / 'TRAINING_JOBS.json')
    seed_pairs = sorted({job['optimizer_seed'] for job in jobs})
    rows = []
    integrity = []
    for cell in cells:
        cell_run = ROOT / cell['run']
        if not (cell_run / 'gate.json').is_file():
            integrity.append({'cell': cell['id'], 'status': 'MISSING'})
            continue
        jobs_json = read_json(cell_run / 'jobs.json')
        for job in jobs_json:
            row = load_record(str(cell_run), job)
            rows.append({'condition': job['condition']['id'], 'arm': job['arm'],
                         'optimizer_seed': job['optimizer_seed'], 'seed_pair': job['seed_pair'],
                         'reset_seed': job['seed'], 'valid': row['valid'], 'success': row['success'],
                         'initial_success': row['initial_success'], 'steps': row['steps'],
                         'wall_s': row['wall_s'], 'cell': cell['id']})
        integrity.append({'cell': cell['id'], 'status': read_json(cell_run / 'gate.json')['verdict']})
    return rows, seed_pairs, integrity


def completeness(cfg, run_root):
    state = pilot.status(Path(run_root), cfg)
    return {'models_complete': state['training_models_complete'],
            'models_expected': state['models_expected'],
            'cells_pass': state['evaluation_cells_pass'],
            'cells_expected': state['cells_expected'],
            'cells': state['evaluation'], 'models': state['training']}


def write_decision_markdown(out_dir, decision, analysis_effects, cfg, elapsed):
    lines = [f"# L1 visual-shift pilot decision: {decision['verdict']}", '',
             f'Protocol digest: `{decision["protocol_digest"]}`, '
             f'generated {decision["generated"]}.', '',
             '**Verdict.** ' + decision['verdict'] + '.', '']
    if decision['verdict'] == 'TECHNICALLY_INCOMPLETE_OR_INADMISSIBLE':
        lines += ['No efficacy statement is possible from this matrix: ', '']
    lines += ['## Frozen spending screens', '',
              '| Screen | Value | Pass |', '|---|---:|:--:|']
    for name, check in decision['screen_results'].items():
        lines.append(f'| {name} | {check["value"]} | {"yes" if check["pass"] else "no"} |')
    lines += ['', '## Per-seed effects', '',
              '| Seed pair | d_G (shifted) | d_H (home) |', '|---|---:|---:|']
    for seed in decision['seed_pairs']:
        lines.append(f"| {seed} | {decision['per_seed_dG'][str(seed)]:+.4f} | "
                     f"{decision['per_seed_dH'][str(seed)]:+.4f} |")
    lines += ['', '**Absolute rates** (eligible successes / eligible resets) are in '
                  'PAIRED_EFFECTS.csv and `absolute_rates` in PILOT_DECISION.json. Counts of '
                  'attempted, valid, initial-success, policy-failure and technical-failure episodes '
                  'are recorded per cell in CELL_COMPLETENESS.csv.', '',
              '## Uncertainty', '',
              f"d_G: mean {decision['interval_G']['mean']:+.4f}, "
              f"sd {decision['interval_G']['sd']:.4f}, "
              f"half-width {decision['interval_G']['half_width']:.4f} (df={decision['interval_G']['df']}).",
              f"d_H: mean {decision['interval_H']['mean']:+.4f}, "
              f"sd {decision['interval_H']['sd']:.4f}, "
              f"half-width {decision['interval_H']['half_width']:.4f} (df={decision['interval_H']['df']}).", '',
              'These are descriptive, conditional summaries over three seed pairs on one historical '
              'data pool. They are not a significance test, not a population home-noninferiority '
              'claim, and no bootstrap over rollout rows can substitute for the three learning '
              'replications. A truly zero home effect can fail the observed nonnegative-mean screen '
              'by sampling variation; that limitation is retained rather than re-thresholded.', '']
    lines += ['## Measured cost', '',
              f"Active seconds recorded by the completed cells: {elapsed:.0f} s "
              f"({elapsed / 3600:.2f} h) against the 24 h cap.", '',
              '## Boundaries', '']
    lines += [f"- {line}" for line in decision['limits']]
    lines += ['', 'One historical data pool. A pass supports designing an independent-data '
                  'replication, not launching one. A miss retires this augmentation configuration '
                  'and does not claim that all visual augmentation is ineffective.', '']
    (out_dir / 'PILOT_DECISION.md').write_text('\n'.join(lines), encoding='utf-8')


def write_cell_completion(out_dir, integrity, cells):
    rows = []
    for cell in cells:
        entry = next((row for row in integrity if row['cell'] == cell['id']), None)
        rows.append({'cell': cell['id'], 'model_id': cell['model_id'], 'arm': cell['arm'],
                     'optimizer_seed': cell['optimizer_seed'], 'seed_pair': cell['seed_pair'],
                     'condition': cell['condition'], 'seed_base': cell['seed_base'],
                     'attempted': 100, 'status': entry['status'] if entry else 'MISSING'})
    with (out_dir / 'CELL_COMPLETENESS.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ['cell'])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/generalization/l1_visual_shift_v1.json')
    parser.add_argument('--run')
    parser.add_argument('--out')
    args = parser.parse_args(argv)
    cfg = pilot.load_config(ROOT / args.config)
    run_root = Path(args.run) if args.run else ROOT / 'runs' / (
        'l1_visual_shift_' + pilot.protocol_digest(cfg)[:12])
    out_dir = Path(args.out) if args.out else ROOT / 'reports/l1_visual_shift' / \
        pilot.protocol_digest(cfg)[:12]
    out_dir.mkdir(parents=True, exist_ok=True)

    records, seed_pairs, integrity = load_records(run_root, cfg)
    complete = completeness(cfg, run_root)
    elapsed = 0.0
    for cell in read_json(run_root / 'manifests' / 'EVALUATION_CELLS.json'):
        path = ROOT / cell['run'] / 'elapsed.json'
        if path.is_file():
            elapsed += read_json(path)['seconds']
    budget_ok = bool(complete['models_complete'] == complete['models_expected']
                     and complete['cells_pass'] == complete['cells_expected']
                     and elapsed / 3600.0 <= cfg['budget']['total_active_hours_cap'])
    try:
        decision = analysis.analyse(records, seed_pairs, complete, budget_ok)
    except ValueError as exc:
        decision = {'verdict': 'TECHNICALLY_INCOMPLETE_OR_INADMISSIBLE',
                    'screen_results': {}, 'interval_G': {}, 'interval_H': {},
                    'per_seed_dG': {}, 'per_seed_dH': {}, 'absolute_rates': {}, 'cell_counts': {},
                    'limits': [f'{exc}'], 'blocked_reason': str(exc)}
    decision.update({'protocol_digest': pilot.protocol_digest(cfg), 'run': str(run_root),
                     'seed_pairs': seed_pairs, 'generated': __import__('datetime').datetime.now(
                         __import__('datetime').timezone.utc).isoformat(),
                     'cells': complete['cells_pass'], 'cells_expected': complete['cells_expected'],
                     'models': complete['models_complete'], 'models_expected': complete['models_expected'],
                     'active_seconds': elapsed,
                     'active_hours': elapsed / 3600.0,
                     'cap_hours': cfg['budget']['total_active_hours_cap'],
                     'augmentation': cfg['augmentation'], 'training': cfg['training']})
    analysis.write_effects_csv(out_dir / 'PAIRED_EFFECTS.csv',
                               {'dG': {int(k): v for k, v in decision.get('per_seed_dG', {}).items()},
                                'dH': {int(k): v for k, v in decision.get('per_seed_dH', {}).items()},
                                'rates': decision.get('absolute_rates', {})}, seed_pairs)
    pilot.completeness_ledger(run_root, cfg, out_dir / 'TRAINING_COMPLETENESS.csv')
    write_cell_completion(out_dir, integrity, read_json(run_root / 'manifests' /
                                                       'EVALUATION_CELLS.json'))
    (out_dir / 'PILOT_DECISION.json').write_text(
        json.dumps(decision, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    write_decision_markdown(out_dir, decision, {}, cfg, elapsed)
    outputs = {path.name: sha256_file(path) for path in sorted(out_dir.iterdir()) if path.is_file()}
    (out_dir / 'OUTPUT_HASHES.json').write_text(
        json.dumps({'schema': 'l1-visual-shift-output-hashes-v1',
                    'protocol_digest': pilot.protocol_digest(cfg), 'outputs': outputs},
                   indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'out': str(out_dir), 'verdict': decision['verdict'],
                      'cells': complete['cells_pass'], 'models': complete['models_complete'],
                      'active_hours': round(elapsed / 3600, 3)}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
