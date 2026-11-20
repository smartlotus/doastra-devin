"""V5 analysis for the L1 visual-shift pilot v2.

v2 = v1 with one pre-registered change (the checkpoint rule; see
docs/L1_VISUAL_SHIFT_V2_DESIGN.md). Same frozen estimands, screens and reporting obligations:
per-seed d_G over the four shifted conditions, d_H on home, macro not pooled, descriptive t
intervals, all absolute rates, single-pool limitation.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import visual_shift_v2 as v2  # noqa: E402
from research.generalization import visual_shift_analysis as analysis  # noqa: E402


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_records(run_root):
    from spatial.workflow import load_record
    cells = read_json(Path(run_root) / 'manifests' / 'EVALUATION_CELLS.json')
    jobs = read_json(Path(run_root) / 'manifests' / 'TRAINING_JOBS.json')
    seed_pairs = sorted({job['optimizer_seed'] for job in jobs})
    rows = []
    integrity = []
    for cell in cells:
        cell_run = ROOT / cell['run']
        gate_path = cell_run / 'gate.json'
        if not gate_path.is_file():
            integrity.append({'cell': cell['id'], 'status': 'MISSING'})
            continue
        integrity.append({'cell': cell['id'], 'status': read_json(gate_path)['verdict']})
        for job in read_json(cell_run / 'jobs.json'):
            row = load_record(str(cell_run), job)
            rows.append({'condition': job['condition']['id'], 'arm': job['arm'],
                         'optimizer_seed': job['optimizer_seed'], 'seed_pair': job['seed_pair'],
                         'reset_seed': job['seed'], 'valid': row['valid'],
                         'success': row['success'], 'initial_success': row['initial_success']})
    return rows, seed_pairs, integrity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/generalization/l1_visual_shift_v2.json')
    parser.add_argument('--run')
    parser.add_argument('--out')
    args = parser.parse_args(argv)
    cfg = v2.load_config(ROOT / args.config)
    run_root = Path(args.run) if args.run else ROOT / 'runs' / (
        'l1_visual_shift_' + v2.protocol_digest(cfg)[:12])
    out_dir = Path(args.out) if args.out else ROOT / 'reports/l1_visual_shift' / (
        'v2_' + v2.protocol_digest(cfg)[:12])
    out_dir.mkdir(parents=True, exist_ok=True)

    state = v2.status(run_root, cfg)
    checkerpoint_state = read_json(run_root / 'manifests' / 'CHECKPOINT_RESOLUTION.json') \
        if (run_root / 'manifests' / 'CHECKPOINT_RESOLUTION.json').is_file() else {}
    records, seed_pairs, integrity = load_records(run_root)
    complete = {'models_complete': state['training_models_complete'],
                'models_expected': state['models_expected'],
                'cells_pass': state['evaluation_cells_pass'],
                'cells_expected': state['cells_expected']}
    elapsed = 0.0
    for cell in read_json(run_root / 'manifests' / 'EVALUATION_CELLS.json'):
        path = ROOT / cell['run'] / 'elapsed.json'
        if path.is_file():
            elapsed += read_json(path)['seconds']
    budget_ok = (complete['models_complete'] == complete['models_expected']
                 and complete['cells_pass'] == complete['cells_expected']
                 and elapsed / 3600.0 <= cfg['budget']['total_active_hours_cap'])
    decision = analysis.analyse(records, seed_pairs, complete, budget_ok)
    decision.update({'protocol': cfg['protocol'], 'parent_protocol': cfg['parent_protocol'],
                     'protocol_digest': v2.protocol_digest(cfg), 'run': str(run_root),
                     'checkpoint_rule': cfg['checkpoint_rule']['id'],
                     'checkpoint_state': checkerpoint_state,
                     'cells': complete['cells_pass'], 'cells_expected': complete['cells_expected'],
                     'active_hours': elapsed / 3600.0,
                     'cap_hours': cfg['budget']['total_active_hours_cap'],
                     'generated': dt.datetime.now(dt.timezone.utc).isoformat()})
    analysis.write_effects_csv(out_dir / 'PAIRED_EFFECTS.csv', {
        'dG': {int(k): v for k, v in decision.get('per_seed_dG', {}).items()},
        'dH': {int(k): v for k, v in decision.get('per_seed_dH', {}).items()},
        'rates': decision.get('absolute_rates', {})}, seed_pairs)
    with (out_dir / 'CELL_COMPLETENESS.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=['cell', 'arm', 'condition', 'seed_base',
                                                    'attempted', 'status'])
        writer.writeheader()
        for row in analysis_cell_rows(run_root, integrity):
            writer.writerow(row)
    (out_dir / 'PILOT_DECISION.json').write_text(
        json.dumps(decision, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    write_decision_markdown(out_dir, decision, cfg, elapsed)
    outputs = {path.name: sha256_file(path) for path in sorted(out_dir.iterdir()) if path.is_file()}
    (out_dir / 'OUTPUT_HASHES.json').write_text(json.dumps(
        {'schema': 'l1-visual-shift-output-hashes-v2',
         'protocol_digest': v2.protocol_digest(cfg), 'outputs': outputs}, indent=2) + '\n',
        encoding='utf-8')
    print(json.dumps({'out': str(out_dir), 'verdict': decision['verdict'],
                      'cells': complete['cells_pass'], 'models': complete['models_complete'],
                      'active_hours': round(elapsed / 3600, 3)}, indent=2))
    return 0


def analysis_cell_rows(run_root, integrity):
    cells = read_json(Path(run_root) / 'manifests' / 'EVALUATION_CELLS.json')
    rows = []
    status_by_cell = {row['cell']: row['status'] for row in integrity}
    for cell in cells:
        rows.append({'cell': cell['id'], 'arm': cell['arm'], 'condition': cell['condition'],
                     'seed_base': cell['seed_base'], 'attempted': cell['count'],
                     'status': status_by_cell.get(cell['id'], 'MISSING')})
    return rows


def write_decision_markdown(out_dir, decision, cfg, elapsed):
    lines = [f"# L1 visual-shift pilot v2 — {decision['verdict']}", '',
             f"Parent protocol: `{cfg['parent_protocol']}`, one pre-registered change: "
             f"`{cfg['checkpoint_rule']['id']}`.", '',
             '| Screen | Value | Pass |', '|---|---:|:--:|']
    for name, check in decision.get('screen_results', {}).items():
        lines.append(f"| {name} | {check['value']} | {'yes' if check['pass'] else 'no'} |")
    lines += ['', 'Per-seed effects and absolute rates are in PILOT_DECISION.json and '
                  'PAIRED_EFFECTS.csv. The screens, estimands and reporting obligations are '
                  'unchanged from v1.', '',
              f"Active time: {elapsed / 3600:.2f} h against the "
              f"{cfg['budget']['total_active_hours_cap']} h cap.", '',
              '## Boundaries', '']
    lines += [f"- {line}" for line in decision.get('limits', [])]
    (out_dir / 'PILOT_DECISION.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    raise SystemExit(main())
