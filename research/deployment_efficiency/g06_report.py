"""G06 confirmation report: does the fixed few-step serving config reproduce
the teacher-screen pass on material untouched by any selection round?

Absolute screen against the pre-registered thresholds (home >= 60%, shifted
macro >= 40%, every condition >= 20%), coverage checked, side-by-side with the
G03 (DDPM-100) and G04 references. This confirms one fixed deployment
checkpoint/config - not a training-method claim.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import execution, fixed_policy_eval  # noqa: E402
from research.deployment_efficiency.g04_report import rates_by_model  # noqa: E402

SCREEN = {'home_min': 0.60, 'shifted_macro_min': 0.40, 'min_condition_min': 0.20}


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n',
                          encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--protocol', default=str(Path(
        ROOT) / 'reports/deployment_direction_20261002/rev_005/G06_CONFIRM_V1.json'))
    parser.add_argument('--g03-portfolio', default=str(Path(
        ROOT) / 'reports/deployment_direction_20261002/rev_003/PORTFOLIO_RESULTS.json'))
    parser.add_argument('--out-dir', default=str(Path(
        ROOT) / 'reports/deployment_direction_20261002/rev_005'))
    args = parser.parse_args(argv)

    from research.deployment_efficiency import protocol as protocol_mod
    doc = protocol_mod.load_protocol(args.protocol)
    units = fixed_policy_eval.build_quality_plan(doc, None)
    valid, corrupted = execution.collect_receipts(args.run)
    quality_bodies = [b for b in valid.values() if b.get('kind') == 'quality']
    per_model = rates_by_model(quality_bodies)
    stats = per_model.get('fewstep_ddim10', {})
    home = stats.get('home_rate')
    macro = stats.get('shifted_macro_rate')
    minimum = stats.get('min_condition_rate')
    verdict = ('PASS' if home is not None and home >= SCREEN['home_min']
               and macro is not None and macro >= SCREEN['shifted_macro_min']
               and minimum is not None and minimum >= SCREEN['min_condition_min']
               and stats.get('episodes') == 125
               else 'FAIL')
    g03 = load_json(args.g03_portfolio)
    g03_diffusion = next(c for c in g03['candidates'] if c['model_id'] == 'hist_diffusion')
    report = {
        'schema': 'g06-confirmation-report-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'protocol_id': doc['protocol_id'],
        'protocol_digest': protocol_mod.protocol_digest(doc),
        'run_root': str(args.run),
        'run_status': execution.run_status(args.run, [u['unit_id'] for u in units]),
        'claim': 'one fixed deployment checkpoint/config reproduces the teacher-screen '
                 'pass on untouched material (plan G06; not a training-method claim)',
        'per_model_rates': per_model,
        'corrupted_receipts': corrupted,
        'confirmation': {'verdict': verdict, 'screen': SCREEN,
                         'home': home, 'shifted_macro': macro, 'min_condition': minimum,
                         'episodes': stats.get('episodes')},
        'references': {
            'g03_ddpm100_serving': {
                'home': g03_diffusion['quality']['home_rate'],
                'shifted_macro': g03_diffusion['quality']['shifted_macro_rate'],
                'min_condition': g03_diffusion['quality']['min_condition_rate']},
        },
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'G06_CONFIRM_REPORT.json', report)
    print(json.dumps({'confirmation': verdict,
                      'home': home, 'shifted_macro': macro, 'min': minimum}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
