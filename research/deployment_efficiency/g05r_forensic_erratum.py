"""Forensic replay coverage erratum: correct the report-stage unit-set bug.

The 2026-10-05 forensic replay report was written with a report-stage defect:
``g05_eval.report`` builds the expected unit set with ``build_units(protocol,
digest)`` (g05_eval.py:417), which uses the protocol's registered fresh window
base (20270101), while the quality step builds its units through
``effective_reset_base`` (g05_eval.py:343) and honours the forensic override
``G05_RESET_BASE=20261201``. The report therefore compared the round's 625
committed receipts against a unit set from a different window, found zero
overlap, and stamped ``coverage_complete: false`` and ``evaluation_leakage:
true`` -- both blockers in ``gate_result`` are artifacts of that mismatch, not
properties of the round.

This script re-derives coverage, leakage and the per-model rates with the
correct base, reading the frozen code and the committed receipts only. It
writes nothing into the run directory and changes no gate: the forensic replay
is not a gate. The one-line source fix is deliberately deferred to the next
identity re-cast, because editing ``g05_eval.py`` now would drift the frozen
source closure that tonight's fresh round runs under.

Usage::

    python -B research/deployment_efficiency/g05r_forensic_erratum.py \
        --run runs/g05r_forensic_<digest12> \
        --out reports/deployment_direction_20261004/forensic/G05R_FORENSIC_COVERAGE_ERRATUM.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
RESULTS = ROOT / 'reports/deployment_direction_20261004'
FORENSIC_REPORT = RESULTS / 'forensic/G05R_FORENSIC_REPLAY_REPORT.json'


def build_erratum(run, protocol_path=RESULTS / 'G05R_PROTOCOL.json'):
    from research.deployment_efficiency import analysis, g05_eval, g05_protocol, g05_report
    protocol = g05_protocol.load_protocol(protocol_path)
    digest = g05_protocol.protocol_digest(protocol)
    replay = json.loads(Path(FORENSIC_REPORT).read_text(encoding='utf-8-sig'))
    base = int(replay['forensic_replay']['reset_base'])
    valid, corrupt = analysis.collect_receipts(Path(run))
    bodies = [body for body in valid.values() if body.get('kind') == 'quality']
    expected = g05_eval.build_units(protocol, digest, reset_base=base)
    coverage = g05_report.coverage_report(bodies, expected)
    leakage = g05_report.leakage_report(bodies, expected)
    rates = g05_report.rates_by_model(bodies)
    return {
        'schema': 'g05r-forensic-coverage-erratum-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'run': str(run),
        'protocol_digest': digest,
        'reset_base_used': base,
        'defect': {
            'where': 'g05_eval.py report subcommand, build_units(protocol, digest) '
                     'without the effective_reset_base override (line 417); the '
                     'quality subcommand passes it (line 343)',
            'effect': 'the report cross-checked receipts against the fresh-window '
                      'unit set, so every receipt looked missing and both '
                      '"coverage incomplete" and "evaluation leakage" blockers '
                      'were stamped onto gate_result',
            'scope': 'forensic rounds only; the fresh round uses the protocol base '
                     'in every subcommand and is unaffected',
            'fix_deferred_because': 'editing g05_eval.py now would drift the frozen '
                                    'source closure that the authorized fresh round '
                                    'runs under; the one-line fix lands at the next '
                                    'identity re-cast',
        },
        'corrected_coverage': coverage,
        'corrected_leakage': leakage,
        'rates_by_model': rates,
        'receipts_corrupt': len(corrupt),
        'reading': (
            'the receipt-derived rates in the original report were always correct '
            '(they are computed from the receipt bodies, not from the expected set); '
            'only coverage, leakage, integrity and gate_result were stamped wrong'
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default=str(sorted(
        (ROOT / 'runs').glob('g05r_forensic_*'))[0]))
    parser.add_argument('--out', default=str(
        RESULTS / 'forensic/G05R_FORENSIC_COVERAGE_ERRATUM.json'))
    args = parser.parse_args(argv)
    erratum = build_erratum(args.run)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(erratum, indent=2, ensure_ascii=False) + '\n',
                   encoding='utf-8')
    coverage = erratum['corrected_coverage']
    print(json.dumps({'out': str(out),
                      'reset_base': erratum['reset_base_used'],
                      'expected': coverage['expected_units'],
                      'observed': coverage['observed_units'],
                      'coverage_complete': coverage['coverage_complete'],
                      'evaluation_leakage': erratum['corrected_leakage']['evaluation_leakage']},
                     indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
