"""G05 acceptance: rates, the frozen gate evaluation and the admission report.

Every threshold is read from the frozen protocol document. There is no second
hard-coded copy: ``evaluate_acceptance`` takes the protocol and returns both the
checks and the verdict, and the report consumer only formats them.

Verdict vocabulary (the plan's decision matrix, not a new one):

``G05_DEV_GATE_PASS``              a registered candidate meets quality, size and
                                   latency gates
``G05_DEV_GATE_MISS``             the round ran and no candidate qualified
``G05_ADMISSION_BLOCKED``         integrity or resource blocking condition
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

CONDITIONS = ('home', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020')
SHIFTED = CONDITIONS[1:]
BASELINE = 'teacher_ddpm100'


def rates_by_model(bodies):
    """Per-model success rates with condition weighting fixed by the protocol.

    Invalid episodes (an initial state that already satisfies the predicate) are
    excluded from the rates, but a model whose every episode was invalid keeps a
    present-but-null entry so the gate can fail closed instead of silently
    vanishing from the report.
    """
    grouped = {}
    seen_models = set()
    for body in bodies:
        if body.get('kind') != 'quality':
            continue
        seen_models.add(body['model_id'])
        if not body.get('valid', True):
            continue
        grouped.setdefault(body['model_id'], {}).setdefault(body['condition'], []).append(
            bool(body['success']))
    out = {}
    for model_id in sorted(seen_models | set(grouped)):
        conditions = grouped.get(model_id, {})
        entry = {'per_condition': {}, 'episodes': 0, 'successes': 0}
        for condition in CONDITIONS:
            values = conditions.get(condition, [])
            entry['per_condition'][condition] = {
                'n': len(values), 'successes': int(sum(values)),
                'rate': (sum(values) / len(values)) if values else None}
            entry['episodes'] += len(values)
            entry['successes'] += int(sum(values))
        home = entry['per_condition']['home']['rate']
        shifted = [entry['per_condition'][c]['rate'] for c in SHIFTED]
        present = [value for value in shifted if value is not None]
        entry['home_rate'] = home
        entry['shifted_macro_rate'] = (sum(present) / len(present)) if present else None
        worst = [value for value in [home] + shifted if value is not None]
        entry['min_condition_rate'] = min(worst) if worst else None
        out[model_id] = entry
    return out


def coverage_report(bodies, expected_units):
    """Completeness against the frozen plan; missing units are named."""
    seen = {body['unit_id'] for body in bodies if body.get('kind') == 'quality'}
    expected = {unit['unit_id'] for unit in expected_units}
    missing = sorted(expected - seen)
    extra = sorted(seen - expected)
    return {'expected_units': len(expected), 'observed_units': len(seen),
            'missing_units': missing, 'unexpected_units': extra,
            'coverage_complete': not missing and not extra}


def leakage_report(bodies, expected_units):
    """Receive nothing that the frozen plan did not register."""
    lookups = {unit['unit_id']: unit for unit in expected_units}
    problems = []
    for body in bodies:
        if body.get('kind') != 'quality':
            continue
        unit = lookups.get(body['unit_id'])
        if unit is None:
            problems.append(f"{body['unit_id']}: not in the frozen plan")
            continue
        for field in ('model_id', 'condition', 'reset_seed', 'inference_seed'):
            if body.get(field) != unit[field]:
                problems.append(f"{body['unit_id']}: {field} {body.get(field)!r} != "
                                f"{unit[field]!r}")
    return {'evaluation_leakage': bool(problems), 'problems': problems[:20]}


def integrity_block(protocol, bodies, expected_units, *, source_drift,
                    teacher_drift, coverage):
    return {
        'coverage_complete': bool(coverage['coverage_complete']),
        'source_hashes_valid': not source_drift,
        'teacher_frozen': not teacher_drift,
        'evaluation_leakage': bool(leakage_report(bodies, expected_units)
                                   ['evaluation_leakage']),
        'source_drift_files': list(source_drift),
        'teacher_drift_files': list(teacher_drift),
        'receipt_count': len([b for b in bodies if b.get('kind') == 'quality']),
    }


def _rate(value):
    if value is None:
        return None
    return float(value)


def _passes(value):
    return bool(value) if isinstance(value, bool) else True


def evaluate_candidate(protocol, candidate, teacher, latency, size, integrity):
    gates = protocol['admission']['gates']
    quality = gates['quality']
    size_gate = gates['size']
    eps = 1e-9
    home = _rate(candidate['home_rate'])
    shifted = _rate(candidate['shifted_macro_rate'])
    worst = _rate(candidate['min_condition_rate'])
    parameter_count = size.get('parameter_count')
    weights_bytes = size.get('weight_bytes')
    peak_vram = size.get('peak_vram_bytes')
    latency_p95 = latency.get('p95') if latency else None
    checks = {
        'has_all_three_rates': None not in (home, shifted, worst),
        'home_rate': home is not None and home + eps >= quality['home_min'],
        'shifted_macro_rate': shifted is not None
        and shifted + eps >= quality['shifted_macro_min'],
        'min_condition_rate': worst is not None
        and worst + eps >= quality['min_condition_min'],
        'parameter_count': parameter_count is not None
        and parameter_count <= size_gate['parameter_count_max'],
        'weights_bytes': weights_bytes is not None
        and weights_bytes <= size_gate['weights_bytes_max'],
        'latency_p95_ms': latency_p95 is not None
        and latency_p95 <= size_gate['latency_p95_ms_max'],
        'peak_vram_bytes': peak_vram is not None
        and peak_vram <= size_gate['peak_vram_bytes_max'],
        'coverage_complete': bool(integrity['coverage_complete']),
        'source_hashes_valid': bool(integrity['source_hashes_valid']),
        'no_evaluation_leakage': not bool(integrity['evaluation_leakage']),
    }
    if teacher is not None and teacher.get('home_rate') is not None and home is not None:
        loss_pp = (teacher['home_rate'] - home) * 100.0
        checks['teacher_home_loss_within_pp'] = \
            loss_pp <= quality['teacher_home_loss_max_pp'] + 1e-9
        checks['teacher_home_loss_pp'] = loss_pp
    if teacher is not None and teacher.get('shifted_macro_rate') is not None \
            and shifted is not None:
        loss_pp = (teacher['shifted_macro_rate'] - shifted) * 100.0
        checks['teacher_shifted_macro_loss_within_pp'] = \
            loss_pp <= quality['teacher_shifted_macro_loss_max_pp'] + 1e-9
        checks['teacher_shifted_macro_loss_pp'] = loss_pp
    return {'checks': checks,
            'passed': all(_passes(value) for value in checks.values())}


def evaluate_acceptance(protocol, report):
    """Apply the frozen gates to one report document."""
    integrity = report['integrity']
    blocking = []
    if not integrity['coverage_complete']:
        blocking.append('coverage incomplete')
    if not integrity['source_hashes_valid']:
        blocking.append('source closure drift')
    if integrity['evaluation_leakage']:
        blocking.append('evaluation leakage')
    if not integrity['teacher_frozen']:
        blocking.append('teacher identity drift')
    if blocking:
        return {'verdict': 'G05_ADMISSION_BLOCKED', 'blocking': blocking,
                'candidates': {}, 'selected_candidate': None}

    teacher = report['teacher']
    results, qualifying = {}, []
    for name, candidate in sorted(report['candidates'].items()):
        verdict = evaluate_candidate(protocol, candidate, teacher,
                                     candidate.get('latency_ms'),
                                     candidate.get('size', {}), integrity)
        results[name] = verdict
        if verdict['passed']:
            qualifying.append(name)
    if qualifying:
        qualifying.sort(key=lambda name: (
            -(report['candidates'][name]['shifted_macro_rate'] or 0.0),
            -(report['candidates'][name]['min_condition_rate'] or 0.0), name))
        selected = qualifying[0]
        return {'verdict': 'G05_DEV_GATE_PASS', 'blocking': [],
                'candidates': results, 'selected_candidate': selected,
                'qualifying_candidates': qualifying,
                'note': 'a second qualifying candidate is reported, never averaged away'}
    return {'verdict': 'G05_DEV_GATE_MISS', 'blocking': [],
            'candidates': results, 'selected_candidate': None,
            'pre_registered_decision': protocol['admission'][
                'pre_registered_decisions']['both_light_both_below_quality'
                if all(('parameter_count' in value['checks']
                        and value['checks']['parameter_count'])
                       for value in results.values()) else
                'distilled_better_but_below_absolute_gate']}


def build_report(protocol, *, bodies, expected_units, latency_by_model, size_by_model,
                 source_drift, teacher_drift, generated_utc, run_identity,
                 probing_verdict=None):
    rates = rates_by_model(bodies)
    coverage = coverage_report(bodies, expected_units)
    leakage = leakage_report(bodies, expected_units)
    if BASELINE not in rates:
        raise ValueError('the paired teacher baseline is missing from the round')
    candidates = {}
    for model_id, entry in rates.items():
        if model_id == BASELINE:
            continue
        size = dict(size_by_model.get(model_id, {}))
        latency = latency_by_model.get(model_id, {})
        size.setdefault('peak_vram_bytes', size.get('peak_vram_bytes'))
        candidates[model_id] = {
            'home_rate': entry['home_rate'],
            'shifted_macro_rate': entry['shifted_macro_rate'],
            'min_condition_rate': entry['min_condition_rate'],
            'per_condition': entry['per_condition'],
            'episodes': entry['episodes'],
            'latency_ms': latency,
            'size': size,
        }
    report = {
        'schema': 'g05-development-report-v1',
        'generated_utc': generated_utc,
        'protocol_id': protocol['protocol_id'],
        'protocol_digest': run_identity.get('protocol_digest'),
        'mode': protocol['objective']['mode'],
        'run_identity': run_identity,
        'integrity': integrity_block(protocol, bodies, expected_units,
                                     source_drift=source_drift,
                                     teacher_drift=teacher_drift, coverage=coverage),
        'coverage': coverage,
        'leakage': leakage,
        'teacher': {
            'model_id': BASELINE,
            'home_rate': rates[BASELINE]['home_rate'],
            'shifted_macro_rate': rates[BASELINE]['shifted_macro_rate'],
            'min_condition_rate': rates[BASELINE]['min_condition_rate'],
            'per_condition': rates[BASELINE]['per_condition'],
            'episodes': rates[BASELINE]['episodes'],
            'latency_ms': latency_by_model.get(BASELINE, {}),
        },
        'candidates': candidates,
        'probing_verdict': probing_verdict,
        'honesty': [
            'this is development data for the G05 gate; any confirmation claim needs '
            'new material and a power freeze (plan G06)',
            'closed-loop simulator success is not a real-time deployment certificate',
            'candidate metrics are paired against the teacher on the SAME resets',
            'every registered arm/seed pair is reported; the best student alone is not '
            'a result',
        ],
    }
    return report


def write_report(path, report, protocol):
    import os
    result = evaluate_acceptance(protocol, report)
    report = dict(report)
    report['gate_result'] = result
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                   encoding='utf-8')
    os.replace(tmp, path)
    return report


def summarize(report):
    lines = [f"verdict: {report['gate_result']['verdict']}"]
    teacher = report['teacher']
    lines.append(f"teacher {teacher['model_id']}: home={_pct(teacher['home_rate'])} "
                 f"shifted={_pct(teacher['shifted_macro_rate'])} "
                 f"worst={_pct(teacher['min_condition_rate'])}")
    for name, candidate in sorted(report['candidates'].items()):
        state = report['gate_result']['candidates'].get(name, {})
        lines.append(f"{name}: home={_pct(candidate['home_rate'])} "
                     f"shifted={_pct(candidate['shifted_macro_rate'])} "
                     f"worst={_pct(candidate['min_condition_rate'])} "
                     f"gate={'PASS' if state.get('passed') else 'MISS'}")
    return '\n'.join(lines)


def _pct(value):
    return 'n/a' if value is None else f'{value * 100:.1f}%'


# Exit codes are the contract a caller scripts against.
EXIT_PASS = 0
EXIT_GATE_MISS = 4
EXIT_INTEGRITY = 5
EXIT_USAGE = 2


#: Integrity fields the gate actually consumes. ``require_source_closure_clean``
#: in the protocol is a directive, not an observation, so it is not required to be
#: present on a report.
REQUIRED_INTEGRITY = ('coverage_complete', 'source_hashes_valid', 'teacher_frozen',
                      'evaluation_leakage')


def accept(report, protocol):
    """Evaluate one report against the frozen protocol and print the verdict.

    The thresholds come from ``protocol['admission']['gates']`` and nowhere
    else. A second hard-coded copy of 0.75/0.65/0.50/5pp in this module would be
    exactly the drift the plan forbids, so the gate is a function of the digest
    the report was produced under.
    """
    missing = [key for key in REQUIRED_INTEGRITY
               if key not in report.get('integrity', {})]
    if missing:
        raise ValueError(f'the report carries no verdict for {missing}; a gate needs an '
                         'explicit integrity entry, not a default')
    result = evaluate_acceptance(protocol, report)
    for line in summarize(dict(report, gate_result=result)).splitlines():
        print(line)
    print(f'protocol_digest: {protocol_digest_of(protocol)}')
    if result['verdict'] == 'G05_ADMISSION_BLOCKED':
        return EXIT_INTEGRITY
    return EXIT_PASS if result['verdict'] == 'G05_DEV_GATE_PASS' else EXIT_GATE_MISS


def protocol_digest_of(protocol):
    from research.deployment_efficiency import g05_protocol
    return g05_protocol.protocol_digest(protocol)


def main(argv=None):
    """``g05_accept.py <report.json> [--protocol <G05_PROTOCOL.json>]``."""
    import argparse
    from research.deployment_efficiency import g05_protocol
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', help='the report written by g05_report.py')
    parser.add_argument('--protocol', default=str(
        Path(__file__).resolve().parents[2]
        / 'reports/deployment_direction_20261003/G05_PROTOCOL.json'))
    args = parser.parse_args(argv)
    protocol = g05_protocol.load_protocol(args.protocol)
    report = json.loads(Path(args.report).read_text(encoding='utf-8-sig'))
    drift = g05_protocol.check_source_closure(protocol['source_closure'])
    if drift:
        print(f'source closure drift: {drift}', file=sys.stderr)
        return EXIT_INTEGRITY
    return accept(report, protocol)


if __name__ == '__main__':
    raise SystemExit(main())
