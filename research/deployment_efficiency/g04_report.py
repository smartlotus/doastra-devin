"""G04 gate report: few-step vs teacher on the shared new resets.

Computes the plan's development gate relative to the teacher measured on the
SAME reset round: home loss, shifted macro loss (both must be within -5pp) and
batch=1 latency speedup (must be >= 2x). NFE and coverage are checked against
the frozen protocol. The verdict routes the plan: FEWSTEP_GATE_PASS closes
distillation spending and moves to confirmation/delivery; FEWSTEP_GATE_MISS
opens the G05 distillation branch.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import analysis, execution, fixed_policy_eval  # noqa: E402

CONDITIONS = ('home', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020')
TEACHER = 'teacher_ddpm100'
FAST = 'fewstep_ddim10'


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n',
                          encoding='utf-8')


def rates_by_model(quality_bodies):
    cells = defaultdict(lambda: defaultdict(lambda: {'n': 0, 's': 0}))
    for body in quality_bodies:
        cell = cells[body['model_id']][body['condition']]
        cell['n'] += 1
        cell['s'] += int(bool(body['success']))
    out = {}
    for model, conds in cells.items():
        rates = {c: (conds[c]['s'] / conds[c]['n'] if conds[c]['n'] else None)
                 for c in CONDITIONS}
        measured_shifted = [r for c, r in rates.items() if c != 'home' and r is not None]
        out[model] = {
            'conditions': {c: dict(conds[c], rate=rates[c]) for c in CONDITIONS},
            'home_rate': rates['home'],
            'shifted_macro_rate': (sum(measured_shifted) / len(measured_shifted)
                                   if measured_shifted else None),
            'episodes': sum(c['n'] for c in conds.values()),
        }
    return out


def evaluate_gate(per_model, latency_summary, gate, expected_total_per_model,
                  teacher_id=None, fast_id=None, expected_nfe=None):
    teacher_id = teacher_id or TEACHER
    fast_id = fast_id or FAST
    expected_nfe = expected_nfe or [10]
    teacher = per_model.get(teacher_id, {})
    fast = per_model.get(fast_id, {})
    coverage_ok = (teacher.get('episodes', 0) == expected_total_per_model
                   and fast.get('episodes', 0) == expected_total_per_model)
    home_loss = (teacher.get('home_rate') - fast.get('home_rate')) * 100 \
        if teacher.get('home_rate') is not None and fast.get('home_rate') is not None else None
    macro_loss = (teacher.get('shifted_macro_rate') - fast.get('shifted_macro_rate')) * 100 \
        if teacher.get('shifted_macro_rate') is not None \
        and fast.get('shifted_macro_rate') is not None else None
    teacher_latency = (latency_summary.get(teacher_id, {}).get('chunk_decision_ms') or {})
    fast_latency = (latency_summary.get(fast_id, {}).get('chunk_decision_ms') or {})
    t_p50 = teacher_latency.get('p50')
    f_p50 = fast_latency.get('p50')
    speedup = t_p50 / f_p50 if t_p50 and f_p50 else None
    teacher_nfe = latency_summary.get(teacher_id, {}).get('nfe_per_measurement_observed')
    fast_nfe = latency_summary.get(fast_id, {}).get('nfe_per_measurement_observed')
    checks = {
        'coverage_complete': coverage_ok,
        'home_loss_within_gate': None if home_loss is None else home_loss <= gate['home_loss_max_pp'],
        'shifted_macro_loss_within_gate': None if macro_loss is None
        else macro_loss <= gate['shifted_macro_loss_max_pp'],
        'latency_speedup_at_least_2x': None if speedup is None
        else speedup >= gate['latency_speedup_min'],
        'fast_nfe_is_frozen_steps': bool(fast_nfe) and fast_nfe == expected_nfe,
    }
    verdict = ('FEWSTEP_GATE_PASS' if all(v is True for v in checks.values())
               else 'FEWSTEP_GATE_MISS')
    return {'verdict': verdict, 'checks': checks,
            'home_loss_pp': round(home_loss, 2) if home_loss is not None else None,
            'shifted_macro_loss_pp': round(macro_loss, 2) if macro_loss is not None else None,
            'latency_speedup_x': round(speedup, 2) if speedup is not None else None,
            'teacher_latency_p50_ms': t_p50, 'fast_latency_p50_ms': f_p50,
            'teacher_nfe_observed': teacher_nfe, 'fast_nfe_observed': fast_nfe,
            'gate': gate,
            'meaning': {
                'FEWSTEP_GATE_PASS': 'deliver the few-step serving config; distillation '
                                     'spending is closed per plan G04',
                'FEWSTEP_GATE_MISS': 'open the G05 distillation branch with a fresh '
                                     'admission contract',
            }[verdict]}


def build_report(run_root, protocol_path):
    from research.deployment_efficiency import protocol as protocol_mod
    doc = protocol_mod.load_protocol(protocol_path)
    units = fixed_policy_eval.build_quality_plan(doc, None)
    valid, corrupted = analysis.collect_receipts(run_root)
    quality_bodies = [b for b in valid.values() if b.get('kind') == 'quality']
    latency_summary = {b['model_id']: b.get('summary') or {}
                       for b in valid.values() if b.get('kind') == 'latency'}
    per_model = rates_by_model(quality_bodies)
    gate = doc['screens']['development_gate_relative_to_teacher']
    expected = doc['conditions']['shared_base_resets'] * len(doc['conditions']['ids'])
    model_ids = [m['model_id'] for m in doc['models']]
    fast_model = doc['models'][1]
    override = fast_model.get('scheduler_override') or {}
    expected_nfe = [override['num_inference_steps']] if override.get('num_inference_steps')         else [fast_model['training_noise_timesteps']]
    gate_result = evaluate_gate(per_model, latency_summary, gate, expected,
                                teacher_id=model_ids[0], fast_id=model_ids[1],
                                expected_nfe=expected_nfe)
    budget = load_json(Path(run_root) / 'budget_ledger.json')
    auth = load_json(Path(run_root) / 'authorization.json')
    prefix = load_json(Path(run_root) / 'PREFIX_REPORT.json')
    teacher_id = doc['models'][0]['model_id']
    fast_id = doc['models'][1]['model_id']
    paired = {'pairs': 0, 'teacher_wins': 0, 'fast_wins': 0, 'ties': 0}
    by_pair = defaultdict(dict)
    for body in quality_bodies:
        by_pair[(body['condition'], body['reset_seed'])][body['model_id']] = \
            bool(body['success'])
    for (_c, _s), outcomes in sorted(by_pair.items(), key=lambda kv: kv[0]):
        if len(outcomes) < 2:
            continue
        paired['pairs'] += 1
        t = outcomes.get(teacher_id)
        f = outcomes.get(fast_id)
        if t and not f:
            paired['teacher_wins'] += 1
        elif f and not t:
            paired['fast_wins'] += 1
        else:
            paired['ties'] += 1
    return {
        'schema': 'g04-gate-report-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'protocol_id': doc['protocol_id'],
        'protocol_digest': protocol_mod.protocol_digest(doc),
        'run_root': str(run_root),
        'run_status': execution.run_status(run_root, [u['unit_id'] for u in units]),
        'latency_summaries': latency_summary,
        'budget': {'cap_hours': auth.get('cap_hours'),
                   'spent_hours': round(budget['spent_seconds'] / 3600, 3)},
        'per_model_rates': per_model,
        'paired': paired,
        'prefix_nfe': {m: stats['nfe_per_chunk_measured']
                       for m, stats in prefix['models'].items()},
        'gate_result': gate_result,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--protocol', default=str(Path(
        ROOT) / 'reports/deployment_direction_20261002/rev_004/G04_FEWSTEP_V1.json'))
    parser.add_argument('--out-dir', default=str(Path(
        ROOT) / 'reports/deployment_direction_20261002/rev_005'))
    parser.add_argument('--out-name', default=None,
                        help='output file name (default G04_GATE_REPORT.json)')
    args = parser.parse_args(argv)
    report = build_report(args.run, args.protocol)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / (args.out_name or 'G04_GATE_REPORT.json'), report)
    write_json(Path(args.run) / 'ANALYSIS.json',
               {'note': 'derived from receipts via g04_report.build_report',
                'per_model_rates': report['per_model_rates']})
    print(json.dumps({'verdict': report['gate_result']['verdict'],
                      'checks': report['gate_result']['checks'],
                      'out_dir': str(out)}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
