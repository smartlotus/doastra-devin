"""P2 registered analysis: does the student plus a learned head, with no analytical corrector, complete more tasks?

The claim being judged is deliberately narrow. Success is credited only to an unassisted trained student, so the
primary contrast is the residual arm against the CLOSED P02 unassisted baseline on the same ten paired states, and
the P03 assisted arm is reported beside it as a helper ceiling, never as the same category. Reference runs are
re-verified from their own manifest and trace bytes rather than trusted from a summary.
"""
import csv
import io

import numpy as np

from .evaluation import eval_report
from .storage import ROOT, digest, file_hash, inside, read_json, write_json, atomic_write
from .terminal_residual import VERSION

BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED = 918099
SIGNAL_PP = 10.0
VERDICTS = ('HEAD_TRAINING_FAILED', 'NO_SIGNAL', 'DEVELOPMENT_SIGNAL', 'REGRESSION_BLOCKED')


def _arm_rows(plan, unit):
    """Verify one committed evaluation run and return its per-state rows."""
    run = inside(unit['run'])
    manifest = read_json(run / 'manifest.json')
    ident = manifest['identity']
    if digest(ident) != manifest['identity_hash']:
        raise ValueError('arm manifest checksum mismatch')
    if ident['spec'] != plan['task_spec'] or ident['files']['src/manipulation_lab/env.py'] != plan['environment_sha256']:
        raise ValueError('arm task or environment identity changed')
    model = next(m for m in plan['models'] if f"{m['arm']}_{m['seed']}" == unit['model'])
    if (ident['checkpoint_sha256'] != model['checkpoint_sha256']
            or ident['checkpoint_receipt_sha256'] != model['checkpoint_receipt_sha256']):
        raise ValueError('arm checkpoint differs from the registered student')
    report = eval_report(run)
    if not report['complete']:
        raise ValueError('arm evaluation is incomplete: ' + unit['id'])
    rows = []
    for job in manifest['jobs']:
        receipt = read_json(run / 'episodes' / f"{job['index']:03d}" / 'episode.json')
        trace = run / 'episodes' / f"{job['index']:03d}" / 'trace.npz'
        if file_hash(trace) != receipt['trace_sha256'] or receipt['seed'] != job['seed']:
            raise ValueError('arm trace bytes or schedule disagree with the receipt')
        rows.append({'unit': unit['id'], 'seed': receipt['seed'], 'success': bool(receipt['success']),
                     'termination': receipt['termination'], 'steps': int(receipt['steps']),
                     'error': receipt.get('error'), 'residual': receipt.get('residual')})
    return rows


def _reference_rows(plan, unit):
    """The closed arms are read under their own contract: baseline has no corrector, xy_only must have it."""
    run = inside(unit['run'])
    ident = read_json(run / 'manifest.json')['identity']
    from .placement_feedback import validate
    if ident.get('placement_feedback') != validate(unit['feedback']):
        raise ValueError('reference feedback contract changed')
    rows = _arm_rows(plan, {**unit, 'model': unit['model']})
    if any(r['residual'] is not None for r in rows):
        raise ValueError('a reference arm carries a residual head; it is not the closed record')
    return rows


def _paired(a, b, seeds):
    by_a = {r['seed']: r['success'] for r in a}
    by_b = {r['seed']: r['success'] for r in b}
    return {s: (int(by_a[s]) - int(by_b[s])) for s in seeds}


def _bootstrap(deltas, seeds):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = [[s for s in seeds if s % 2 == parity] for parity in (0, 1)]
    draws = []
    for _ in range(BOOTSTRAP_SAMPLES):
        picked = [rng.choice(g) for g in groups]
        draws.append(100.0 * float(np.mean([deltas[s] for s in picked])))
    return [round(float(np.percentile(draws, q)), 2) for q in (2.5, 97.5)]


def decide(primary_pp, regressions, complete):
    """The registered table, as a pure function so the branch logic is testable before any number exists."""
    if not complete:
        return 'NO_SIGNAL'
    if regressions:
        return 'REGRESSION_BLOCKED'
    return 'DEVELOPMENT_SIGNAL' if primary_pp >= SIGNAL_PP else 'NO_SIGNAL'


def analyze(plan):
    seeds = [r['seed'] for r in plan['initial_states']]
    head_report = read_json(inside(head_unit_of(plan)['run']) / 'TRAINING_REPORT.json')
    if not head_report.get('complete'):
        return {'protocol': plan['protocol'], 'verdict': 'HEAD_TRAINING_FAILED', 'complete': False,
                'episodes': [], 'claim_scope': 'Head did not reach its registered update count; no capability claim possible.'}
    head_run = inside(head_unit_of(plan)['run'])
    head_receipt = read_json(inside(head_report['head']) / 'head.json')
    arm = next(u for u in plan['units'] if u['kind'] == 'evaluation')
    if arm.get('terminal_residual') != head_unit_of(plan)['id']:
        raise ValueError('evaluation arm is not bound to this stage head')
    rows = _arm_rows(plan, arm)
    references = {u['id']: _reference_rows(plan, u) for u in plan['reference_units']}
    baseline = references[next(u['id'] for u in plan['reference_units'] if validate_mode(u['feedback']) == 'baseline')]
    assisted = references[next(u['id'] for u in plan['reference_units'] if validate_mode(u['feedback']) == 'xy_only')]
    deltas = _paired(rows, baseline, seeds)
    primary_pp = 100.0 * sum(deltas.values()) / len(deltas)
    regressions = [s for s, d in deltas.items() if d < 0]
    gains = [s for s, d in deltas.items() if d > 0]
    interval = _bootstrap(deltas, seeds)
    complete = len(rows) == len(seeds)
    verdict = decide(primary_pp, regressions, complete)
    assisted_deltas = _paired(rows, assisted, seeds)
    return {'protocol': plan['protocol'], 'verdict': verdict, 'complete': complete,
            'primary': plan['primary'], 'primary_difference_pp': round(primary_pp, 2), 'bootstrap_interval_pp': interval,
            'bootstrap_samples': BOOTSTRAP_SAMPLES, 'bootstrap_seed': BOOTSTRAP_SEED,
            'states_gained': sorted(gains), 'states_regressed': sorted(regressions),
            'successes': {'residual_unassisted': sum(int(r['success']) for r in rows),
                          'baseline_unassisted': sum(int(r['success']) for r in baseline),
                          'xy_only_assisted': sum(int(r['success']) for r in assisted)},
            'head': {'step': head_receipt['step'], 'sha256': head_receipt['sha256'],
                     'training_identity': head_receipt['training_identity'],
                     'contract': head_receipt['spec'], 'base_checkpoint_sha256': head_receipt['base_checkpoint_sha256'],
                     'loss_first_10': head_report['loss_first_10'], 'loss_last_10': head_report['loss_last_10'],
                     'elapsed_seconds': head_report['elapsed_seconds']},
            'residual_usage': {'applied_steps': sum((r['residual'] or {}).get('applied_steps', 0) for r in rows),
                               'max_abs_delta': round(max(((r['residual'] or {}).get('max_abs_delta', 0.0) for r in rows), default=0.0), 6),
                               'head_seconds_total': round(sum((r['residual'] or {}).get('head_seconds', 0.0) for r in rows), 6)},
            'assisted_ceiling_difference_pp': round(100.0 * sum(assisted_deltas.values()) / len(assisted_deltas), 2),
            'episodes': rows, 'reference_episodes': {'baseline_unassisted': baseline, 'xy_only_assisted': assisted},
            'automatic_additional_budget': False, 'new_training_updates_after_this_analysis': 0,
            'decision_table': plan['decision_table'],
            'claim_scope': 'Unassisted trained-student capability on ten reused development states, one optimizer seed, '
                           'one checkpoint, offline expert-state supervision. Not independent confirmation, not novelty, '
                           'and the assisted P03 arm stays a different category.'}


def head_unit_of(plan):
    return next(u for u in plan['units'] if u['kind'] == 'residual_training')


def validate_mode(config):
    from .placement_feedback import validate
    return validate(config)['mode']


def write_results(output, plan, result):
    output = inside(output)
    if output.exists():
        receipt = read_json(output / 'RESULTS_MANIFEST.json')
        if receipt['plan_sha256'] != digest(plan) or read_json(output / 'RESULTS.json') != result:
            raise ValueError('Committed P2 result changed')
        for name, sha in receipt['files'].items():
            if file_hash(output / name) != sha:
                raise ValueError('Committed P2 artifact changed')
        return receipt
    import uuid
    staging = output.parent / ('.pending-results-' + uuid.uuid4().hex[:8])
    staging.mkdir(parents=True)
    write_json(staging / 'RESULTS.json', result)
    fields = ['unit', 'seed', 'termination', 'success', 'steps', 'error', 'residual_applied', 'residual_max_delta']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    for row in result['episodes']:
        writer.writerow({**row, 'residual_applied': (row['residual'] or {}).get('applied_steps'),
                         'residual_max_delta': (row['residual'] or {}).get('max_abs_delta')})
    atomic_write(staging / 'EPISODES.csv', stream.getvalue().encode())
    lines = ['# P2 learnable terminal residual', '',
             'Registered verdict: **%s**; residual unassisted %d/10 vs unassisted baseline %d/10 (%+.2f pp %s), '
             'assisted ceiling %d/10.' % (result['verdict'], result['successes']['residual_unassisted'],
                                          result['successes']['baseline_unassisted'], result['primary_difference_pp'],
                                          result['bootstrap_interval_pp'], result['successes']['xy_only_assisted']), '',
             '| seed | residual unassisted | baseline unassisted | delta | head applied steps | head max abs delta |', '|---|---|---|---|---:|---:|']
    for row in result['episodes']:
        base = next(r for r in result['reference_episodes']['baseline_unassisted'] if r['seed'] == row['seed'])
        lines.append('| %d | %s | %s | %+d | %s | %s |' % (
            row['seed'], row['success'], base['success'], int(row['success']) - int(base['success']),
            (row['residual'] or {}).get('applied_steps'), (row['residual'] or {}).get('max_abs_delta')))
    lines += ['', '## Limits', '', 'Head trained offline on expert-state visitation with an emulated exec4 queue, so a null '
              'result cannot separate "the behaviour is not learnable" from "offline supervision does not cover the '
              'student state distribution" (this is the registered confound, not a post-hoc story). Ten reused '
              'development states, one optimizer seed, one checkpoint: no confirmation, no novelty claim, and the '
              'assisted P03 arm remains a different category from a trained student.', '',
              'No further budget is authorised or consumed by this analysis.']
    atomic_write(staging / 'REPORT.md', '\n'.join(lines).encode())
    files = {p.name: file_hash(p) for p in sorted(staging.iterdir())}
    write_json(staging / 'RESULTS_MANIFEST.json', {'schema': 'cubeplace-p2-results-manifest-v1',
                                                   'protocol': plan['protocol'], 'files': files})
    staging.rename(output)
    return read_json(output / 'RESULTS_MANIFEST.json')
