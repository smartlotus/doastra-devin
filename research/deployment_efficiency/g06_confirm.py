"""G06 compact confirmation: the identity, the frozen sample size, the intervals.

The plan's Phase 6 requires a confirmation round that is *not* a development round:

* exactly **one** frozen candidate enters - no selection, so no selection bias;
* a **new** reset window, disjoint from every window already consumed;
* the sample size is frozen by a power calculation **before** the round runs, so
  nobody can look at 25 resets and then top up;
* condition-level success rates carry intervals, and the paired teacher comparison
  is on the same resets.

This module owns the parts that must exist before any GPU time is spent: the
identity, the power arithmetic, the interval arithmetic and the fail-closed
validator. ``validate_g06`` refuses a document whose sample size does not follow
from its own registered power inputs, whose candidate count is not one, whose
window is not fresh, or which registers any selection rule.

Its GPU evaluation step is intentionally not implemented here. It must not reuse
the G05 award/verdict semantics (the plan says so explicitly, and the existing
``g06_report.py`` describes the unrelated G04 DDIM round), and it can only be built
once a candidate exists. What is missing is named in ``PENDING_STEPS`` so the gap
is a recorded boundary rather than a surprise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

SCHEMA = 'g06-compact-confirmation-v1'
SIX_CONFIRMATION_ID = 'G06-COMPACT-CONFIRM-V1'
REQUIRED = frozenset({
    'schema', 'protocol_id', 'protocol_version', 'created_utc', 'task', 'objective',
    'candidate', 'information_contract', 'serving_contract', 'normalization', 'teacher',
    'student', 'power', 'evaluation', 'admission', 'prohibitions', 'seed_policy',
    'source_closure', 'notes',
})
CONDITIONS = ('home', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020')
#: The windows already consumed by earlier rounds. A confirmation round may not
#: touch any of them, and it may not touch the G05R/G05R2 windows either.
CONSUMED_WINDOWS = (
    ('RC0', 152000, 200), ('G03-P-EVAL-V2', 20261002, 50), ('G04-FEWSTEP', 20261101, 50),
    ('G05-F-development-resets', 20261201, 25),
    ('G05R-repair-development-resets', 20270101, 25),
    ('G05R2-aligned-development-resets', 20270201, 25),
)
G06_RESET_BASE = 20270301
PENDING_STEPS = (
    'the candidate pin: it can only be filled once Phase 3 or Phase 4 selects one model, '
    'and filling it early would be a selection made before the evidence',
    'the freeze step: the identity is built from a user-named candidate and the '
    'pre-registered effect size, so it is a decision, not a computation',
    'the GPU evaluation itself: it needs its own authorization bound to the G06 digest',
)


# --------------------------------------------------------------------- the round
def build_units(protocol, *, reset_seeds):
    """Two models (candidate + paired teacher) x five conditions x the powered resets."""
    from research.deployment_efficiency import execution
    candidate = protocol['candidate']['model_id']
    units = []
    for model_id, role in (('teacher_ddpm100', 'baseline'), (candidate, 'candidate')):
        for condition in protocol['evaluation']['conditions']:
            for seed in reset_seeds:
                units.append({
                    'model_id': model_id, 'role': role, 'condition': condition,
                    'reset_seed': int(seed),
                    'unit_id': execution.unit_id(protocol['protocol_id'], model_id,
                                                 condition, int(seed))})
    return units


def _rates(bodies, model_id, conditions):
    """Per-model success counts; no imputation, missing units stay missing."""
    per_condition = {condition: {'successes': 0, 'trials': 0} for condition in conditions}
    for body in bodies:
        if body.get('model_id') != model_id or body.get('kind') != 'quality':
            continue
        entry = per_condition[body['condition']]
        entry['trials'] += 1
        entry['successes'] += 1 if body.get('success') else 0
    for entry in per_condition.values():
        entry['rate'] = (entry['successes'] / entry['trials']) if entry['trials'] else None
        entry['interval'] = (wilson_interval(entry['successes'], entry['trials'])
                             if entry['trials'] else None)
    shifted = [condition for condition in conditions if condition != 'home']
    trials = [per_condition[condition]['rate'] for condition in shifted]
    known = [rate for rate in trials if rate is not None]
    home = per_condition['home']['rate']
    return {'per_condition': per_condition,
            'home_rate': home,
            'shifted_macro_rate': (sum(known) / len(known)) if known else None,
            'min_condition_rate': min(known) if known else None,
            'episodes': sum(entry['trials'] for entry in per_condition.values())}


def paired_comparison(bodies, candidate_id, conditions):
    """Candidate versus teacher on the same resets; ties are their own bucket."""
    outcomes = {}
    for body in bodies:
        if body.get('kind') != 'quality':
            continue
        key = (body['condition'], body['reset_seed'])
        outcomes.setdefault(key, {})[body['model_id']] = bool(body.get('success'))
    wins = losses = ties = 0
    paired = []
    for key, entry in sorted(outcomes.items()):
        if candidate_id not in entry or 'teacher_ddpm100' not in entry:
            continue
        candidate, teacher = entry[candidate_id], entry['teacher_ddpm100']
        if candidate == teacher:
            ties += 1
        elif candidate:
            wins += 1
        else:
            losses += 1
        paired.append({'condition': key[0], 'reset_seed': key[1],
                       'candidate': candidate, 'teacher': teacher})
    return {'wins': wins, 'losses': losses, 'ties': ties, 'pairs': len(paired),
            'detail': paired}


def confirm_report(protocol, digest, run, bodies, *, expected_units, source_drift):
    """The confirmation verdict: intervals, paired comparison, frozen gates."""
    from research.deployment_efficiency import g05_protocol as protocol_mod
    conditions = protocol['evaluation']['conditions']
    candidate_id = protocol['candidate']['model_id']
    seen = {}
    for body in bodies:
        if body.get('kind') == 'quality':
            seen[(body['model_id'], body['condition'], body['reset_seed'])] = body
    missing = [unit['unit_id'] for unit in expected_units
               if (unit['model_id'], unit['condition'], unit['reset_seed']) not in seen]
    candidate = _rates(bodies, candidate_id, conditions)
    teacher = _rates(bodies, 'teacher_ddpm100', conditions)
    paired = paired_comparison(bodies, candidate_id, conditions)
    gates = protocol['admission']['gates']
    quality = gates['quality']
    checks = {
        'coverage_complete': not missing,
        'source_hashes_valid': not source_drift,
        'home_min': (None if candidate['home_rate'] is None
                     else candidate['home_rate'] >= quality['home_min']),
        'shifted_macro_min': (None if candidate['shifted_macro_rate'] is None
                              else candidate['shifted_macro_rate']
                              >= quality['shifted_macro_min']),
        'min_condition_min': (None if candidate['min_condition_rate'] is None
                              else candidate['min_condition_rate']
                              >= quality['min_condition_min']),
    }
    for key, limit in (('teacher_home_loss_max_pp', 'home'),
                       ('teacher_shifted_macro_loss_max_pp', 'shifted')):
        candidate_rate = (candidate['home_rate'] if limit == 'home'
                          else candidate['shifted_macro_rate'])
        teacher_rate = (teacher['home_rate'] if limit == 'home'
                        else teacher['shifted_macro_rate'])
        checks[key] = (None if candidate_rate is None or teacher_rate is None
                       else (teacher_rate - candidate_rate) * 100.0 <= quality[key])
    if not checks['coverage_complete']:
        verdict = 'G06_CONFIRM_BLOCKED'
    elif not checks['source_hashes_valid']:
        verdict = 'G06_CONFIRM_BLOCKED'
    elif all(value is True for value in checks.values()):
        verdict = 'G06_CONFIRM_PASS'
    else:
        verdict = 'G06_CONFIRM_MISS'
    return {
        'schema': 'g06-compact-confirmation-report-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'protocol_id': protocol['protocol_id'],
        'protocol_digest': digest,
        'run': str(run),
        'candidate': protocol['candidate'],
        'power': protocol['power'],
        'window': protocol['evaluation']['reset_window'],
        'candidate_rates': candidate,
        'teacher_rates': teacher,
        'paired': paired,
        'gates': gates,
        'checks': checks,
        'verdict': verdict,
        'missing_units': missing,
        'coverage': {'expected': len(expected_units), 'committed': len(seen),
                     'missing': len(missing)},
        'source_drift': source_drift,
        'round_character': {
            'candidates_registered': 1,
            'model_selection': 'none: the candidate was frozen before the round, so there '
                               'is nothing to select among',
            'interval_method': 'wilson',
            'paired_baseline': 'teacher_ddpm100 on the same resets',
            'is_confirmation': True,
            'not_a_development_round': 'the window is fresh and the sample size was frozen '
                                       'by the power calculation before the round',
        },
    }


def evaluate(protocol, digest, run, *, device='cuda', dry_run=False):
    """Run the confirmation round (GPU), or print the frozen plan (CPU)."""
    from research.deployment_efficiency import execution
    from research.deployment_efficiency.g05_contract import NormalizationContract
    run = Path(run)
    if dry_run:
        return {'dry_run': True, 'protocol_id': protocol['protocol_id'],
                'digest': digest, 'run': str(run),
                'candidate': protocol['candidate'],
                'units_per_model': len(protocol['evaluation']['conditions'])
                                   * protocol['power']['units_per_condition'],
                'episodes': 2 * len(protocol['evaluation']['conditions'])
                            * protocol['power']['units_per_condition'],
                'window': protocol['evaluation']['reset_window'],
                'would_need': {
                    'authorization': str(run / 'authorization.json'),
                    'authorized_actions': ['evaluate-compact-student'],
                    'protocol_digest': digest},
                'writes_nothing': True}
    from research.deployment_efficiency.g05_eval import (_condition_rows,
                                                         _materialize_resets,
                                                         TeacherRollout,
                                                         StudentRollout)
    from spatial.backend import RealBackend
    auth_path = run / 'authorization.json'
    if not auth_path.is_file():
        raise SystemExit(f'refused: no authorization at {auth_path}')
    auth = json.loads(auth_path.read_text(encoding='utf-8-sig'))
    cap = execution.check_authorization(auth, action='evaluate-compact-student',
                                        protocol_digest=digest, run_root=run)
    budget = execution.Budget(run, cap)
    contract = NormalizationContract.from_protocol(protocol)
    backend = None
    try:
        backend = RealBackend(device)
        reset_payload = _materialize_resets(backend, protocol, run)
        seeds = [item['seed'] for item in reset_payload['resets']]
        units = build_units(protocol, reset_seeds=seeds)
        rows = _condition_rows()
        executors, current = {}, None
        for unit in units:
            if execution.valid_receipt(run, unit['unit_id']) is not None:
                continue
            if unit['model_id'] != current:
                if unit['role'] == 'baseline':
                    executors[unit['model_id']] = TeacherRollout(backend, rows)
                else:
                    executors[unit['model_id']] = StudentRollout(
                        backend, protocol, contract, protocol['candidate']['checkpoint'])
                current = unit['model_id']
            started = time.monotonic()
            outcome = executors[unit['model_id']].episode(unit)
            outcome.pop('latency_ms_p50', None)
            outcome.pop('latency_ms_p95', None)
            budget.charge(f"episode:{unit['model_id']}", time.monotonic() - started)
            execution.commit_receipt(run, unit['unit_id'],
                                     {'kind': 'quality',
                                      'protocol_id': protocol['protocol_id'],
                                      'executor': 'real_mujoco_pusht',
                                      'round': 'g06-confirmation', **unit, **outcome})
            done = sum(1 for item in units
                       if execution.valid_receipt(run, item['unit_id']) is not None)
            Path(run / 'heartbeat.json').write_text(json.dumps(
                {'status': 'RUNNING', 'completed': done, 'expected': len(units),
                 'model': unit['model_id'], 'condition': unit['condition'],
                 'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},
                indent=2), encoding='utf-8')
            print(f"g06 {done}/{len(units)} {unit['model_id']} {unit['condition']} "
                  f"seed={unit['reset_seed']} success={outcome['success']}", flush=True)
        return write_confirmation(protocol, digest, run, units)
    finally:
        if backend is not None:
            backend.close()


def write_confirmation(protocol, digest, run, units):
    from research.deployment_efficiency import analysis
    from research.deployment_efficiency import g05_protocol as protocol_mod
    run = Path(run)
    valid, _corrupt = analysis.collect_receipts(run)
    bodies = [body for body in valid.values() if body.get('kind') == 'quality']
    drift = protocol_mod.check_source_closure(protocol['source_closure'])
    report = confirm_report(protocol, digest, run, bodies, expected_units=units,
                            source_drift=drift)
    (run / 'G06_CONFIRM_REPORT.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'verdict': report['verdict'], 'coverage': report['coverage'],
                      'candidate_home': report['candidate_rates']['home_rate'],
                      'candidate_shifted_macro':
                          report['candidate_rates']['shifted_macro_rate'],
                      'paired': {key: report['paired'][key]
                                 for key in ('wins', 'losses', 'ties', 'pairs')},
                      'report': str(run / 'G06_CONFIRM_REPORT.json')},
                     indent=2, ensure_ascii=False))
    return report


def freeze(*, candidate_run, model_id, label, baseline_rate, effect_pp, out,
           alpha=0.05, power=0.80, created_utc=None):
    """Write the frozen G06 identity for a user-named candidate."""
    pin = candidate_pin(model_id=model_id, run=candidate_run, label=label)
    doc = build_g06_protocol(created_utc=created_utc
                             or time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                             candidate=pin, baseline_rate=baseline_rate,
                             effect_pp=effect_pp, alpha=alpha, power=power)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return doc, out


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False)
                          .encode('utf-8')).hexdigest()


def power_units(effect_pp, baseline_rate, *, alpha=0.05, power=0.80):
    """Resets per condition needed to detect an absolute improvement.

    Two-proportion comparison at ``alpha`` (two sided) with the requested ``power``,
    unpooled variance, rounded up. Deterministic and dependency-free: the normal
    quantiles come from the standard library.
    """
    if not 0 < baseline_rate < 1:
        raise ValueError('baseline_rate must be inside (0, 1)')
    if not 0 < effect_pp < 100:
        raise ValueError('effect_pp must be inside (0, 100) percentage points')
    target = baseline_rate + effect_pp / 100.0
    if not 0 < target < 1:
        raise ValueError('baseline plus effect must stay inside (0, 1)')
    normal = statistics.NormalDist()
    z_alpha = normal.inv_cdf(1 - alpha / 2)
    z_power = normal.inv_cdf(power)
    p1, p2 = baseline_rate, target
    variance = p1 * (1 - p1) + p2 * (1 - p2)
    return int(math.ceil((z_alpha + z_power) ** 2 * variance / (p1 - p2) ** 2))


def wilson_interval(successes, trials, *, confidence=0.95):
    """The Wilson score interval: honest for small counts and rates near 0 or 1."""
    if trials <= 0:
        raise ValueError('trials must be positive')
    if not 0 <= successes <= trials:
        raise ValueError('successes must be within trials')
    normal = statistics.NormalDist()
    z = normal.inv_cdf(1 - (1 - confidence) / 2)
    phat = successes / trials
    denominator = 1 + z ** 2 / trials
    centre = (phat + z ** 2 / (2 * trials)) / denominator
    half = (z * math.sqrt(phat * (1 - phat) / trials + z ** 2 / (4 * trials ** 2))
            / denominator)
    return {'point': phat, 'low': max(0.0, centre - half), 'high': min(1.0, centre + half),
            'confidence': confidence, 'method': 'wilson'}


def candidate_pin(*, model_id, run, label):
    """Pin a training run the way the amendment mechanism pins the G05 arms."""
    run = Path(run)
    result_path = run / 'RESULT.json'
    if not result_path.is_file():
        raise SystemExit(f'no RESULT.json under {run}')
    result = json.loads(result_path.read_text(encoding='utf-8-sig'))
    checkpoint = (result.get('best') or {}).get('checkpoint')
    if not checkpoint:
        raise SystemExit(f'{run}: RESULT.json carries no selected checkpoint')
    return {'model_id': model_id, 'run': str(run), 'label': label,
            'result_sha256': sha256_file(result_path),
            'identity_hash': result.get('identity_hash'),
            'checkpoint': checkpoint,
            'updates': int(result.get('updates') or 0),
            'status': result.get('status')}


def build_g06_protocol(*, created_utc, candidate, baseline_rate, effect_pp,
                       alpha=0.05, power=0.80, env_reset_base=G06_RESET_BASE,
                       protocol_version=1):
    """Construct the single-candidate confirmation identity with a frozen N."""
    from research.deployment_efficiency import g05_protocol as protocol_mod
    repair = protocol_mod.load_protocol(
        ROOT / 'reports/deployment_direction_20261004/G05R_PROTOCOL.json')
    units = power_units(effect_pp, baseline_rate, alpha=alpha, power=power)
    doc = {
        'schema': SCHEMA,
        'protocol_id': SIX_CONFIRMATION_ID,
        'protocol_version': protocol_version,
        'created_utc': created_utc,
        'task': repair['task'],
        'objective': {
            'mode': 'CONFIRMATION',
            'question': 'does the single frozen candidate, measured on a window never '
                        'used before, reproduce its development quality',
            'candidates_registered': 1,
            'selection_rule': 'none: one candidate is frozen before the round',
            'model_selection_forbidden': True,
        },
        'candidate': candidate,
        'information_contract': repair['information_contract'],
        'serving_contract': repair['serving_contract'],
        'normalization': repair['normalization'],
        'teacher': repair['teacher'],
        'student': repair['student'],
        'power': {
            'baseline_rate': baseline_rate,
            'effect_pp': effect_pp,
            'alpha': alpha,
            'power': power,
            'units_per_condition': units,
            'formula': 'two-proportion normal approximation, unpooled variance, two sided, '
                       'rounded up: n = ceil((z_(1-alpha/2) + z_power)^2 * '
                       '(p1(1-p1) + p2(1-p2)) / (p1-p2)^2)',
            'frozen_before': 'the confirmation round runs',
            'may_not_be_revised_after_results': True,
        },
        'evaluation': {
            'conditions': list(CONDITIONS),
            'attempts': 'one_attempt_per_reset_per_model',
            #: Mirrors the G05 field name so the shared reset materializer can be reused
            #: instead of a second implementation of the same fresh-window rule.
            'shared_base_resets': units,
            'reset_window': {'env_reset_base': int(env_reset_base),
                             'count': units,
                             'rule': 'fresh registered collision-free non-degenerate base '
                                     'resets, disjoint from every window already consumed'},
            'intervals': {'method': 'wilson', 'confidence': 0.95,
                          'level': 'per condition, and macro over conditions'},
            'paired_teacher': 'the teacher is measured on the same resets; the paired '
                              'comparison is reported, not assumed',
            'missing_units': 'reported as missing; never imputed and never dropped',
        },
        'admission': {
            'execution_enabled': False,
            'gates': repair['admission']['gates'],
            'verdicts': ['G06_CONFIRM_PASS', 'G06_CONFIRM_MISS', 'G06_CONFIRM_BLOCKED'],
            'note': 'the gates are the frozen G05 numbers, unchanged; a confirmation '
                    'round may not relax the bar it is confirming',
        },
        'prohibitions': {
            'no_model_selection': True,
            'no_second_candidate': True,
            'no_sample_size_change_after_results': True,
            'no_reset_reuse': True,
            'no_gate_relaxation': True,
            'no_hot_edit_during_run': True,
        },
        'seed_policy': {
            'used_env_reset_bases': [
                {'name': name, 'window': list(range(base, base + count))}
                for name, base, count in CONSUMED_WINDOWS],
            'note': 'the confirmation window must be disjoint from every entry above',
        },
        'source_closure': protocol_mod.source_closure(),
        'notes': [
            'built from the G05R repair identity: same task, teacher pins, normalization, '
            'serving contract and gates; what changes is the round family',
            'one candidate, one window, one frozen sample size; nothing here can be '
            'adjusted after a result exists',
            *PENDING_STEPS,
        ],
    }
    validate_g06(doc)
    return doc


def validate_g06(doc):
    """Fail closed on anything that would make the confirmation unfalsifiable."""
    if not isinstance(doc, dict):
        raise ValueError('the G06 document must be a JSON object')
    if doc.get('schema') != SCHEMA:
        raise ValueError(f'unexpected schema {doc.get("schema")!r}')
    unknown = sorted(set(doc) - REQUIRED)
    if unknown:
        raise ValueError(f'unknown G06 fields: {unknown}')
    missing = sorted(REQUIRED - set(doc))
    if missing:
        raise ValueError(f'missing G06 fields: {missing}')
    if doc['protocol_id'] != SIX_CONFIRMATION_ID:
        raise ValueError('the confirmation identity is fixed')
    objective = doc['objective']
    if objective.get('model_selection_forbidden') is not True or \
            objective.get('selection_rule') != 'none: one candidate is frozen before the round':
        raise ValueError('a confirmation round registers no selection rule')
    candidate = doc['candidate']
    for key in ('model_id', 'run', 'result_sha256', 'identity_hash', 'label', 'checkpoint'):
        if not candidate.get(key):
            raise ValueError(f'candidate.{key} is required: one frozen candidate is the '
                             'whole point of this round')
    if candidate.get('label') not in ('FROZEN_DEVELOPMENT_CANDIDATE', 'FROZEN_BC_CANDIDATE',
                                      'FROZEN_ALIGNED_KD_CANDIDATE'):
        raise ValueError(f"unregistered candidate label {candidate.get('label')!r}")
    power = doc['power']
    units = power_units(power['effect_pp'], power['baseline_rate'], alpha=power['alpha'],
                        power=power['power'])
    if power.get('units_per_condition') != units:
        raise ValueError(f'the registered sample size {power.get("units_per_condition")} '
                         f'does not follow from the registered power inputs ({units}); the '
                         'sample size may not be chosen independently of its derivation')
    if power.get('frozen_before') != 'the confirmation round runs' or \
            power.get('may_not_be_revised_after_results') is not True:
        raise ValueError('the sample size must be registered as frozen before the round')
    resets = doc['evaluation'].get('reset_window') or {}
    if resets.get('count') != units:
        raise ValueError('the reset window must be exactly the powered sample size')
    if doc['evaluation'].get('shared_base_resets') != units:
        raise ValueError('the shared reset count must equal the powered sample size; the '
                         'two fields may not disagree')
    base = resets.get('env_reset_base')
    if not isinstance(base, int):
        raise ValueError('the reset base must be an integer')
    window = set(range(base, base + resets['count']))
    for name, other_base, count in CONSUMED_WINDOWS:
        if window & set(range(other_base, other_base + count)):
            raise ValueError(f'the confirmation window overlaps {name!r}; a confirmation '
                             'round may not reuse a consumed window')
    if set(doc['evaluation']['conditions']) != set(CONDITIONS):
        raise ValueError('the confirmation conditions are the five registered cells')
    if doc['evaluation'].get('intervals', {}).get('method') != 'wilson':
        raise ValueError('the registered interval method is Wilson')
    rules = doc['prohibitions']
    for key in ('no_model_selection', 'no_second_candidate',
                'no_sample_size_change_after_results', 'no_reset_reuse',
                'no_gate_relaxation'):
        if rules.get(key) is not True:
            raise ValueError(f'prohibitions.{key} must be true')
    if doc['admission'].get('execution_enabled') is not False:
        raise ValueError('this document never self-authorizes')
    gates = doc['admission']['gates']
    quality = gates.get('quality') or {}
    frozen_quality = {'home_min': 0.75, 'shifted_macro_min': 0.65, 'min_condition_min': 0.50}
    for key, value in frozen_quality.items():
        if quality.get(key) != value:
            raise ValueError(f'the confirmation gate {key} must stay at the frozen '
                             f'{value}; a confirmation round may not relax the bar it '
                             'is confirming')
    size = gates.get('size') or {}
    frozen_size = {'parameter_count_max': 60_000_000, 'weights_bytes_max': 256 * 1024 * 1024,
                   'latency_p95_ms_max': 50.0, 'peak_vram_bytes_max': 1024 ** 3}
    for key, value in frozen_size.items():
        if size.get(key) != value:
            raise ValueError(f'the confirmation size gate {key} must stay at the frozen '
                             f'{value}')
    if gates.get('integrity', {}).get('require_source_closure_clean') is not True:
        raise ValueError('hash drift must still fail closed in a confirmation round')
    if not doc.get('notes'):
        raise ValueError('the G06 document must record what is still pending')
    return doc


DEFAULT_PROTOCOL = ROOT / 'reports/deployment_direction_20261004/G06_PROTOCOL.json'


def run_root_for(digest, root=ROOT):
    return Path(root) / f'runs/g06_confirm_{digest[:12]}'


def main(argv=None):
    from research.deployment_efficiency import g05_protocol as protocol_mod
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    power_cli = sub.add_parser('power', help='the frozen sample size and its cost')
    power_cli.add_argument('--baseline', type=float, required=True,
                       help='teacher/baseline success rate, e.g. 0.62')
    power_cli.add_argument('--effect-pp', type=float, required=True,
                       help='absolute improvement to detect, in percentage points')
    power_cli.add_argument('--alpha', type=float, default=0.05)
    power_cli.add_argument('--power', type=float, default=0.80)
    power_cli.add_argument('--successes', type=int, default=None,
                       help='optional: also show a Wilson interval for this count')
    freeze_cli = sub.add_parser('freeze',
                            help='write the G06 identity for a user-named candidate')
    freeze_cli.add_argument('--candidate-run', required=True,
                        help='the training run directory of the single candidate')
    freeze_cli.add_argument('--model-id', required=True)
    freeze_cli.add_argument('--label', default='FROZEN_DEVELOPMENT_CANDIDATE')
    freeze_cli.add_argument('--baseline', type=float, required=True)
    freeze_cli.add_argument('--effect-pp', type=float, required=True)
    freeze_cli.add_argument('--alpha', type=float, default=0.05)
    freeze_cli.add_argument('--power', type=float, default=0.80)
    freeze_cli.add_argument('--out', default=str(DEFAULT_PROTOCOL))
    evaluate_cli = sub.add_parser('evaluate', help='run the confirmation round (GPU)')
    evaluate_cli.add_argument('--protocol', default=str(DEFAULT_PROTOCOL))
    evaluate_cli.add_argument('--run', default=None)
    evaluate_cli.add_argument('--device', default='cuda')
    evaluate_cli.add_argument('--dry-run', action='store_true',
                          help='print the frozen plan and the authorization it needs')
    args = parser.parse_args(argv)

    if args.command == 'power':
        units = power_units(args.effect_pp, args.baseline, alpha=args.alpha,
                            power=args.power)
        out = {'units_per_condition': units,
               'episodes_per_model': units * len(CONDITIONS),
               'episodes_both_models': 2 * units * len(CONDITIONS),
               'planned_gpu_hours_estimate': round(
                   units * len(CONDITIONS) * (120 + 15.4) / 3600.0, 2),
               'formula': 'research/deployment_efficiency/g06_confirm.py::power_units'}
        if args.successes is not None:
            out['wilson'] = wilson_interval(args.successes, units)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.command == 'freeze':
        doc, out = freeze(candidate_run=args.candidate_run, model_id=args.model_id,
                          label=args.label, baseline_rate=args.baseline,
                          effect_pp=args.effect_pp, alpha=args.alpha, power=args.power,
                          out=args.out)
        digest_value = digest(doc)
        print(json.dumps({'protocol': str(out), 'digest': digest_value,
                          'candidate': doc['candidate'],
                          'units_per_condition': doc['power']['units_per_condition'],
                          'window': doc['evaluation']['reset_window'],
                          'run_dir': str(run_root_for(digest_value))},
                         indent=2, ensure_ascii=False))
        return 0

    protocol_path = Path(args.protocol)
    if not protocol_path.is_file():
        raise SystemExit(f'refused: no frozen G06 identity at {protocol_path}; the '
                         'confirmation round may not start from an unfrozen plan')
    protocol = json.loads(protocol_path.read_text(encoding='utf-8-sig'))
    validate_g06(protocol)
    digest_value = digest(protocol)
    run = Path(args.run) if args.run else run_root_for(digest_value)
    result = evaluate(protocol, digest_value, run, device=args.device,
                      dry_run=args.dry_run)
    if args.dry_run:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    return 0 if result['verdict'] != 'G06_CONFIRM_BLOCKED' else 5


if __name__ == '__main__':
    raise SystemExit(main())
