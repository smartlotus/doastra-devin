"""Offline analytical closure for the corrected PushT pilot V3 (L1-PUSHT-V3-CLOSE).

Isolated from runtime code: this module reads receipts and recomputes statistics. It never imports an
experiment entrypoint, never constructs a model, never touches a device and cannot start, stop or
resume anything. `spatial.workflow.load_record` and `spatial.student_train.verify_checkpoint` are used
only as read-only verifiers.

Deliberate constraints, all of them demanded by the assignment:

* ``--run`` is **required**. Nothing is inferred from today's mutable `configs/`, so the analysis
  cannot quietly drift onto a different protocol after a source edit;
* every input identity comes from the run directory's own `FREEZE.json` and manifests, and each cell's
  recorded `protocol_digest` must equal it — a foreign or re-frozen cell is refused, not merged;
* an episode counts only after `load_record` re-derives its job hash, trace fingerprint and the
  geometry of distance and yaw from the trace itself, so `gate.json` stays an index;
* C and T must offer the **same eligible reset set** per seed and condition; a disagreement is
  reported as a pairing failure instead of being repaired by intersecting the arms;
* macro-averaged effects are the decision quantity. A pooled-over-rollouts contrast is also written,
  labelled, and never used to decide;
* an unavailable cost is `UNKNOWN`, which fails admissibility rather than being counted as zero.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import visual_shift_analysis as analysis  # noqa: E402
from research.generalization import visual_shift_v3 as v3  # noqa: E402

SCHEMA = 'l1-visual-shift-v3-final-analysis-v1'
CONTRACT_VERSION = 'student-contract-v3'
SHIFTED = list(analysis.SHIFTED)
HOME = 'home'
ALL_CONDITIONS = list(analysis.ALL)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


class AnalysisRefused(RuntimeError):
    """Raised for a structural failure that must stop the analysis rather than be averaged around."""


def prepare_output_dir(out: Path) -> Path:
    """Create the target directory, refusing to write into one that already holds artifacts."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise AnalysisRefused(f'{out} is populated; pass --out a versioned sibling and record why')
    out.mkdir(parents=True, exist_ok=True)
    return out


def resolve_run(run_argument):
    run = Path(run_argument)
    if not run.is_absolute():
        run = ROOT / run
    freeze_path = run / 'FREEZE.json'
    if not freeze_path.is_file():
        raise AnalysisRefused(f'{run} has no FREEZE.json; refusing to analyse an unfrozen directory')
    freeze = read_json(freeze_path)
    digest = freeze['protocol_digest']
    if run.name != f"l1_visual_shift_{digest[:12]}":
        raise AnalysisRefused(f'run directory {run.name} does not match the frozen digest {digest[:12]}')
    return run, freeze, digest


def verify_policies(run, jobs):
    """Six final-step checkpoints at the frozen update count, verified from their own receipts."""
    from spatial.student_train import verify_checkpoint
    rows, failures = [], []
    for job in jobs:
        job_run = ROOT / job['run']
        row = {'model_id': job['id'], 'arm': job['arm'], 'optimizer_seed': job['optimizer_seed'],
               'expected_updates': job['updates'], 'run': job['run'],
               'final_checkpoint': job['checkpoint']}
        terminal_path = job_run / 'terminal.json'
        if not terminal_path.is_file():
            row['status'] = 'NO_TERMINAL_RECEIPT'
            failures.append(f"{job['id']}: no terminal.json")
            rows.append(row)
            continue
        terminal = read_json(terminal_path)
        row.update(status=terminal.get('status'), updates=terminal.get('updates'),
                   validation_l1=terminal.get('validation_l1'),
                   elapsed_seconds=terminal.get('elapsed'),
                   contract_version=terminal.get('contract_version'),
                   terminal_checkpoint=terminal.get('checkpoint'),
                   terminal_last_checkpoint=terminal.get('last_checkpoint'))
        if terminal.get('status') != 'COMPLETE':
            failures.append(f"{job['id']}: status {terminal.get('status')}")
        if terminal.get('updates') != job['updates']:
            failures.append(f"{job['id']}: {terminal.get('updates')} updates != {job['updates']}")
        if terminal.get('contract_version') != CONTRACT_VERSION:
            failures.append(f"{job['id']}: contract {terminal.get('contract_version')!r}")
        # the scientific checkpoint must be the final step, not a validation-best pointer
        if Path(str(terminal.get('last_checkpoint') or '')).name != 'step_005000':
            failures.append(f"{job['id']}: last_checkpoint is not step_005000")
        checkpoint = ROOT / job['checkpoint']
        if not checkpoint.is_dir():
            failures.append(f"{job['id']}: checkpoint directory absent")
            rows.append(row)
            continue
        try:
            receipt = verify_checkpoint(checkpoint)
        except Exception as exc:                                    # noqa: BLE001
            failures.append(f"{job['id']}: checkpoint verification failed: {exc}")
            rows.append(row)
            continue
        row['checkpoint_step_verified'] = receipt['step']
        row['checkpoint_identity_verified'] = True
        row['model_sha256'] = receipt['files']['model.safetensors']
        row['preprocessor_sha256'] = receipt['files']['policy_preprocessor.json']
        row['postprocessor_sha256'] = receipt['files']['policy_postprocessor.json']
        row['checkpoint_files'] = sorted(receipt['files'])
        if receipt['step'] != job['updates']:
            failures.append(f"{job['id']}: checkpoint step {receipt['step']} != {job['updates']}")
        rows.append(row)
    return rows, failures


def verify_cells(run, cells, digest, base=None):
    """Re-derive every episode from disk and reconcile it against the cell gate.

    `base` defaults to the project root, which is what a real run's manifest paths are relative to.
    The labelled synthetic tests pass a temporary root so the same reconciliation code can be driven
    with fabricated fixtures instead of a second copy of the logic.
    """
    from spatial.core import digest as sha_of
    from spatial.workflow import load_record
    base = ROOT if base is None else Path(base)
    records, rows, failures = [], [], []
    for cell in cells:
        cell_run = base / cell['run']
        row = {'cell': cell['id'], 'arm': cell['arm'], 'condition': cell['condition'],
               'optimizer_seed': cell['optimizer_seed'], 'seed_pair': cell['seed_pair'],
               'expected': cell['count'], 'seed_base': cell['seed_base'],
               'seed_window': [cell['seed_base'], cell['seed_base'] + cell['count'] - 1],
               'checkpoint': cell['checkpoint']}
        gate_path, jobs_path = cell_run / 'gate.json', cell_run / 'jobs.json'
        if not gate_path.is_file() or not jobs_path.is_file():
            row['status'] = 'MISSING_CELL'
            failures.append(f"{cell['id']}: gate or jobs.json absent")
            rows.append(row)
            continue
        gate = read_json(gate_path)
        jobs = read_json(jobs_path)
        row['gate_verdict'] = gate.get('verdict')
        row['protocol_digest_matches_freeze'] = gate.get('protocol_digest') == digest
        if not row['protocol_digest_matches_freeze']:
            failures.append(f"{cell['id']}: gate digest {str(gate.get('protocol_digest'))[:12]} "
                            f"!= frozen {digest[:12]}")
        if gate.get('cell') != cell['id'] or gate.get('arm') != cell['arm'] \
                or gate.get('condition') != cell['condition']:
            failures.append(f"{cell['id']}: gate identity fields disagree with the manifest")
        if str(gate.get('checkpoint')) not in (str(base / cell['checkpoint']), cell['checkpoint']):
            failures.append(f"{cell['id']}: gate checkpoint differs from the manifest checkpoint")
        recomputed_jobs_hash = sha_of(jobs)
        row['jobs_hash_matches'] = recomputed_jobs_hash == gate.get('jobs_hash')
        if not row['jobs_hash_matches']:
            failures.append(f"{cell['id']}: recomputed jobs_hash differs from the gate")
        if len(jobs) != cell['count']:
            failures.append(f"{cell['id']}: jobs.json holds {len(jobs)} of {cell['count']} jobs")
        observed = valid = successes = initial = technical = 0
        eligible_seeds, reset_seeds = set(), set()
        for job in jobs:
            try:
                record = load_record(str(cell_run), job)
            except (OSError, ValueError, KeyError) as exc:
                failures.append(f"{cell['id']}:{job['seed']}: record rejected by the verifier ({exc})")
                row.setdefault('unverified_episodes', 0)
                row['unverified_episodes'] += 1
                continue
            observed += 1
            reset_seeds.add(int(job['seed']))
            is_valid = bool(record['valid'])
            valid += int(is_valid)
            initial += int(bool(record['initial_success']))
            if is_valid and bool(record['success']):
                successes += 1
            if not is_valid and not bool(record['initial_success']):
                technical += 1
            if is_valid:
                eligible_seeds.add(int(job['seed']))
            records.append({'condition': job['condition']['id'], 'arm': job['arm'],
                            'optimizer_seed': job['optimizer_seed'], 'seed_pair': job['seed_pair'],
                            'reset_seed': int(job['seed']), 'valid': is_valid,
                            'success': bool(record['success']),
                            'initial_success': bool(record['initial_success']),
                            'steps': record['steps'], 'wall_s': record['wall_s'],
                            'cell': cell['id'], 'checkpoint_hash': job['checkpoint_hash'],
                            'processor_hash': job['processor_hash'],
                            'postprocessor_hash': job['postprocessor_hash'],
                            'final_dxy': record['final_dxy'],
                            'final_yaw_error_deg': record['final_yaw_error_deg']})
        row.update(observed=observed, valid=valid, successes=successes,
                   initial_success_excluded=initial, technical_ineligible=technical,
                   attempted=resets_within_window(reset_seeds, cell))
        for field, mine, theirs in (('observed', observed, gate.get('observed')),
                                    ('valid', valid, gate.get('valid')),
                                    ('successes', successes, gate.get('successes'))):
            if mine != theirs:
                failures.append(f"{cell['id']}: recomputed {field} {mine} != gate {theirs}")
        if gate.get('errors') or gate.get('unexpected'):
            failures.append(f"{cell['id']}: gate reports {len(gate.get('errors') or [])} errors and "
                            f"{len(gate.get('unexpected') or [])} unexpected records")
        row['eligible_reset_seeds'] = ','.join(str(seed) for seed in sorted(eligible_seeds))
        rows.append(row)
    return records, rows, failures


def resets_within_window(seeds, cell):
    """Attempted resets that lie inside the cell's own reserved window."""
    low, high = cell['seed_base'], cell['seed_base'] + cell['count'] - 1
    return sum(1 for seed in seeds if low <= seed <= high)


def pairing_audit(records):
    """C and T must be evaluated on the same eligible resets per seed pair and condition.

    A disagreement is reported as a pairing failure. It is never repaired by intersecting the arms,
    because silently dropping the asymmetric resets would change the denominator that the frozen
    screens are defined on.
    """
    eligible, attempted = {}, {}
    for row in records:
        key = (row['arm'], row['optimizer_seed'], row['condition'])
        attempted.setdefault(key, set()).add(row['reset_seed'])
        if row['valid']:
            eligible.setdefault(key, set()).add(row['reset_seed'])
    summary, mismatch = [], 0
    for seed in sorted({row['optimizer_seed'] for row in records}):
        for condition in ALL_CONDITIONS:
            c_set = eligible.get(('C', seed, condition), set())
            t_set = eligible.get(('T', seed, condition), set())
            c_all = attempted.get(('C', seed, condition), set())
            t_all = attempted.get(('T', seed, condition), set())
            entry = {'optimizer_seed': seed, 'condition': condition,
                     'endpoint': 'home' if condition == HOME else 'shifted',
                     'c_attempted': len(c_all), 't_attempted': len(t_all),
                     'attempted_sets_equal': c_all == t_all,
                     'c_eligible': len(c_set), 't_eligible': len(t_set),
                     'eligible_sets_equal': c_set == t_set,
                     'c_only_eligible': len(c_set - t_set), 't_only_eligible': len(t_set - c_set),
                     'paired_eligible': len(c_set & t_set)}
            summary.append(entry)
            if not entry['eligible_sets_equal'] or not entry['attempted_sets_equal']:
                mismatch += 1
    return summary, mismatch


def pooled_contrast(records, conditions=None):
    """Pooled-across-rollouts rates, written only to show how different they are from macro.

    The default pools the **registered endpoint conditions**, because a pooled number is only a
    counterfactual for the macro quantity if it covers the same cells. Pooling the whole matrix, home
    included, answers a different question and is therefore returned separately under its own key
    rather than mixed into the endpoint contrast.
    """
    conditions = list(SHIFTED if conditions is None else conditions)

    def pool(rows, pooled_conditions):
        out = {}
        for arm in ('C', 'T'):
            arm_rows = [r for r in rows if r['arm'] == arm
                        and r['condition'] in pooled_conditions]
            valid = [r for r in arm_rows if r['valid']]
            out[arm] = {'attempted': len(arm_rows), 'eligible': len(valid),
                        'successes': sum(1 for r in valid if r['success']),
                        'pooled_rate': (sum(1 for r in valid if r['success']) / len(valid))
                        if valid else None}
        if out['C']['pooled_rate'] is not None and out['T']['pooled_rate'] is not None:
            out['pooled_minus_control'] = out['T']['pooled_rate'] - out['C']['pooled_rate']
        return out

    endpoint = pool(records, conditions)
    out = {'conditions_pooled': conditions, 'C': endpoint['C'], 'T': endpoint['T']}
    out['pooled_endpoint_minus_control'] = endpoint.get('pooled_minus_control')
    whole = pool(records, ALL_CONDITIONS)
    out['whole_matrix_including_home'] = {
        'conditions_pooled': ALL_CONDITIONS, 'C': whole['C'], 'T': whole['T'],
        'pooled_minus_control': whole.get('pooled_minus_control')}
    out['warning'] = ('pooled over rollout rows; NOT the decision quantity. Three optimizer seed '
                      'pairs are the only learning replications available here. The whole-matrix '
                      'figure includes the home cells and is not comparable with the macro endpoint')
    return out


def cost_accounting(run, cap_hours):
    from research.generalization import execution_control
    ledger = execution_control.campaign_hours(run)
    components = {}
    for key, name in (('training_seconds', 'training'), ('evaluation_seconds', 'evaluation')):
        components[name] = {'seconds': ledger[key], 'hours': round(ledger[key] / 3600.0, 6)}
    total = ledger['total_seconds']
    known = total > 0
    return {
        'schema': 'l1-v3-cost-accounting-v1',
        'ledger': ledger,
        'components': components,
        'total_hours': round(total / 3600.0, 6),
        'cap_hours': cap_hours,
        'within_cap': bool(total / 3600.0 <= cap_hours),
        'prefix_accounting': ledger['prefix_jobs_counted_inside_their_own_training_job'],
        'retry_attempt_records': ledger['technical_retry_attempt_records'],
        'counting_rules': ledger['counting_rules'],
        'components_status': {name: 'MEASURED' if value['seconds'] > 0 else 'UNKNOWN'
                              for name, value in components.items()},
        'admissible': bool(known and total / 3600.0 <= cap_hours),
        'unknown_policy': 'an absent or zero cost component is UNKNOWN and fails admissibility; it is '
                          'never treated as free',
    }


def macro_and_pooled(effects, seed_pairs):
    dG = [effects['dG'][seed] for seed in seed_pairs]
    dH = [effects['dH'][seed] for seed in seed_pairs]
    return {'mean_dG': sum(dG) / len(dG), 'mean_dH': sum(dH) / len(dH),
            'per_seed_dG': {str(s): effects['dG'][s] for s in seed_pairs},
            'per_seed_dH': {str(s): effects['dH'][s] for s in seed_pairs}}


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval='',
                                extrasaction='ignore')
        writer.writeheader()
        writer.writerows([{k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                           for k, v in row.items()} for row in rows])


def full_condition_table(records, seed_pairs):
    """Every seed x condition x arm cell, with denominator, so nothing is hidden by averaging."""
    rows = []
    for seed in seed_pairs:
        for condition in ALL_CONDITIONS:
            for arm in ('C', 'T'):
                subset = [r for r in records if r['optimizer_seed'] == seed
                          and r['condition'] == condition and r['arm'] == arm]
                valid = [r for r in subset if r['valid']]
                rows.append({'optimizer_seed': seed, 'condition': condition, 'arm': arm,
                             'endpoint': ('home' if condition == HOME else 'shifted'),
                             'attempted': len(subset), 'eligible': len(valid),
                             'successes': sum(1 for r in valid if r['success']),
                             'rate': (sum(1 for r in valid if r['success']) / len(valid)) if valid else None,
                             'rate_percent': (100.0 * sum(1 for r in valid if r['success']) / len(valid))
                             if valid else None,
                             'initial_success_excluded': sum(1 for r in subset if r['initial_success']),
                             'median_steps_eligible': (statistics.median([r['steps'] for r in valid])
                                                       if valid else None)})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True,
                        help='run directory holding FREEZE.json, e.g. '
                             'runs/l1_visual_shift_80de56e3de9b')
    parser.add_argument('--out', help='target report directory; must be absent or empty')
    parser.add_argument('--cap-hours', type=float, default=None,
                        help='override the campaign cap; by default it is taken from the frozen '
                             'authorization record for this run')
    args = parser.parse_args(argv)

    run, freeze, digest = resolve_run(args.run)
    jobs = read_json(run / 'manifests' / 'TRAINING_JOBS.json')
    cells = read_json(run / 'manifests' / 'EVALUATION_CELLS.json')
    if len(jobs) != freeze['training_jobs'] or len(cells) != freeze['evaluation_cells']:
        raise AnalysisRefused('manifest sizes disagree with FREEZE.json')
    seed_pairs = sorted({job['optimizer_seed'] for job in jobs})
    cap = args.cap_hours
    if cap is None:
        marker = ROOT / 'reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V3.json'
        cap = float(read_json(marker)['cap_hours']) if marker.is_file() else None
    if cap is None:
        raise AnalysisRefused('no campaign cap available; refusing to assume one')

    out = prepare_output_dir((ROOT / args.out).resolve() if args.out else (
        ROOT / 'reports/l1_visual_shift' / f'identity_{digest[:12]}' / 'final_analysis'))

    policies, policy_failures = verify_policies(run, jobs)
    records, cell_rows, cell_failures = verify_cells(run, cells, digest)
    pairing, pairing_mismatch = pairing_audit(records)
    completeness = {'models_complete': sum(1 for r in policies
                                           if r.get('status') == 'COMPLETE'
                                           and r.get('updates') == r.get('expected_updates')
                                           and r.get('checkpoint_step_verified') == r.get('expected_updates')),
                    'models_expected': len(jobs),
                    'cells_pass': sum(1 for r in cell_rows
                                      if r.get('gate_verdict') == 'PASS'
                                      and r.get('observed') == r.get('expected')
                                      and r.get('jobs_hash_matches')
                                      and r.get('protocol_digest_matches_freeze')),
                    'cells_expected': len(cells)}
    cost = cost_accounting(run, cap)
    if not cost['admissible']:
        # admissibility is a frozen screen input; failing it must yield the technical verdict
        budget_ok = False
    else:
        budget_ok = True

    discrepancies = policy_failures + cell_failures
    if pairing_mismatch:
        discrepancies.append(f'{pairing_mismatch} seed/condition cells have unequal C and T eligible '
                             'reset sets; pairing is not assumed')
    try:
        effects = analysis.paired_effects(records, seed_pairs)
    except ValueError as exc:
        raise AnalysisRefused(f'the frozen estimator refused: {exc}')
    checks = analysis.screens(effects, seed_pairs, completeness, budget_ok)
    intervals = {'G': analysis.mean_interval([effects['dG'][s] for s in seed_pairs]),
                 'H': analysis.mean_interval([effects['dH'][s] for s in seed_pairs])}
    decision = analysis.decide(checks, intervals, effects, seed_pairs)

    macro = macro_and_pooled(effects, seed_pairs)
    table = full_condition_table(records, seed_pairs)
    pooled = pooled_contrast(records)

    write_csv(out / 'CELL_COUNTS.csv', cell_rows)
    write_csv(out / 'POLICY_RECEIPTS.csv', policies)
    write_csv(out / 'FULL_CONDITION_TABLE.csv', table)
    write_csv(out / 'PAIRING_ELIGIBILITY.csv', pairing)
    analysis.write_effects_csv(out / 'PAIRED_EFFECTS.csv',
                               {'dG': {int(k): v for k, v in decision['per_seed_dG'].items()},
                                'dH': {int(k): v for k, v in decision['per_seed_dH'].items()},
                                'rates': decision['absolute_rates'],
                                'counts': decision['cell_counts']}, seed_pairs)
    (out / 'DECISION.json').write_text(json.dumps({
        'schema': SCHEMA, 'protocol': freeze['protocol'], 'protocol_digest': digest,
        'run': str(run.relative_to(ROOT)), 'generated': dt.datetime.now(dt.timezone.utc).isoformat(),
        'verdict': decision['verdict'], 'screen_results': decision['screen_results'],
        'screens_raw': {name: {'value': check['value'], 'pass': check['pass']}
                        for name, check in checks.items()},
        'frozen_thresholds': {'mean_dG_min': 0.05, 'positive_seed_pairs_min': 2, 'mean_dH_min': 0.0,
                             'min_valid_per_cell': 80, 'cap_hours': cap,
                             'provenance': 'imported from research/generalization/'
                                           'visual_shift_analysis.py; unchanged here'},
        'seed_pairs': seed_pairs, 'per_seed_dG': decision['per_seed_dG'],
        'per_seed_dH': decision['per_seed_dH'], 'macro': macro,
        'interval_G': decision['interval_G'], 'interval_H': decision['interval_H'],
        'absolute_rates': decision['absolute_rates'], 'cell_counts': decision['cell_counts'],
        'completeness': completeness, 'episodes_reverified': len(records),
        'cost': {k: cost[k] for k in ('total_hours', 'cap_hours', 'within_cap', 'admissible',
                                      'components', 'components_status', 'prefix_accounting',
                                      'retry_attempt_records', 'unknown_policy')},
        'pooled_for_contrast_only': pooled,
        'integrity_discrepancies': discrepancies,
        'structural_refusal': (['execution completeness and integrity acceptance are reported '
                                'separately'] if not discrepancies else discrepancies),
        'execution_completeness': completeness,
        'integrity_acceptance': 'PASS' if not discrepancies else 'DISCREPANCIES_RECORDED',
        'limits': decision['limits'],
        'scope': ['C is the control and T is training-time visual-shift augmentation',
                  'rates are macro-averaged over the four shifted conditions within a seed pair, then '
                  'over three seed pairs; never pooled across rollouts for a decision',
                  'the retired v1 run bba838ac665e and the failed earlier identity 554a84961a4d are '
                  'excluded from every number here',
                  'home gain is descriptive and cannot substitute for the registered shifted endpoint'],
    }, indent=2) + '\n', encoding='utf-8')
    recomputed_now = v3.source_hashes()
    (out / 'INPUT_MANIFEST.json').write_text(json.dumps({
        'schema': 'l1-v3-analysis-input-manifest-v1',
        'snapshot_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'run': str(run.relative_to(ROOT)), 'protocol_digest': digest,
        'freeze': {'path': str((run / 'FREEZE.json').relative_to(ROOT)),
                   'sha256': sha256_file(run / 'FREEZE.json'), 'content': freeze},
        'manifests': {f'manifests/{name}': {'sha256': sha256_file(run / 'manifests' / name)}
                      for name in ('TRAINING_JOBS.json', 'EVALUATION_CELLS.json', 'IDENTITY.json')},
        'state_json': {'sha256': sha256_file(run / 'state.json')} if (run / 'state.json').is_file()
        else {'present': False},
        'authorization': (lambda p: {'path': str(p.relative_to(ROOT)),
                                     'sha256': sha256_file(p),
                                     'content': {k: v for k, v in read_json(p).items()
                                                if k != 'conditions'}} if p.is_file() else {'present': False})(
            ROOT / 'reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V3.json'),
        'identity_reproduction': {
            'frozen_digest_from_freeze_json': digest,
            'digest_recomputed_at_analysis_time': v3.protocol_digest(v3.load_config(
                ROOT / 'configs/generalization/l1_visual_shift_v3.json')),
            'reproduces': v3.protocol_digest(v3.load_config(
                ROOT / 'configs/generalization/l1_visual_shift_v3.json')) == digest,
            'caveat': 'FREEZE.json does not store the bound source list, so this reproduction depends '
                      'on the repository as it stands now, not on the frozen record alone. It is a '
                      'recomputed-at-analysis-time value, labelled as such — the same provenance gap '
                      'recorded for the abandoned 554a identity',
        },
        'bound_sources_recomputed_at_analysis_time': recomputed_now,
        'retired_inputs_excluded': ['runs/l1_visual_shift_bba838ac665e (v1, P-RETIRE)',
                                    'runs/l1_visual_shift_554a84961a4d (failed first V3 identity)'],
        'analysis_code': {name: sha256_file(ROOT / name) for name in (
            'scripts/l1_visual_shift_v3_analysis.py',
            'research/generalization/visual_shift_analysis.py',
            'research/generalization/execution_control.py',
            'research/generalization/scoped_stats.py',
            'research/generalization/student_contract_v3.py',
            'src/spatial/workflow.py', 'src/spatial/student_train.py', 'src/spatial/core.py')},
        'per_cell_gate_hashes': {str(path.relative_to(ROOT)): sha256_file(path)
                                 for path in sorted(run.glob('eval_*/gate.json'))},
        'note': 'identities were read from the run directory, not from configs/ which can be edited '
                'after a run is frozen',
    }, indent=2) + '\n', encoding='utf-8')
    (out / 'COST_LEDGER.json').write_text(json.dumps(cost, indent=2) + '\n', encoding='utf-8')
    (out / 'POOLED_CONTRAST.json').write_text(json.dumps(pooled, indent=2) + '\n', encoding='utf-8')
    files = {path.name: sha256_file(path) for path in sorted(out.iterdir())
             if path.is_file() and path.name != 'OUTPUT_HASHES.json'}
    (out / 'OUTPUT_HASHES.json').write_text(json.dumps(
        {'schema': 'l1-v3-analysis-output-hashes-v1',
         'computed_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'files': files},
        indent=2) + '\n', encoding='utf-8')

    print(json.dumps({'verdict': decision['verdict'], 'out': str(out),
                      'completeness': completeness, 'episodes': len(records),
                      'macro_mean_dG': macro['mean_dG'], 'macro_mean_dH': macro['mean_dH'],
                      'pooled_endpoint_minus_control': pooled.get('pooled_endpoint_minus_control'),
                      'screens': {k: v['pass'] for k, v in checks.items()},
                      'discrepancies': len(discrepancies),
                      'pairing_mismatch': pairing_mismatch,
                      'cost_hours': cost['total_hours'], 'cap': cap}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
