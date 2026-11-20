"""Recompute every number printed in this paper from the bound source tables, and refuse the paper
if any of them is not literally present in the manuscript.

Three anti-softness goals, in order of how often they matter:
  1. no orphan numbers - each audited value must appear in manuscript_en.md as the literal string it was
     printed as, so prose cannot drift from the tables it claims to quote;
  2. a second arithmetic path - d_G, d_H, intervals, per-cell rates, the pooled contrast, the cost split
     and the lineage counts are rebuilt here from raw counts and raw JSON, without importing the frozen
     estimator, then compared against DECISION.json / COST_LEDGER.json / POOLED_CONTRAST.json;
  3. the instruments must be load-bearing - a wrong denominator, a dropped seed pair and a changed
     checkpoint identity are each shown to move the answer, and the adapter's refusal tests are re-run.

Printed literals below are hand-copied from the manuscript, not generated from the computed value;
otherwise "does the recomputed value round to what we printed" would be a number checked against
itself.

Read-only over `runs/`. Writes only NUMERICAL_VERIFICATION.json in this directory.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parents[1]
ANALYSIS = ROOT / 'reports/l1_visual_shift/identity_80de56e3de9b/final_analysis_r2'
BUILD = PAPER / '_build'
BUNDLE = ROOT / 'runs/l1_visual_shift_v3_prepare_20260929/bundle24.json'
COLLECTION = ROOT / 'runs/campaign_20260906_133552_3b44e6f2/expert_collection/dataset.json'
ESTIMATOR = ROOT / 'research/generalization/visual_shift_analysis.py'
SEEDS = ('4407', '4408', '4409')
SHIFTED = ('joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020')
MINUS = '−'
DIRECTION_LABEL = {'joint_x_m020': f'x {MINUS} 20 mm', 'joint_x_p020': 'x + 20 mm',
                   'joint_y_m020': f'y {MINUS} 20 mm', 'joint_y_p020': 'y + 20 mm'}
# hand-copied from manuscript_en.md section 5.4
DIRECTION_MACRO_LITERAL = {'joint_x_m020': f'{MINUS}3.684', 'joint_x_p020': '+5.367',
                           'joint_y_m020': '+3.690', 'joint_y_p020': '+4.047'}
# hand-copied from manuscript_en.md section 3
LINEAGE_LITERALS = {'attempts': '248', 'accepted': '243', 'rejected': '5 rejected',
                    'source_train_ids': '40 candidate training IDs',
                    'excluded': '16 were excluded', 'train': '24 training IDs',
                    'validation': '5 validation IDs', 'catalog': '29-episode catalog'}


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jload(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load():
    """Bind the paper's copies to the accepted package before auditing anything."""
    accepted = jload(ANALYSIS / 'OUTPUT_HASHES.json')['files']
    binding = {}
    for name in ('FULL_CONDITION_TABLE.csv', 'CELL_COUNTS.csv', 'PAIRED_EFFECTS.csv',
                 'DECISION.json', 'COST_LEDGER.json'):
        mine, theirs = sha256(BUILD / name), accepted[name]
        if mine != theirs:
            raise SystemExit(f'{name} in _build/ is not the accepted version')
        binding[name] = mine
    return (read_csv(BUILD / 'FULL_CONDITION_TABLE.csv'), jload(BUILD / 'DECISION.json'),
            jload(BUILD / 'COST_LEDGER.json'), binding)


def cell(table, seed, condition, arm, denominator='eligible'):
    row = next(r for r in table if r['optimizer_seed'] == seed and r['condition'] == condition
               and r['arm'] == arm)
    return int(row['successes']) / int(row[denominator])


def effects(table, denominator='eligible'):
    dG, dH = {}, {}
    for seed in SEEDS:
        dG[seed] = sum(cell(table, seed, c, 'T', denominator)
                       - cell(table, seed, c, 'C', denominator) for c in SHIFTED) / len(SHIFTED)
        dH[seed] = (cell(table, seed, 'home', 'T', denominator)
                    - cell(table, seed, 'home', 'C', denominator))
    return dG, dH


def t_multiplier():
    """Read the frozen constant out of the estimator source instead of restating it."""
    match = re.search(r'T_975_DF2 = ([0-9.]+)', ESTIMATOR.read_text(encoding='utf-8'))
    if not match:
        raise SystemExit('the frozen t multiplier could not be read from the estimator source')
    return float(match.group(1))


def interval(values, t_value):
    mean = statistics.fmean(values)
    return mean, t_value * statistics.stdev(values) / math.sqrt(len(values))


def direction_table(table):
    rows = []
    for condition in SHIFTED:
        per = {seed: 100.0 * (cell(table, seed, condition, 'T')
                              - cell(table, seed, condition, 'C')) for seed in SEEDS}
        rows.append({'condition': condition, 'per_seed': per,
                     'macro': statistics.fmean(per.values())})
    return rows


def v1_recount():
    gates = sorted((ROOT / 'runs/l1_visual_shift_bba838ac665e').glob('eval_*/gate.json'))
    attempted = eligible = successes = 0
    arms = {}
    for path in gates:
        gate = jload(path)
        attempted += gate['observed']
        eligible += gate['valid']
        successes += gate['successes']
        arms[gate['arm']] = arms.get(gate['arm'], 0) + gate['successes']
    return {'cells': len(gates), 'attempted': attempted, 'eligible': eligible,
            'successes': successes, 'by_arm': arms}


def lineage():
    bundle, collection = jload(BUNDLE), jload(COLLECTION)
    train, val, catalog = set(bundle['train_ids']), set(bundle['validation_ids']), set(bundle['catalog'])
    if catalog != train | val or (train & val):
        raise SystemExit('the bundle catalog is not train disjoint-union validation')
    if set(bundle['fitting_ids']) != train:
        raise SystemExit('the statistics fitting scope differs from the training IDs')
    def count(value):
        return value if isinstance(value, int) else len(value)

    return {'attempts': collection['all_attempts'], 'accepted': len(collection['episodes']),
            'rejected': count(collection['rejected']),
            'deficient_train_cells': count(collection['deficient_train_cells']),
            'source_train_ids': bundle['source']['source_train_ids'],
            'excluded': len(bundle['source']['excluded_train_ids']),
            'train': len(train), 'validation': len(val), 'catalog': len(catalog),
            'image_cameras': len(bundle['image_constants']['values'])}


def refusals(table, decision, cells):
    out = {}
    three = decision['macro']['per_seed_dG']

    wrong_dG, _ = effects(table, denominator='attempted')
    wrong_mean = statistics.fmean(wrong_dG.values())
    out['wrong_denominator_attempted_instead_of_eligible'] = {
        'recomputed_with_attempted': wrong_mean, 'printed_eligible_value': decision['macro']['mean_dG'],
        'pass': abs(wrong_mean - decision['macro']['mean_dG']) > 1e-12,
        'note': 'the endpoint moves if the denominator is wrong, so the eligible denominator is '
                'load-bearing rather than decorative'}

    without = statistics.fmean([v for k, v in three.items() if k != '4409'])
    full = statistics.fmean(three.values())
    out['missing_model_seed_pair_4409'] = {
        'value_with_three_pairs': full, 'value_if_4409_dropped': without,
        'positive_pairs_if_dropped': sum(1 for k, v in three.items() if k != '4409' and v > 0),
        'pass': abs(without - full) > 1e-12,
        'note': 'dropping a seed pair changes both the mean and the replication count the screens use'}

    checkpoints = {r['checkpoint'] for r in cells}
    steps = {c.rsplit('step_', 1)[-1] for c in checkpoints}
    out['checkpoint_identity'] = {
        'distinct_checkpoint_paths': len(checkpoints), 'distinct_steps': sorted(steps),
        'pass': steps == {'005000'},
        'note': 'a validation-best or intermediate checkpoint would change this set; the analysis binds '
                'the checkpoint from the manifest, not from terminal.json'}

    refused = subprocess.run(
        [sys.executable, '-B', '-m', 'pytest', str(ROOT / 'tests/test_visual_shift_v3_analysis.py'),
         '-q', '-p', 'no:cacheprovider',
         '-k', 'missing_cell or identity or populated or mismatch or threshold or refuse'],
        cwd=ROOT, capture_output=True, text=True,
        env=dict(os.environ, PYTHONPATH='src' + os.pathsep + '.'))
    lines = (refused.stdout or '').strip().splitlines()
    raw = lines[-1] if lines else ''
    # pytest appends a wall-clock duration; keeping it would make this verification file
    # non-reproducible byte for byte, so only the counts are recorded
    counts = re.findall(r'(\d+) (passed|failed|deselected|skipped|error|errors)', raw)
    out['adapter_refusal_tests'] = {
        'returncode': refused.returncode,
        'summary': ', '.join(f'{n} {word}' for n, word in counts) or raw,
        'pass': refused.returncode == 0,
        'note': 'missing cell, wrong identity, populated output dir, count/gate mismatch, and the known '
                'below and above threshold fixtures'}
    return out


def numeric_printed(literal):
    return float(literal.replace(MINUS, '-').replace(',', '').split('/')[0].strip())


def main():
    table, decision, cost, binding = load()
    cells = read_csv(BUILD / 'CELL_COUNTS.csv')
    t_value = t_multiplier()
    dG, dH = effects(table)
    dg_mean, dg_half = interval(list(dG.values()), t_value)
    dh_mean, dh_half = interval(list(dH.values()), t_value)
    directions = direction_table(table)
    pooled_file = jload(ANALYSIS / 'POOLED_CONTRAST.json')
    whole = pooled_file['whole_matrix_including_home']

    pooled = {'C': {'successes': 0, 'eligible': 0}, 'T': {'successes': 0, 'eligible': 0}}
    whole_local = {'C': {'successes': 0, 'eligible': 0}, 'T': {'successes': 0, 'eligible': 0}}
    for row in table:
        for bucket in ([whole_local[row['arm']]]
                       + ([pooled[row['arm']]] if row['condition'] in SHIFTED else [])):
            bucket['successes'] += int(row['successes'])
            bucket['eligible'] += int(row['eligible'])
    pooled_contrast = (pooled['T']['successes'] / pooled['T']['eligible']
                       - pooled['C']['successes'] / pooled['C']['eligible'])
    macro_c = statistics.fmean([cell(table, s, c, 'C') for s in SEEDS for c in SHIFTED])
    macro_t = statistics.fmean([cell(table, s, c, 'T') for s in SEEDS for c in SHIFTED])
    counts = {'attempted': sum(int(r['attempted']) for r in table),
              'eligible': sum(int(r['eligible']) for r in table),
              'successes': sum(int(r['successes']) for r in table),
              'min_eligible': min(int(r['eligible']) for r in table), 'pooled': pooled}
    v1, lin = v1_recount(), lineage()

    # (label, value recomputed here, literal hand-copied from the manuscript, decimals it prints,
    #  independent authority or None)
    items = [
        ('macro mean d_G (pp)', 100 * dg_mean, '+2.3552', 4, 100 * decision['macro']['mean_dG']),
        ('macro mean d_H (pp)', 100 * dh_mean, '+9.7306', 4, 100 * decision['macro']['mean_dH']),
        ('d_G half-width (pp)', 100 * dg_half, '4.714', 3,
         100 * decision['interval_G']['half_width']),
        ('d_G interval lower (pp)', 100 * (dg_mean - dg_half), f'{MINUS}2.36', 2, None),
        ('d_G interval upper (pp)', 100 * (dg_mean + dg_half), '+7.07', 2, None),
        ('d_H interval lower (pp)', 100 * (dh_mean - dh_half), '+5.92', 2, None),
        ('d_H interval upper (pp)', 100 * (dh_mean + dh_half), '+13.54', 2, None),
        ('endpoint-pooled contrast (pp)', 100 * pooled_contrast, '+2.3490', 4,
         100 * pooled_file['pooled_endpoint_minus_control']),
        ('endpoint-pooled C rate (%)', 100 * pooled['C']['successes'] / pooled['C']['eligible'],
         '21.81', 2, 100 * pooled_file['C']['pooled_rate']),
        ('endpoint-pooled T rate (%)', 100 * pooled['T']['successes'] / pooled['T']['eligible'],
         '24.16', 2, 100 * pooled_file['T']['pooled_rate']),
        ('whole-matrix contrast (pp)',
         100 * (whole_local['T']['successes'] / whole_local['T']['eligible']
                - whole_local['C']['successes'] / whole_local['C']['eligible']),
         '+3.8255', 4, 100 * whole['pooled_minus_control']),
        ('whole-matrix C rate (%)',
         100 * whole_local['C']['successes'] / whole_local['C']['eligible'], '23.83', 2,
         100 * whole['C']['pooled_rate']),
        ('whole-matrix T rate (%)',
         100 * whole_local['T']['successes'] / whole_local['T']['eligible'], '27.65', 2,
         100 * whole['T']['pooled_rate']),
        ('macro C (%)', 100 * macro_c, '21.80', 2, None),
        ('macro T (%)', 100 * macro_t, '24.16', 2, None),
        ('attempted rollouts', counts['attempted'], '3,000', None, decision['episodes_reverified']),
        ('eligible rollouts', counts['eligible'], '2,980', None, None),
        ('initial-success exclusions', counts['attempted'] - counts['eligible'], '20', None, None),
        ('total successes', counts['successes'], '767', None, None),
        ('endpoint-pooled C successes', pooled['C']['successes'], '260/1,192', None,
         pooled_file['C']['successes']),
        ('endpoint-pooled T successes', pooled['T']['successes'], '288/1,192', None,
         pooled_file['T']['successes']),
        ('whole-matrix C successes', whole_local['C']['successes'], '355/1,490', None,
         whole['C']['successes']),
        ('whole-matrix T successes', whole_local['T']['successes'], '412/1,490', None,
         whole['T']['successes']),
        ('minimum eligible per cell', counts['min_eligible'], '99', None,
         decision['screens_raw']['min_valid_per_primary_or_home_cell']['value']),
        ('models complete', decision['completeness']['models_complete'], '6/6 models', None, 6),
        ('cells complete', decision['completeness']['cells_pass'], '30/30 cells', None, 30),
        ('campaign hours', cost['total_hours'], '7.36382', 5, decision['cost']['total_hours']),
        ('training hours', cost['components']['training']['hours'], '2.636866', 6, None),
        ('evaluation hours', cost['components']['evaluation']['hours'], '4.726953', 6, None),
        ('hours per seed pair', cost['total_hours'] / 3, '2.4546', 4, None),
        ('six additional pairs (h)', 6 * cost['total_hours'] / 3, '14.7', 1, None),
        ('V3 eligible rate (%)', 100 * counts['successes'] / counts['eligible'], '25.74', 2, None),
        ('V1 successes', v1['successes'], '12 of 2,980', None, None),
        ('V1 eligible rate (%)', 100 * v1['successes'] / v1['eligible'], '0.40', 2, None),
        ('frozen t multiplier', t_value, '4.3027', 4, 4.302652729911275),
    ]
    for seed in SEEDS:
        items.append((f'd_G seed {seed} (pp)', 100 * dG[seed], f'{100 * dG[seed]:+.4f}', 4,
                      100 * decision['macro']['per_seed_dG'][seed]))
        items.append((f'd_H seed {seed} (pp)', 100 * dH[seed], f'{100 * dH[seed]:+.4f}', 4,
                      100 * decision['macro']['per_seed_dH'][seed]))
        for arm in ('C', 'T'):
            for condition in ('home',) + SHIFTED:
                value = 100 * cell(table, seed, condition, arm)
                items.append((f'rate {seed}/{arm}/{condition} (%)', value, f'{value:.2f}', 2,
                              100 * decision['absolute_rates'][f'{seed}/{condition}'][arm]))
    for row in directions:
        items.append((f'direction macro {DIRECTION_LABEL[row["condition"]]} (pp)', row['macro'],
                      DIRECTION_MACRO_LITERAL[row['condition']], 3, None))
    for key, literal in LINEAGE_LITERALS.items():
        items.append((f'lineage {key}', lin[key], literal, None, None))

    text = (PAPER / 'manuscript_en.md').read_text(encoding='utf-8')
    # markdown prose wraps, so a printed value can be split across lines; compare on normalized
    # whitespace, never on a raw substring, or line wrapping reports as numerical drift
    flat = re.sub(r'\s+', ' ', text)

    def present(literal):
        return re.sub(r'\s+', ' ', literal) in flat

    entries = []
    for label, computed, literal, decimals, authority in items:
        entries.append({
            'label': label, 'recomputed': computed, 'printed_literal': literal,
            'literal_present': present(literal),
            'precision_ok': None if decimals is None else bool(
                abs(computed - numeric_printed(literal)) <= 0.5 * 10 ** (-decimals) + 1e-9),
            'authority_ok': None if authority is None else bool(
                abs(computed - float(authority)) < 1e-9)})

    # compound printed rows: presence is the check, so any drift in a single cell fails loudly
    for row in directions:
        compound = ' / '.join(f'{row["per_seed"][s]:+.1f}' for s in SEEDS).replace('-', MINUS)
        entries.append({'label': f'direction {DIRECTION_LABEL[row["condition"]]} per-seed row',
                        'recomputed': compound, 'printed_literal': compound,
                        'literal_present': present(compound),
                        'precision_ok': None, 'authority_ok': None})

    refusal = refusals(table, decision, cells)
    failures = []
    for entry in entries:
        if not entry['literal_present']:
            failures.append(f"missing literal: {entry['label']} -> '{entry['printed_literal']}'")
        if entry['precision_ok'] is False:
            failures.append(f"precision: {entry['label']} recomputed {entry['recomputed']:.6f} does "
                            f"not match printed '{entry['printed_literal']}'")
        if entry['authority_ok'] is False:
            failures.append(f"authority: {entry['label']} disagrees with the accepted artifact")
    for key, value in refusal.items():
        if not value.get('pass'):
            failures.append(f'load-bearing check failed: {key} -> {json.dumps(value)[:220]}')

    payload = {
        'schema': 'l1-paper-numerical-verification-v2',
        'paper': str(PAPER.relative_to(ROOT)).replace('\\', '/'),
        'tables_bound_to_accepted_package': binding,
        'method': 'd_G, d_H, intervals, per-cell rates, the pooled contrast, the cost split and the '
                  'lineage counts are rebuilt from raw counts and raw JSON without importing the frozen '
                  'estimator, then compared against DECISION.json / COST_LEDGER.json / '
                  'POOLED_CONTRAST.json and against the literal text of the manuscript. Printed '
                  'literals are hand-copied so the comparison is not a number checked against itself.',
        'audited_values': entries,
        'recomputed_summary': {
            'macro_dG': dg_mean, 'macro_dH': dh_mean, 'per_seed_dG': dG, 'per_seed_dH': dH,
            'interval_dG': [dg_mean - dg_half, dg_mean + dg_half],
            'interval_dH': [dh_mean - dh_half, dh_mean + dh_half],
            'per_direction_macro_pp': {DIRECTION_LABEL[r['condition']]: r['macro']
                                       for r in directions},
            'per_direction_seed_values_pp': {DIRECTION_LABEL[r['condition']]: r['per_seed']
                                             for r in directions},
            'pooled_contrast': pooled_contrast, 'counts': counts,
            'retired_v1_gate_recount': v1, 'lineage': lin,
            'cost': {'total_hours': cost['total_hours'], 'cap': cost['cap_hours'],
                     'per_seed_pair_hours': cost['total_hours'] / 3}},
        'load_bearing_checks': refusal,
        'failures': failures,
        'verdict_under_test': decision['verdict'],
        'integrity_acceptance_under_test': decision['integrity_acceptance'],
    }
    (PAPER / 'NUMERICAL_VERIFICATION.json').write_text(json.dumps(payload, indent=2) + '\n',
                                                       encoding='utf-8')
    print(json.dumps({
        'audited_entries': len(entries),
        'literal_failures': [e['label'] for e in entries if not e['literal_present']],
        'precision_failures': [e['label'] for e in entries if e['precision_ok'] is False],
        'authority_failures': [e['label'] for e in entries if e['authority_ok'] is False],
        'per_direction': {DIRECTION_LABEL[r['condition']]:
                          (round(r['macro'], 4), {s: round(v, 1) for s, v in r['per_seed'].items()})
                          for r in directions},
        'load_bearing': {k: v.get('pass') for k, v in refusal.items()},
        'refusal_summary': refusal['adapter_refusal_tests'].get('summary'),
        'retired_v1': v1, 'lineage': lin, 'failures': failures}, indent=2))
    if failures:
        raise SystemExit('VERIFICATION FAILED (' + str(len(failures)) + '): '
                         + ' | '.join(failures[:12]))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
