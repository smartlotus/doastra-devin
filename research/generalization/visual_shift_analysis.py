"""Paired effects, frozen spending screens and the pilot verdict (V5).

Computed only from completed cell receipts. Per-seed effects are reported individually alongside
the macro averages, absolute rates are retained, and every verdict boundary case is reachable
without inventing an outcome. No efficacy verdict is possible from a technically incomplete matrix.
"""
from __future__ import annotations

import csv
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from research.generalization import visual_shift as vs  # noqa: E402

SHIFTED = list(vs.SHIFTED_CONDITIONS)
ALL = list(vs.EVALUATION_CONDITIONS)
T_975_DF2 = 4.302652729911275  # two-sided t quantile, df = 2


def cell_rate(records, condition, arm):
    """Eligible successes / eligible count for one cell, macro-averaged, never pooled."""
    rows = [r for r in records if r['condition'] == condition and r['arm'] == arm]
    valid = [r for r in rows if r['valid']]
    if not valid:
        return None
    return {'attempted': len(rows), 'valid': len(valid),
            'successes': sum(1 for r in valid if r['success']),
            'rate': sum(1 for r in valid if r['success']) / len(valid)}


def paired_effects(records, seed_pairs):
    """Per-seed d_G and d_H plus every absolute rate, in a fixed row order."""
    effects = {'dG': {}, 'dH': {}, 'rates': {}, 'counts': {}}
    for seed in seed_pairs:
        rows = [r for r in records if r['optimizer_seed'] == seed]
        shifted_gain = []
        for condition in SHIFTED:
            c = cell_rate(rows, condition, 'C')
            t = cell_rate(rows, condition, 'T')
            if c is None or t is None:
                raise ValueError(f'seed pair {seed} condition {condition} has no valid cell')
            key = f'{seed}/{condition}'
            effects['rates'][key] = {'C': c['rate'], 'T': t['rate']}
            effects['counts'][key] = {'C': c, 'T': t}
            shifted_gain.append(t['rate'] - c['rate'])
        home_c = cell_rate(rows, 'home', 'C')
        home_t = cell_rate(rows, 'home', 'T')
        if home_c is None or home_t is None:
            raise ValueError(f'seed pair {seed} home cell has no valid resets')
        effects['rates'][f'{seed}/home'] = {'C': home_c['rate'], 'T': home_t['rate']}
        effects['counts'][f'{seed}/home'] = {'C': home_c, 'T': home_t}
        effects['dG'][seed] = sum(shifted_gain) / len(SHIFTED)
        effects['dH'][seed] = home_t['rate'] - home_c['rate']
    return effects


def mean_interval(values):
    """Descriptive two-sided t interval over the three paired effects; conditional and approximate."""
    values = list(values)
    if len(values) < 2:
        return {'mean': None, 'sd': None, 'half_width': None, 'df': len(values) - 1,
                'note': 'an interval needs at least two paired effects'}
    if len(values) == 2:
        half = None
        note = 'df=1; a t interval is not informative, so none is reported'
    else:
        sd = statistics.stdev(values)
        half = T_975_DF2 * sd / math.sqrt(len(values))
        note = 'descriptive, conditional on independent seed pairs and an approximate normal effect'
    return {'mean': sum(values) / len(values), 'sd': None if half is None else statistics.stdev(values),
            'half_width': half, 'df': len(values) - 1, 'note': note}


def screens(effects, seed_pairs, completeness, budget_ok):
    """The frozen r6 spending screens. Each returns its value and its pass/fail."""
    dG = [effects['dG'][seed] for seed in seed_pairs]
    dH = [effects['dH'][seed] for seed in seed_pairs]
    mean_dG = sum(dG) / len(dG)
    mean_dH = sum(dH) / len(dH)
    positive = sum(1 for value in dG if value > 0)
    minimum_valid = min((min(cell['C']['valid'], cell['T']['valid'])
                         for cell in effects['counts'].values()), default=0)
    complete = bool(completeness['models_complete'] == completeness['models_expected']
                    and completeness['cells_pass'] == completeness['cells_expected'])
    checks = {
        'all_models_and_cells_complete': {'value': complete, 'pass': complete},
        'min_valid_per_primary_or_home_cell': {'value': minimum_valid, 'pass': minimum_valid >= 80},
        'mean_dG': {'value': mean_dG, 'pass': mean_dG >= 0.05},
        'positive_seed_pairs': {'value': positive, 'pass': positive >= 2},
        'mean_dH': {'value': mean_dH, 'pass': mean_dH >= 0.0},
        'active_time_within_cap': {'value': budget_ok, 'pass': bool(budget_ok)},
    }
    return checks


def decide(checks, intervals, effects, seed_pairs):
    """The four frozen verdicts. No fifth verdict and no post-hoc repair."""
    names = set(checks)
    if names != {'all_models_and_cells_complete', 'min_valid_per_primary_or_home_cell', 'mean_dG',
                 'positive_seed_pairs', 'mean_dH', 'active_time_within_cap'}:
        raise ValueError('the screen set changed; refusing to decide')
    technical = (not checks['all_models_and_cells_complete']['pass']
                 or not checks['min_valid_per_primary_or_home_cell']['pass']
                 or not checks['active_time_within_cap']['pass'])
    if technical:
        verdict = 'TECHNICALLY_INCOMPLETE_OR_INADMISSIBLE'
    elif not (checks['mean_dG']['pass'] and checks['positive_seed_pairs']['pass']):
        verdict = 'NOT_WORTH_REPLICATION_AT_THIS_BUDGET'
    elif not checks['mean_dH']['pass']:
        verdict = 'OBSERVED_TRADEOFF'
    else:
        verdict = 'PROMISING_CONDITIONAL_SIGNAL'
    reasons = {name: check['pass'] for name, check in checks.items()}
    return {'verdict': verdict, 'screen_results': reasons,
            'seed_pairs': list(seed_pairs),
            'interval_G': intervals['G'], 'interval_H': intervals['H'],
            'per_seed_dG': {str(seed): effects['dG'][seed] for seed in seed_pairs},
            'per_seed_dH': {str(seed): effects['dH'][seed] for seed in seed_pairs},
            'absolute_rates': effects['rates'], 'cell_counts': effects['counts'],
            'limits': ['One historical data pool; no independent-data effectiveness claim.',
                       'The reported t intervals are descriptive and approximate; with three pairs '
                       'they are not a powered test, and a bootstrap over rollout rows cannot '
                       'replace learning replications.',
                       'A zero true home effect can fail the observed nonnegative-mean screen by '
                       'sampling variation; this is an accepted finite-investment policy.']}


def analyse(records, seed_pairs, completeness, budget_ok):
    effects = paired_effects(records, seed_pairs)
    checks = screens(effects, seed_pairs, completeness, budget_ok)
    intervals = {'G': mean_interval([effects['dG'][seed] for seed in seed_pairs]),
                 'H': mean_interval([effects['dH'][seed] for seed in seed_pairs])}
    return decide(checks, intervals, effects, seed_pairs)


def write_effects_csv(path, effects, seed_pairs):
    rows = []
    for seed in seed_pairs:
        rows.append({'seed_pair': seed, 'arm': 'C', 'condition': 'home',
                     'rate': effects['rates'][f'{seed}/home']['C']})
        rows.append({'seed_pair': seed, 'arm': 'T', 'condition': 'home',
                     'rate': effects['rates'][f'{seed}/home']['T']})
        for condition in SHIFTED:
            rows.append({'seed_pair': seed, 'arm': 'C', 'condition': condition,
                         'rate': effects['rates'][f'{seed}/{condition}']['C']})
            rows.append({'seed_pair': seed, 'arm': 'T', 'condition': condition,
                         'rate': effects['rates'][f'{seed}/{condition}']['T']})
    for seed in seed_pairs:
        rows.append({'seed_pair': seed, 'arm': 'effect', 'condition': 'dG',
                     'rate': effects['dG'][seed]})
        rows.append({'seed_pair': seed, 'arm': 'effect', 'condition': 'dH',
                     'rate': effects['dH'][seed]})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=['seed_pair', 'arm', 'condition', 'rate'])
        writer.writeheader()
        writer.writerows(rows)
    return rows
