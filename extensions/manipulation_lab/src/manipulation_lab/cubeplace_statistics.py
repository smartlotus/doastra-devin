"""Paired fixed-model contrasts; missing outcomes never become policy failures."""
import numpy as np

SEEDS = (886101, 886102)
STATUSES = ('eligible', 'technical_missing', 'budget_partial', 'not_started')


def wilson_interval(successes, total):
    if total == 0:
        return None
    z = 1.959963984540054
    fraction = successes / total
    denominator = 1 + z * z / total
    center = (fraction + z * z / (2 * total)) / denominator
    half = z * np.sqrt(fraction * (1 - fraction) / total + z * z / (4 * total * total)) / denominator
    return [100 * max(0., center - half), 100 * min(1., center + half)]


def summarize(rows, initial_ids, *, bootstrap_seed=910099, bootstrap_samples=10000):
    ids = list(initial_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Initial-state IDs must be nonempty and unique')
    cells = {}
    for row in rows:
        key = (row['initial_id'], row['optimizer_seed'], row['arm'])
        if key in cells or key[0] not in ids or key[1] not in SEEDS or key[2] not in ('A', 'B'):
            raise ValueError('Duplicate or foreign comparison cell')
        if row['status'] not in STATUSES:
            raise ValueError('Unknown outcome status')
        if row['status'] == 'eligible' and type(row.get('success')) is not bool:
            raise ValueError('Eligible cell requires a boolean complete-task outcome')
        cells[key] = row
    counts, contrasts = {}, {}
    for seed in SEEDS:
        for arm in ('A', 'B'):
            selected = [cells.get((i, seed, arm), {'status': 'not_started'}) for i in ids]
            eligible = [r for r in selected if r['status'] == 'eligible']
            counts[f'{arm}_{seed}'] = {'planned': len(ids), 'eligible': len(eligible),
                                      'successes': sum(r['success'] for r in eligible),
                                      'policy_failures': sum(not r['success'] for r in eligible),
                                      **{s: sum(r['status'] == s for r in selected) for s in STATUSES[1:]}}
            counts[f'{arm}_{seed}']['wilson_interval_pp'] = wilson_interval(sum(r['success'] for r in eligible), len(eligible))
        differences = []
        for i in ids:
            a, b = cells.get((i, seed, 'A')), cells.get((i, seed, 'B'))
            if a and b and a['status'] == b['status'] == 'eligible':
                differences.append(int(b['success']) - int(a['success']))
        n = len(differences)
        contrasts[str(seed)] = {'paired_n': n, 'B_only': differences.count(1), 'A_only': differences.count(-1),
                               'difference_pp': 100 * sum(differences) / n if n else None}
        # Missing cells can independently be success or failure: retain the full planned denominator.
        lower = upper = 0
        for i in ids:
            a, b = cells.get((i, seed, 'A')), cells.get((i, seed, 'B'))
            av = int(a['success']) if a and a['status'] == 'eligible' else None
            bv = int(b['success']) if b and b['status'] == 'eligible' else None
            lower += (bv if bv is not None else 0) - (av if av is not None else 1)
            upper += (bv if bv is not None else 1) - (av if av is not None else 0)
        contrasts[str(seed)]['missing_sensitivity_pp'] = [100 * lower / len(ids), 100 * upper / len(ids)]
    complete_groups = []
    for i in ids:
        group = [cells.get((i, s, a)) for s in SEEDS for a in ('A', 'B')]
        if all(r and r['status'] == 'eligible' for r in group):
            complete_groups.append(np.mean([int(group[j + 1]['success']) - int(group[j]['success']) for j in (0, 2)]))
    interval = None
    if complete_groups:
        rng = np.random.default_rng(bootstrap_seed)
        values = np.asarray(complete_groups)
        draws = values[rng.integers(0, len(values), size=(bootstrap_samples, len(values)))].mean(axis=1) * 100
        interval = np.quantile(draws, [.025, .975]).tolist()
    means = [contrasts[str(s)]['difference_pp'] for s in SEEDS]
    return {'counts': counts, 'per_seed': contrasts,
            'equal_seed_mean_difference_pp': float(np.mean(means)) if all(v is not None for v in means) else None,
            'complete_initial_groups': len(complete_groups),
            'group_bootstrap_interval_pp': interval,
            'bootstrap_seed': bootstrap_seed, 'bootstrap_samples': bootstrap_samples,
            'interval_estimand': 'equal-seed mean restricted to initial states complete for all four fixed models',
            'interval_scope': 'initial-state uncertainty for these four fixed models; not optimizer-population uncertainty'}


def development_gate(summary, *, expert_successes, expert_eligible, planned=20):
    if planned != 20:
        raise ValueError('Registered development window is 20 initial states')
    complete = all(c['eligible'] == planned for c in summary['counts'].values())
    return {'eligible_for_conditional_budget': bool(complete and expert_eligible == planned and expert_successes >= 16
            and all(summary['counts'][f'B_{s}']['successes'] >= 5 for s in SEEDS)
            and summary['equal_seed_mean_difference_pp'] >= 10),
            'complete_four_model_window': complete,
            'claim': 'budget screening only; CP4 still requires its explicit authorization'}
