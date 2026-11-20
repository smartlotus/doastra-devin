"""Compute registered pilot estimands with planned denominators and technical missingness."""
from itertools import product

from scipy.stats import beta


def feasible_counts(pairs):
    """Aggregate feasible 00, 01, 10, 11 tables without duplicating complete vectors."""
    completions = {(0, 0, 0, 0)}
    for left, right in pairs:
        assert left is None or type(left) is bool
        assert right is None or type(right) is bool
        possible = product((0, 1) if left is None else (int(left),),
                           (0, 1) if right is None else (int(right),))
        positions = [2*i+j for i, j in possible]
        completions = {tuple(count + (index == position) for index, count in enumerate(table))
                       for table in completions for position in positions}
    return sorted(completions)


def estimands(table):
    n00, n01, n10, n11 = table
    return dict(net=(n01-n10)/sum(table), rescue=n01/(n00+n01) if n00+n01 else None,
                harm=n10/(n10+n11) if n10+n11 else None)


def exact_interval(successes, n):
    assert 0 <= successes <= n and n > 0
    alpha = .0125
    lower = float(beta.ppf(alpha, successes, n-successes+1)) if successes else 0.0
    upper = float(beta.ppf(1-alpha, successes+1, n-successes)) if successes != n else 1.0
    return [lower, upper]


def paired(pairs):
    assert len(pairs) == 8
    table_names = ("00", "01", "10", "11")
    complete = all(left is not None and right is not None for left, right in pairs)
    tables = feasible_counts(pairs)
    if complete:
        table, = tables
        wins, losses = exact_interval(table[1], len(pairs)), exact_interval(table[2], len(pairs))
        return dict(complete=True, n=len(pairs), table=dict(zip(table_names, table, strict=True)),
                    **estimands(table), no_change=table[0]+table[3],
                    net_interval=[wins[0]-losses[1], wins[1]-losses[0]], discordant_intervals={"01": wins, "10": losses})
    candidate_values = [estimands(table) for table in tables]
    bounds = {}
    for metric in ("net", "rescue", "harm"):
        values = [value[metric] for value in candidate_values if value[metric] is not None]
        bounds[metric] = dict(bounds=[min(values), max(values)] if values else None,
                              undefined_possible=len(values) < len(candidate_values))
    observed = [sum(left == bool(i) and right == bool(j) for left, right in pairs)
                for i, j in product((0, 1), repeat=2)]
    return dict(complete=False, n=len(pairs), observed_table=dict(zip(table_names, observed, strict=True)),
                missing_pairs=len(pairs)-sum(observed), feasible_tables=len(tables), **bounds)
