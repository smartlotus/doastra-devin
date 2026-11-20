#!/usr/bin/env python3
"""Small statistical helpers. Conditional arithmetic, NOT scientific admission.

All observations must already have the correct physical-root pairing. This module
cannot detect leaked splits, shared training seeds, informative missingness or
inappropriate pooling. Hierarchical confirmation requires a separate analysis.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from typing import Iterable


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if isinstance(k, bool) or isinstance(n, bool) or not isinstance(k, int) or not isinstance(n, int):
        raise ValueError('k and n must be integers, not booleans')
    if n <= 0 or not 0 <= k <= n or not math.isfinite(z) or z <= 0:
        raise ValueError('Require n > 0, 0 <= k <= n, finite z > 0')
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0., centre - radius), min(1., centre + radius)


def exact_mcnemar(candidate_only: int, reference_only: int) -> float:
    b, c = candidate_only, reference_only
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (b, c)):
        raise ValueError('Discordant counts must be nonnegative integers')
    m = b + c
    if m == 0:
        return 1.
    # Equal-tail exact conditional binomial test, doubled lower tail.
    logs = [math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1)
            - m * math.log(2.) for i in range(min(b, c) + 1)]
    top = max(logs)
    log_tail = top + math.log(math.fsum(math.exp(x - top) for x in logs))
    return min(1., 2. * math.exp(log_tail))


def missing_bounds(candidate: Iterable[int | None], reference: Iterable[int | None]) -> dict[str, float | int | str]:
    a, b = list(candidate), list(reference)
    if not a or len(a) != len(b):
        raise ValueError('Require equal, non-empty PLANNED-pair arrays')
    if any(v not in (None, 0, 1) for v in a + b):
        raise ValueError('Only 0, 1, None are valid outcomes')
    lows, highs = [], []
    for x, y in zip(a, b):
        xlo, xhi = (0, 1) if x is None else (x, x)
        ylo, yhi = (0, 1) if y is None else (y, y)
        lows.append(xlo - yhi)
        highs.append(xhi - ylo)
    n = len(a)
    return {'planned_pairs': n, 'complete_pairs': sum(x is not None and y is not None for x, y in zip(a, b)),
            'difference_lower': sum(lows) / n, 'difference_upper': sum(highs) / n,
            'interpretation': 'identification bounds, not confidence intervals'}


def approximate_planning_n(q: float, delta: float, z_alpha: float = 1.96, z_power: float = .84) -> int:
    if not all(math.isfinite(v) for v in (q, delta, z_alpha, z_power)):
        raise ValueError('Inputs must be finite')
    if not 0 < delta <= q <= 1 or z_alpha <= 0 or z_power < 0:
        raise ValueError('Require 0 < delta <= discordance q <= 1 and valid z values')
    return math.ceil((z_alpha + z_power) ** 2 * q / delta ** 2 - 1e-10)


def planning_table() -> dict:
    return {'status': 'PLANNING_APPROXIMATION_ONLY',
            'formula': 'ceil((1.96+0.84)^2*q/delta^2)',
            'assumptions': ['independent paired roots', 'normal planning approximation',
                            'no multiplicity adjustment', 'no training-seed or condition clustering'],
            'rows': [{'discordance': q, 'difference': d, 'approximate_roots': approximate_planning_n(q, d)}
                     for q in (.2, .4) for d in (.10, .05)],
            'not_a_confirmation_sample_size': True}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--planning-table', action='store_true', required=True)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    payload = planning_table()
    content = json.dumps(payload, indent=2)
    if args.output:
        with args.output.open('x', encoding='utf-8') as f:
            f.write(content + '\n')
    print(content)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
