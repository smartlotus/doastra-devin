"""B finite-set loss arithmetic reference; NOT a trainer or feasibility certificate.

No gradient optimization, network, physics or teacher calls are performed.
Positive/negative membership must come from valid, actually executed records.
"""
from __future__ import annotations
import math
from typing import Sequence


def _vector(value: Sequence[float], n: int | None = None) -> tuple[float, ...]:
    v = tuple(float(x) for x in value)
    if not v or (n is not None and len(v) != n) or not all(math.isfinite(x) for x in v):
        raise ValueError('Expected a finite, nonempty vector of consistent dimension')
    return v


def finite_set_terms(prediction: Sequence[float], positive: Sequence[Sequence[float]],
                     negative: Sequence[Sequence[float]], scale: Sequence[float],
                     margin: float = 0.1) -> dict:
    x = _vector(prediction)
    w = _vector(scale, len(x))
    if min(w) <= 0 or not math.isfinite(margin) or margin < 0:
        raise ValueError('Scale must be positive; margin finite and nonnegative')
    p = [_vector(v, len(x)) for v in positive]
    n = [_vector(v, len(x)) for v in negative]
    def distance(v: tuple[float, ...]) -> float:
        return math.fsum((s * (a - b)) ** 2 for a, b, s in zip(x, v, w))
    if not p:
        return {'status':'NO_POSITIVE_SUPERVISION', 'positive_distance':None,
                'negative_distance': min(map(distance, n)) if n else None,
                'negative_hinge':None, 'control_success_certified':False}
    dp = min(map(distance, p))
    dn = min(map(distance, n)) if n else None
    hinge = max(0., margin + dp - dn) if dn is not None else 0.
    return {'status':'DEFINED_FINITE_SET_TERMS', 'positive_distance':dp,
            'negative_distance':dn, 'negative_hinge':hinge,
            'control_success_certified':False}
