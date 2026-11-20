"""Shared metric definitions for the paper sprint (architect-owned; lanes import, never fork).

Stdlib only, so every lane and the reviewer compute identical numbers.

Vocabulary
----------
goal displacement g : planar vector by which the goal is moved away from its training-time
                      ("home") pose in an evaluation condition. Zero for home and object-only shift.
hit_current         : the success predicate holds with respect to the goal as placed in this episode.
hit_home            : the same predicate holds with respect to the home goal pose.
outcome class       : follow = hit_current only        (the policy went to the displaced goal)
                      both   = hit_current and hit_home (tolerance zones overlap; uninformative)
                      stale  = hit_home only            (the task was completed at the memorised goal)
                      other  = neither                  (execution breakdown)
tracking gain       : least-squares slope of endpoint displacement on goal displacement.
                      1 = the block ends where the goal went; 0 = the goal displacement is ignored.
                      Report it for goal-only shifts. Under a joint shift the object starts displaced
                      by g, so an untouched block already yields a gain of 1 and the slope no longer
                      measures goal following; use the outcome classes there.

Each platform supplies its own adapter that turns an episode record into
(hit_current, hit_home, g, endpoint). The legacy SO100 adapter is below; new non-terminating
rollouts must report the criterion used for the two hits (first-hit, K-step hold, or final pose).
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

CLASSES = ("follow", "both", "stale", "other")


def classify(hit_current, hit_home, goal_displaced=True):
    """Four-way outcome class. With an undisplaced goal the two predicates coincide."""
    if not goal_displaced:
        return "follow" if hit_current else "other"
    if hit_current and hit_home:
        return "both"
    if hit_current:
        return "follow"
    if hit_home:
        return "stale"
    return "other"


def so100_legacy_flags(row, tol_xy=0.015, tol_yaw_deg=5.0):
    """Adapter for legacy SO100 PushT episode rows (first-hit termination, metres and degrees).

    `final_dx/final_dy` are block minus current goal at the last recorded control. A successful
    episode stops at its first hit, a failed one at the 1000-control deadline, so `hit_home` is a
    terminal-state proxy: it misses blocks that visited the home goal and then left.
    Translation leaves the goal yaw unchanged, so one yaw error serves both predicates.
    """
    displaced = row["kind"] in ("target", "joint")
    gx, gy = (row["delta"][0], row["delta"][1]) if displaced else (0.0, 0.0)
    ex, ey = row["final_dx"] + gx, row["final_dy"] + gy  # block minus home goal
    hit_current = bool(row["success"])
    hit_home = math.hypot(ex, ey) <= tol_xy and row["final_yaw_error_deg"] <= tol_yaw_deg
    return hit_current, hit_home, (gx, gy), (ex, ey)


CRITERIA = ("first", "hold10", "final")


def sprint_flags(row, criterion="hold10"):
    """Adapter for sprint rollouts logged with the row schema in sprint/PROTOCOL.md.

    New rollouts run to a fixed horizon, so each row carries both predicates under all three
    criteria; `hold10` (ten consecutive controls inside tolerance) is the primary one.
    `endpoint` is the final block position minus the home goal position.
    """
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}")
    g = tuple(row["g"])
    return (bool(row[f"hit_current_{criterion}"]), bool(row[f"hit_home_{criterion}"]),
            g, tuple(row["endpoint"]))


def decompose(rows, flags, group):
    """Count outcome classes per group. `flags(row)` -> adapter tuple, `group(row)` -> hashable.

    Rows with `valid == False` (already successful at reset) are counted as `invalid` and kept
    out of the denominator `n`.
    """
    table = defaultdict(Counter)
    for row in rows:
        key = group(row)
        if row.get("valid") is False:
            table[key]["invalid"] += 1
            continue
        hit_current, hit_home, g, _ = flags(row)
        table[key][classify(hit_current, hit_home, goal_displaced=any(g))] += 1
        table[key]["n"] += 1
    return table


def tracking_gain(samples, baseline=(0.0, 0.0)):
    """Slope through the origin of (endpoint - baseline) on goal displacement, pooled over axes.

    `samples` is an iterable of ((gx, gy), (ex, ey)); `baseline` is the mean home-condition
    endpoint of the same policy, which removes its constant placement bias.
    """
    num = den = 0.0
    for (gx, gy), (ex, ey) in samples:
        num += (ex - baseline[0]) * gx + (ey - baseline[1]) * gy
        den += gx * gx + gy * gy
    return num / den if den else float("nan")


def bootstrap_ci(units, statistic, reps=2000, seed=20261120, alpha=0.05):
    """Percentile interval resampling whole `units` (e.g. reset seeds), not individual rollouts."""
    units = list(units)
    if not units:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    draws = sorted(statistic([units[rng.randrange(len(units))] for _ in units]) for _ in range(reps))
    return draws[int(alpha / 2 * reps)], draws[min(reps - 1, int((1 - alpha / 2) * reps))]


def wilson(k, n, z=1.959963984540054):
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def mcnemar_exact(b, c):
    """Two-sided exact paired-binary test on the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def paired_contrast(rows_a, rows_b, key, outcome=lambda r: bool(r["success"])):
    """Paired difference b minus a over units present and valid in both arms."""
    a = {key(r): outcome(r) for r in rows_a if r.get("valid") is not False}
    b = {key(r): outcome(r) for r in rows_b if r.get("valid") is not False}
    common = sorted(set(a) & set(b))
    gain = sum(1 for k in common if b[k] and not a[k])
    loss = sum(1 for k in common if a[k] and not b[k])
    n = len(common)
    return {"pairs": n, "gain": gain, "loss": loss,
            "difference": (gain - loss) / n if n else float("nan"),
            "p_exact": mcnemar_exact(gain, loss)}
