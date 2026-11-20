# VENDORED copy of sprint/lib/goalmetrics.py for the Colab job bundle; keep in sync.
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


# --------------------------------------------------------------------------------------
# Row schema, standard summary and gate rules. The coordinator's acceptance tool and every
# lane call these, so a delivered summary equals the recomputed one exactly.

PLATFORMS = ("gym_pusht", "so100_mujoco")
KINDS = ("home", "object", "goal", "joint")
HIT_FIELDS = tuple(f"hit_{goal}_{c}" for goal in ("current", "home") for c in CRITERIA)


def _vec2(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for v in value))


def row_errors(row):
    """Schema and logic errors of one sprint rollout row (empty list = valid)."""
    errors = []
    if row.get("platform") not in PLATFORMS:
        errors.append("platform")
    for name in ("run_id", "git_sha", "policy_id", "arm"):
        if not isinstance(row.get(name), str) or not row.get(name):
            errors.append(name)
    if row.get("train_seed") is not None and not isinstance(row.get("train_seed"), int):
        errors.append("train_seed")
    if row.get("kind") not in KINDS:
        errors.append("kind")
    for name in ("g", "object_shift", "endpoint"):
        if not _vec2(row.get(name)):
            errors.append(name)
    if not isinstance(row.get("reset_seed"), int) or isinstance(row.get("reset_seed"), bool):
        errors.append("reset_seed")
    for name in ("valid",) + HIT_FIELDS:
        if not isinstance(row.get(name), bool):
            errors.append(name)
    if not isinstance(row.get("horizon"), int) or row.get("horizon", 0) <= 0:
        errors.append("horizon")
    if not isinstance(row.get("wall_s"), (int, float)):
        errors.append("wall_s")
    if errors:
        return errors
    g, shift = tuple(row["g"]), tuple(row["object_shift"])
    expected = {"home": not any(g) and not any(shift), "object": not any(g) and any(shift),
                "goal": any(g) and not any(shift), "joint": any(g) and g == shift}[row["kind"]]
    if not expected:
        errors.append("kind does not match g/object_shift")
    for goal in ("current", "home"):
        first = row[f"hit_{goal}_first"]
        if (row[f"hit_{goal}_hold10"] or row[f"hit_{goal}_final"]) and not first:
            errors.append(f"hit_{goal}: hold10/final without first")
        t = row.get(f"t_first_{goal}")
        if (t is None) == first or (t is not None and not isinstance(t, int)):
            errors.append(f"t_first_{goal}")
    return errors


def shift_magnitude(row):
    vec = row["g"] if any(row["g"]) else row["object_shift"]
    return round(math.hypot(vec[0], vec[1]), 4)


def model_key(row):
    return (row["platform"], row["policy_id"], row["arm"], row["train_seed"])


def cell_key(row):
    return (row["kind"], tuple(row["g"]), tuple(row["object_shift"]))


def pairing_errors(rows):
    """Every model must be evaluated on the same reset seeds with the same validity per cell."""
    seeds = defaultdict(dict)
    for row in rows:
        seeds[(model_key(row), cell_key(row))][row["reset_seed"]] = row["valid"]
    errors = []
    reference = {}
    for (model, cell), by_seed in sorted(seeds.items(), key=repr):
        ref = reference.setdefault((model[0], cell), by_seed)
        if set(ref) != set(by_seed):
            errors.append(f"reset seeds differ for {model} {cell}")
        elif ref != by_seed:
            errors.append(f"valid flags differ for {model} {cell}")
    by_platform = defaultdict(set)
    for (model, cell), by_seed in seeds.items():
        by_platform[model[0]].add(frozenset(by_seed))
    for platform, sets in by_platform.items():
        if len(sets) > 1:
            errors.append(f"{platform}: cells do not share one reset-seed set")
    duplicates = len(rows) - sum(len(v) for v in seeds.values())
    if duplicates:
        errors.append(f"{duplicates} duplicate rows")
    return errors


def standard_summary(rows):
    """Deterministic summary of sprint rows: counts per model, kind, magnitude and criterion."""
    cells = defaultdict(lambda: defaultdict(int))
    home_endpoints = defaultdict(list)
    goal_samples = defaultdict(list)
    for row in rows:
        key = model_key(row) + (row["kind"], shift_magnitude(row))
        cell = cells[key]
        if not row["valid"]:
            cell["invalid"] += 1
            continue
        cell["n"] += 1
        displaced = any(row["g"])
        for criterion in CRITERIA:
            hit_current, hit_home = sprint_flags(row, criterion)[:2]
            cell[f"success_{criterion}"] += int(hit_current)
            cell[f"{classify(hit_current, hit_home, displaced)}_{criterion}"] += 1
        if row["kind"] == "home":
            home_endpoints[model_key(row)].append(tuple(row["endpoint"]))
        elif row["kind"] == "goal":
            goal_samples[key].append((tuple(row["g"]), tuple(row["endpoint"])))
    names = ["n", "invalid"] + [f"{prefix}_{c}" for c in CRITERIA
                                for prefix in ("success",) + CLASSES]
    out_cells = []
    for key in sorted(cells, key=repr):
        record = dict(zip(("platform", "policy_id", "arm", "train_seed", "kind", "shift"), key))
        record.update({name: cells[key][name] for name in names})
        out_cells.append(record)
    gains = []
    for key in sorted(goal_samples, key=repr):
        home = home_endpoints.get(key[:4])
        base = (sum(e[0] for e in home) / len(home), sum(e[1] for e in home) / len(home)) if home else (0.0, 0.0)
        record = dict(zip(("platform", "policy_id", "arm", "train_seed", "kind", "shift"), key))
        record.update(n=len(goal_samples[key]), home_baseline=bool(home),
                      tracking_gain=round(tracking_gain(goal_samples[key], base), 6))
        gains.append(record)
    return {"schema": "sprint-summary-v1", "cells": out_cells, "gains": gains}


def _rate(cell, field):
    return cell[field] / cell["n"] if cell["n"] else float("nan")


def _select(summary, **match):
    return [c for c in summary["cells"] if all(c[k] == v for k, v in match.items())]


def primary_criterion(summary, baseline_models):
    """`hold10` unless a baseline loses more than a quarter of its home success under it."""
    for platform, policy_id, arm, train_seed in baseline_models:
        for cell in _select(summary, platform=platform, policy_id=policy_id, arm=arm,
                            train_seed=train_seed, kind="home"):
            if cell["success_first"] and cell["success_hold10"] < 0.75 * cell["success_first"]:
                return "first"
    return "hold10"


def max_shift(summary, platform, kind="goal"):
    """Largest shift of one kind evaluated on a platform (by design free of tolerance overlap)."""
    shifts = [c["shift"] for c in summary["cells"] if c["platform"] == platform and c["kind"] == kind]
    return max(shifts) if shifts else None


def gate_diagnosis(summary, platform, shift, criterion, gate="G1", primary=None):
    """Does an untreated policy ignore a displaced goal? Judged at the largest goal-only shift."""
    verdicts = {}
    models = sorted({(c["policy_id"], c["arm"], c["train_seed"]) for c in summary["cells"]
                     if c["platform"] == platform}, key=repr)
    for policy_id, arm, train_seed in models:
        pick = dict(platform=platform, policy_id=policy_id, arm=arm, train_seed=train_seed)
        home = _select(summary, kind="home", **pick)
        goal = _select(summary, kind="goal", shift=shift, **pick)
        gain = [g["tracking_gain"] for g in summary["gains"]
                if all(g[k] == v for k, v in pick.items()) and g["shift"] == shift]
        if not home or not goal or not gain:
            verdicts[policy_id] = {"verdict": "MISSING"}
            continue
        n = sum(c["n"] for c in goal)
        follow = sum(c[f"follow_{criterion}"] for c in goal) / n if n else float("nan")
        home_rate = _rate(home[0], "success_first")
        if home_rate < 0.5 or follow > 0.20 or gain[0] > 0.40:
            verdict = "FAIL"
        elif follow <= 0.10 and gain[0] <= 0.20:
            verdict = "PASS"
        elif follow <= 0.15 and gain[0] <= 0.30:
            verdict = "PASS_NEAR_THRESHOLD"
        else:
            verdict = "AMBIGUOUS"
        verdicts[policy_id] = {"verdict": verdict, "home_first": round(home_rate, 4),
                               "follow": round(follow, 4), "tracking_gain": gain[0], "n": n}
    if primary is not None:  # one named policy decides; the others are reported
        overall = verdicts.get(primary, {"verdict": "MISSING"})["verdict"]
    else:
        values = {v["verdict"] for v in verdicts.values()}
        overall = ("MISSING" if not values or "MISSING" in values else "FAIL" if "FAIL" in values
                   else "AMBIGUOUS" if "AMBIGUOUS" in values
                   else "PASS_NEAR_THRESHOLD" if "PASS_NEAR_THRESHOLD" in values else "PASS")
    return {"gate": gate, "platform": platform, "shift": shift, "criterion": criterion,
            "overall": overall, "policies": verdicts}


def gate_g2(summary, policy_id="ACT", arm="ACT-ABS-HOME"):
    """Arm baseline competence: mean home success >= 0.70 and every seed >= 0.60 (first hit)."""
    cells = _select(summary, platform="so100_mujoco", policy_id=policy_id, arm=arm, kind="home")
    rates = {str(c["train_seed"]): round(_rate(c, "success_first"), 4) for c in cells}
    if len(rates) < 3:
        return {"gate": "G2", "overall": "MISSING", "seeds": rates}
    mean = sum(rates.values()) / len(rates)
    if mean >= 0.70 and min(rates.values()) >= 0.60:
        overall = "PASS"
    elif mean < 0.60:
        overall = "FAIL"
    else:
        overall = "AMBIGUOUS"
    return {"gate": "G2", "overall": overall, "mean_home_first": round(mean, 4), "seeds": rates}


def gate_g3(summary, platform, policy_id, control_arm, remedy_arm, shift, criterion, kind="goal"):
    """Remedy effect on the primary endpoint, paired by training seed."""
    def per_seed(arm, cell_kind, field, cell_shift):
        out = {}
        for c in _select(summary, platform=platform, policy_id=policy_id, arm=arm, kind=cell_kind):
            if c["shift"] == cell_shift:
                out.setdefault(c["train_seed"], [0, 0])
                out[c["train_seed"]][0] += c[field]
                out[c["train_seed"]][1] += c["n"]
        return {s: k / n for s, (k, n) in out.items() if n}

    follow_c = per_seed(control_arm, kind, f"follow_{criterion}", shift)
    follow_r = per_seed(remedy_arm, kind, f"follow_{criterion}", shift)
    home_c = per_seed(control_arm, "home", f"success_{criterion}", 0.0)
    home_r = per_seed(remedy_arm, "home", f"success_{criterion}", 0.0)
    seeds = sorted(set(follow_c) & set(follow_r) & set(home_c) & set(home_r), key=repr)
    if len(seeds) < 3:
        return {"gate": "G3", "remedy": remedy_arm, "kind": kind, "overall": "MISSING"}
    diffs = [follow_r[s] - follow_c[s] for s in seeds]
    home = [home_r[s] - home_c[s] for s in seeds]
    mean, home_mean = sum(diffs) / len(diffs), sum(home) / len(home)
    same_sign = all(d > 0 for d in diffs)
    if mean >= 0.20 and home_mean >= -0.05 and same_sign:
        overall = "EFFECTIVE"
    elif mean >= 0.10 and sum(d > 0 for d in diffs) >= 2:
        overall = "PARTIAL"
    else:
        overall = "NONE"
    return {"gate": "G3", "remedy": remedy_arm, "control": control_arm, "kind": kind, "shift": shift,
            "criterion": criterion, "overall": overall, "mean_follow_diff": round(mean, 4),
            "per_seed_follow_diff": [round(d, 4) for d in diffs],
            "mean_home_diff": round(home_mean, 4)}
