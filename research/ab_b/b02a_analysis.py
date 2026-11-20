"""Independent arithmetic and integrity checks for the B02a paired screen."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re
import struct


ARMS = ("ddim25", "fte6")
OUTCOMES = {"SUCCESS": 1, "TIMEOUT": 0, "ACTION_OUT_OF_ENVELOPE": 0}
MISSING = ("INELIGIBLE_INITIAL", "TECHNICAL_UNKNOWN", "NOT_RUN")
EPISODE_STATUSES = (*OUTCOMES, *MISSING)
SAMPLE_STATUSES = ("COMPLETE", "CUT_UNAVAILABLE", "TECHNICAL_UNKNOWN", "NOT_RUN")
CAPS = {"controls": 48_000, "teacher_queries": 4_040, "teacher_nfe": 101_000}
COST_FIELDS = (*CAPS, "physics_steps", "fte_queries", "resets", "optimizer_updates")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def caps(contract):
    return dict(CAPS, teacher_nfe=101024) if contract.get("teacher_backend") == "cuda_graph_unet" else CAPS.copy()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    return isinstance(value, str) and SHA256_PATTERN.fullmatch(value) is not None


def _integer(value):
    return type(value) is int and value >= 0


def _xy(value):
    return (isinstance(value, list) and len(value) == 2
            and all(type(item) in (int, float) and math.isfinite(item) for item in value))


def _plan(contract):
    _require(_digest(contract["contract_id"]), "invalid contract ID")
    if contract.get("schema") in ("ab-b-b02a-frozen-v1", "ab-b-b02a-graph-frozen-v1"):
        raw = {key: value for key, value in contract.items() if key != "contract_id"}
        identity = sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        _require(identity == contract["contract_id"], "frozen B02a contract bytes differ")
    lower, upper = contract["action_bounds_m"]
    _require(_xy(lower) and _xy(upper) and all(x < y for x, y in zip(lower, upper)),
             "invalid physical action envelope")
    roots = {}
    for item in contract["roots"]:
        root = item["id"]
        _require(isinstance(root, str) and root and root not in roots, "invalid or duplicate planned root")
        _require(_integer(item["shard"]) and _integer(item["reset_seed"]), f"{root}: invalid shard or reset seed")
        _require(item["arm_order"] in [list(ARMS), list(reversed(ARMS))], f"{root}: invalid arm order")
        seeds = item["sample_seeds"]
        if item["draw_at_step"] is None:
            _require(seeds == [], f"{root}: no RNG seeds allowed on unsampled roots")
        else:
            _require(item["draw_at_step"] == 120 and len(seeds) == 4
                     and all(_integer(seed) and seed < 2**63 for seed in seeds)
                     and len(set(seeds)) == 4, f"{root}: invalid frozen RNG draw plan")
        roots[root] = item
    _require(len(roots) == len({item["reset_seed"] for item in roots.values()}) == 24,
             "expected 24 unique planned roots and reset seeds")
    _require(sum(bool(item["sample_seeds"]) for item in roots.values()) == 8, "expected eight planned RNG cuts")
    return roots


def _indexed_results(contract, roots, shard_results):
    episodes, samples = {}, {}
    seen_shards = set()
    shards = {root["shard"] for root in roots.values()}
    for result in shard_results:
        shard = result["shard"]
        _require(result["contract_id"] == contract["contract_id"] and _integer(shard)
                 and shard in shards and shard not in seen_shards, "foreign or duplicate shard result")
        seen_shards.add(shard)
        for row in result["episodes"]:
            root, arm = row["root_id"], row["arm"]
            _require(root in roots and roots[root]["shard"] == shard and arm in ARMS,
                     "unplanned episode row or shard")
            _require((root, arm) not in episodes, "duplicate episode row")
            episodes[root, arm] = row
        for row in result["samples"]:
            root = row["root_id"]
            _require(root in roots and roots[root]["shard"] == shard and roots[root]["sample_seeds"],
                     "unplanned RNG cut or shard")
            _require(root not in samples, "duplicate RNG cut row")
            samples[root] = row
    return episodes, samples, sorted(shards - seen_shards)


def _check_episode(row):
    root, arm, status = row["root_id"], row["arm"], row["status"]
    _require(status in EPISODE_STATUSES, f"{root}/{arm}: invalid episode status")
    for key in ("physical_root_sha256", "trace_sha256"):
        value = row.get(key)
        _require(value is None or _digest(value), f"{root}/{arm}: invalid {key}")
    for key in ("controls", "queries", "nfe"):
        value = row.get(key)
        _require(value is None or _integer(value), f"{root}/{arm}: invalid {key}")
    controls, queries, nfe = (row.get(key) for key in ("controls", "queries", "nfe"))
    _require(controls is None or controls <= 1000, f"{root}/{arm}: episode cap exceeded")
    if status in OUTCOMES:
        _require(_digest(row.get("physical_root_sha256")) and _digest(row.get("trace_sha256"))
                 and all(_integer(value) for value in (controls, queries, nfe)),
                 f"{root}/{arm}: valid outcome lacks identity or cost")
        if status == "ACTION_OUT_OF_ENVELOPE":
            _require(controls < 1000 and queries == controls // 6 + 1,
                     f"{root}/{arm}: invalid H6 refusal cost")
        else:
            _require(1 <= controls <= 1000 and queries == (controls + 5) // 6
                     and (status != "TIMEOUT" or controls == 1000), f"{root}/{arm}: invalid H6 terminal cost")
        _require(nfe == (25 * queries if arm == "ddim25" else 0), f"{root}/{arm}: invalid NFE")
    if status == "NOT_RUN":
        _require(not any((controls, queries, nfe)), f"{root}/{arm}: NOT_RUN carried execution cost")


def _cost_map(values):
    return isinstance(values, dict) and all(_integer(values.get(key)) for key in COST_FIELDS)


def _accounting(contract, shard_results):
    """Compare worker reservations against the emitted rows without replaying any attempt."""
    total, issues, supplied = Counter(), [], []
    graph = contract.get("teacher_backend") == "cuda_graph_unet"
    preparation_total = 0
    shard_caps = {item["id"]: item["limits"] for item in contract.get("shards", [])
                  if "id" in item and "limits" in item}
    for result in shard_results:
        shard = result["shard"]
        if result.get("pending") is not None:
            issues.append({"shard": shard, "issue": "pending_reservation"})
        if "automatic_replay" in result and result["automatic_replay"] is not False:
            issues.append({"shard": shard, "issue": "automatic_replay_not_false"})
        if result.get("failure") is not None:
            issues.append({"shard": shard, "issue": "shard_worker_failure"})
        counts = result.get("counts")
        if not counts:
            issues.append({"shard": shard, "issue": "attempted_counters_unavailable"})
            continue
        supplied.append(shard)
        _require(_cost_map(counts), f"shard {shard}: malformed attempted counters")
        total.update({key: counts[key] for key in COST_FIELDS})
        preparation = counts.get("teacher_preparation_nfe", 0)
        if graph:
            _require(_integer(preparation) and preparation in (0, 4), "invalid graph preparation reservation")
            preparation_total += preparation
            if counts["teacher_queries"] and preparation != 4:
                issues.append({"shard": shard, "issue": "missing_graph_preparation"})
        else:
            _require(preparation == 0, "legacy screen cannot contain graph preparation")
        if (counts["physics_steps"] != 50 * counts["controls"]
                or counts["teacher_nfe"] != 25 * counts["teacher_queries"] + preparation
                or counts["optimizer_updates"] != 0):
            issues.append({"shard": shard, "issue": "attempted_counter_invariants"})
        if any(counts[key] > cap for key, cap in shard_caps.get(shard, {}).items() if key in COST_FIELDS):
            issues.append({"shard": shard, "issue": "shard_budget_exceeded"})
        sample_draws = {row["root_id"]: len(row.get("draws", [])) for row in result["samples"]}
        minimum, attempts = Counter(), Counter()
        for row in result["episodes"]:
            queries = row.get("queries") or 0
            controls = row.get("controls") or 0
            draws = sample_draws.get(row["root_id"], 0) if row["arm"] == "fte6" else 0
            row_preparation = row.get("teacher_preparation_nfe", 0)
            _require(_integer(row_preparation) and row_preparation in ((0, 4) if graph else (0,)),
                     "invalid episode graph preparation")
            expected = dict(controls=controls, physics_steps=50 * controls,
                            teacher_queries=(queries if row["arm"] == "ddim25" else 0) + draws,
                            teacher_nfe=(row.get("nfe") or 0) + 25 * draws + row_preparation,
                            fte_queries=queries if row["arm"] == "fte6" else 0,
                            resets=int(row["status"] in (*OUTCOMES, "INELIGIBLE_INITIAL")),
                            optimizer_updates=0)
            minimum.update(expected)
            if "attempts" not in row:
                continue
            values = row["attempts"]
            _require(_cost_map(values), f"shard {shard}: malformed episode reservation counters")
            if graph and values.get("teacher_preparation_nfe") != row_preparation:
                issues.append({"shard": shard, "issue": "graph_preparation_attempt_mismatch"})
            attempts.update({key: values[key] for key in COST_FIELDS})
            if (any(values[key] < expected[key] for key in COST_FIELDS)
                    or (row["status"] != "TECHNICAL_UNKNOWN"
                        and any(values[key] != expected[key] for key in COST_FIELDS))):
                issues.append({"shard": shard, "root_id": row["root_id"], "arm": row["arm"],
                               "issue": "episode_attempt_mismatch"})
        all_attempts_present = all("attempts" in row for row in result["episodes"])
        if graph and sum(row.get("teacher_preparation_nfe", 0) for row in result["episodes"]) != preparation:
            issues.append({"shard": shard, "issue": "graph_preparation_row_mismatch"})
        all_rows_known = all(row["status"] != "TECHNICAL_UNKNOWN" for row in result["episodes"])
        if (any(counts[key] < minimum[key] for key in COST_FIELDS)
                or (all_attempts_present and any(counts[key] != attempts[key] for key in COST_FIELDS))
                or (all_rows_known and any(counts[key] != minimum[key] for key in COST_FIELDS))):
            issues.append({"shard": shard, "issue": "shard_attempt_mismatch"})
    if any(total[key] > cap for key, cap in caps(contract).items()):
        issues.append({"issue": "combined_attempted_budget_exceeded"})
    result = {"shards_with_attempted_counts": supplied,
            "attempted_costs": {key: total[key] for key in COST_FIELDS} if supplied else None,
            "issues": issues}
    if graph:
        result["teacher_preparation_nfe"] = preparation_total
    return result


def _range(outcome):
    return (0, 1) if outcome is None else (outcome, outcome)


def _wilson(successes, n):
    if not n:
        return None
    z = 1.959963984540054
    rate = successes / n
    denominator = 1 + z**2 / n
    center = (rate + z**2 / (2 * n)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _paired_bootstrap(wins, losses, n):
    """Percentiles of the empirical root-pair bootstrap, evaluated without random draws."""
    if not n:
        return None
    weights = {-1: losses, 0: n - wins - losses, 1: wins}
    distribution = {0: 1}
    for _ in range(n):
        next_counts = Counter()
        for subtotal, count in distribution.items():
            for difference, weight in weights.items():
                next_counts[subtotal + difference] += count * weight
        distribution = next_counts
    threshold = n**n
    cumulative, quantiles = 0, []
    for subtotal, count in sorted(distribution.items()):
        cumulative += count
        if not quantiles and 40 * cumulative >= threshold:
            quantiles.append(subtotal / n)
        if 40 * cumulative >= 39 * threshold:
            return [*quantiles, subtotal / n]


def _distance(left, right):
    distances = [math.hypot(x[0] - y[0], x[1] - y[1]) for x, y in zip(left, right)]
    return math.sqrt(math.fsum(distance**2 for distance in distances) / 6), max(distances)


def _check_sample(root, plan, row, physical, bounds):
    status = row["status"]
    _require(status in SAMPLE_STATUSES, f"{root}: invalid RNG cut status")
    draws = row.get("draws", [])
    _require(row.get("step") in (None, plan["draw_at_step"]), f"{root}: RNG cut off the planned step")
    _require(status in ("COMPLETE", "TECHNICAL_UNKNOWN") or not draws, f"{root}: draws from unavailable cut")
    _require(isinstance(draws, list) and len(draws) <= 4, f"{root}: invalid RNG draw list")
    if status == "COMPLETE":
        _require(len(draws) == 4 and row.get("step") == plan["draw_at_step"], f"{root}: incomplete RNG cut")
    if status == "COMPLETE" or draws:
        _require(all(_digest(row.get(key)) for key in
                     ("physical_root_sha256", "observation_sha256", "integration_sha256")),
                 f"{root}: RNG cut lacks native state or observation identity")
        _require(physical is None or row["physical_root_sha256"] == physical, f"{root}: RNG cut root differs")
    lower, upper = bounds
    legal_draws, draw_summaries = [], []
    seen_seeds = set()
    for draw in draws:
        seed, raw = draw["seed"], draw["raw"]
        _require(_integer(seed) and seed in plan["sample_seeds"] and seed not in seen_seeds,
                 f"{root}: unplanned or duplicate RNG seed")
        seen_seeds.add(seed)
        _require(isinstance(raw, list) and len(raw) == 16 and all(_xy(xy) for xy in raw),
                 f"{root}: invalid finite physical DDIM25 chunk")
        raw_bytes = struct.pack("<32f", *(value for xy in raw for value in xy))
        served_bytes = raw_bytes[8:56]
        block = list(struct.iter_unpack("<2f", served_bytes))
        legal = all(all(lo <= x <= hi for x, lo, hi in zip(xy, lower, upper)) for xy in block)
        _require(sha256(raw_bytes).hexdigest() == draw["raw_sha256"] and legal is draw["legal"],
                 f"{root}: RNG chunk bytes or envelope status differs")
        served_sha = draw.get("served_sha256")
        _require(served_sha == sha256(served_bytes).hexdigest() or (not legal and served_sha is None),
                 f"{root}: served H6 bytes differ")
        if legal:
            legal_draws.append((seed, block))
        draw_summaries.append({"seed": seed, "legal": legal, "raw_sha256": draw["raw_sha256"],
                               "served_sha256": served_sha})
    mean = [[math.fsum(x[axis] for x in lane) / len(lane) for axis in (0, 1)]
            for lane in zip(*(block for _, block in legal_draws))] if legal_draws else None
    pairs = []
    for (seed_a, block_a), (seed_b, block_b) in combinations(legal_draws, 2):
        rms, maximum = _distance(block_a, block_b)
        pairs.append({"seeds": [seed_a, seed_b], "rms_m": rms, "max_m": maximum})
    return {"root_id": root, "planned_step": plan["draw_at_step"], "status": status,
            "physical_root_sha256": row.get("physical_root_sha256"),
            "observation_sha256": row.get("observation_sha256"),
            "integration_sha256": row.get("integration_sha256"),
            "planned_seeds": plan["sample_seeds"], "draws": draw_summaries,
            "legal_draw_mean_h6_m": mean, "within_cut_legal_pairs": pairs}


def _cut_accounted(cut, fte):
    status, step = cut["status"], cut["planned_step"]
    fte_status, controls = fte["status"], fte.get("controls")
    if status == "CUT_UNAVAILABLE":
        return ((fte_status == "SUCCESS" and controls <= step)
                or (fte_status == "ACTION_OUT_OF_ENVELOPE" and controls < step))
    if status == "COMPLETE" and controls is not None:
        return (controls > step or
                (controls == step and fte_status in ("ACTION_OUT_OF_ENVELOPE", "TECHNICAL_UNKNOWN")))
    return False


def summarize(contract, shard_results):
    """Recompute a compact result from a frozen plan and zero or more exact shard summaries."""
    roots = _plan(contract)
    shard_results = list(shard_results)
    episodes, samples, absent_shards = _indexed_results(contract, roots, shard_results)
    shard_results.sort(key=lambda result: result["shard"])
    counts = {arm: Counter({status: 0 for status in EPISODE_STATUSES}) for arm in ARMS}
    paired = Counter({"both_success": 0, "teacher_only": 0, "student_only": 0, "both_failure": 0})
    cells = {(1, 1): "both_success", (1, 0): "teacher_only", (0, 1): "student_only", (0, 0): "both_failure"}
    costs = Counter({key: 0 for key in CAPS})
    lower = upper = 0
    roots_seen = set(contract.get("forbidden_reset_sha256", []))
    root_rows, cut_rows, unaccounted_cuts = [], [], []
    for root, plan in roots.items():
        by_arm, outcomes, physicals = {}, [], set()
        for arm in ARMS:
            row = episodes.get((root, arm), {"root_id": root, "arm": arm, "status": "NOT_RUN"})
            _check_episode(row)
            status = row["status"]
            counts[arm][status] += 1
            outcomes.append(OUTCOMES.get(status))
            if status in OUTCOMES:
                physicals.add(row["physical_root_sha256"])
            costs["controls"] += row.get("controls") or 0
            if arm == "ddim25":
                costs["teacher_queries"] += row.get("queries") or 0
                costs["teacher_nfe"] += row.get("nfe") or 0
            by_arm[arm] = row
        _require(len(physicals) <= 1 and not physicals & roots_seen, f"{root}: mismatched or reused physical root")
        roots_seen.update(physicals)
        physical = next(iter(physicals), None)
        pair = tuple(outcomes)
        if pair in cells:
            paired[cells[pair]] += 1
        (teacher_lo, teacher_hi), (student_lo, student_hi) = map(_range, pair)
        lower += teacher_lo - student_hi
        upper += teacher_hi - student_lo
        root_rows.append({"root_id": root, "shard": plan["shard"], "reset_seed": plan["reset_seed"],
                          "physical_root_sha256": physical, "episodes": by_arm,
                          "paired_difference": pair[0] - pair[1] if pair in cells else None})
        if plan["sample_seeds"]:
            row = samples.get(root, {"status": "NOT_RUN"})
            cut = _check_sample(root, plan, row, physical, contract["action_bounds_m"])
            cut_rows.append(cut)
            if not _cut_accounted(cut, by_arm["fte6"]):
                unaccounted_cuts.append(root)

    seen_draws = sum(len(row["draws"]) for row in cut_rows)
    costs["teacher_queries"] += seen_draws
    costs["teacher_nfe"] += 25 * seen_draws
    if contract.get("teacher_backend") == "cuda_graph_unet":
        costs["teacher_nfe"] += sum(row.get("teacher_preparation_nfe", 0) for row in episodes.values())
    accounting = _accounting(contract, shard_results)
    if any(costs[key] > cap for key, cap in caps(contract).items()):
        accounting["issues"].append({"issue": "combined_reported_budget_exceeded"})
    win, loss = paired["teacher_only"], paired["student_only"]
    complete, planned, teacher_successes = sum(paired.values()), len(roots), counts["ddim25"]["SUCCESS"]
    reasons = []
    if complete != planned:
        reasons.append("incomplete_pairs")
    if any(counts[arm]["ACTION_OUT_OF_ENVELOPE"] for arm in ARMS):
        reasons.append("episode_action_envelope_refusal")
    if accounting["issues"]:
        reasons.append("attempted_cost_or_reservation_issue")
    if unaccounted_cuts:
        reasons.append("unaccounted_rng_cuts")
    if reasons:
        gate = "INCONCLUSIVE"
    else:
        if teacher_successes < 12:
            reasons.append("teacher_success_below_half")
        if win <= loss:
            reasons.append("no_positive_paired_difference")
        gate = "MISS" if reasons else "PASS"
    discordant = win + loss
    exact = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(win, loss) + 1)) / 2**discordant)
    arm_summary = {}
    for arm, outcomes in counts.items():
        valid = sum(outcomes[status] for status in OUTCOMES)
        successes = outcomes["SUCCESS"]
        arm_summary[arm] = {"status_counts": dict(outcomes), "valid": valid,
                            "success_rate_observed": successes / valid if valid else None,
                            "wilson_95_descriptive": _wilson(successes, valid),
                            "planned_success_rate_bounds": [successes / planned, (successes + planned - valid) / planned]}
    cut_counts = Counter(row["status"] for row in cut_rows)
    means = [row["legal_draw_mean_h6_m"] for row in cut_rows
             if row["status"] == "COMPLETE" and row["legal_draw_mean_h6_m"] is not None]
    between = [_distance(left, right)[0] for left, right in combinations(means, 2)]
    return {
        "contract_id": contract["contract_id"], "missing_shards": absent_shards,
        "teacher_screen": {"status": gate, "reasons": reasons, "minimum_teacher_successes": 12},
        "arms": arm_summary, "roots": root_rows,
        "paired": {"planned": planned, "complete": complete, "cells": dict(paired),
                   "difference_complete": (win - loss) / complete if complete else None,
                   "difference_planned_bounds": [lower / planned, upper / planned],
                   "paired_bootstrap_95_descriptive": _paired_bootstrap(win, loss, complete),
                   "mcnemar_two_sided_descriptive": exact if complete else None},
        "rng": {"planned_cuts": 8, "planned_draws": 32, "observed_draws": seen_draws,
                "cut_counts": {status: cut_counts[status] for status in SAMPLE_STATUSES},
                "unaccounted_cut_roots": unaccounted_cuts,
                "legal_draws": sum(draw["legal"] for row in cut_rows for draw in row["draws"]),
                "cuts": cut_rows,
                "between_complete_cut_means_rms_m": {"pairs": len(between),
                                                     "mean": math.fsum(between) / len(between) if between else None,
                                                     "max": max(between, default=None)}},
        "reported_costs": dict(costs), "accounting": accounting, "caps": caps(contract),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("shards", type=Path, nargs="*")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = summarize(json.loads(args.contract.read_bytes()), [json.loads(path.read_bytes()) for path in args.shards])
    payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
