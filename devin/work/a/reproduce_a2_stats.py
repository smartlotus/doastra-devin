#!/usr/bin/env python3
"""Offline reproduction of registered A2 statistics from bundled compact evidence.

Reads the eight accepted shard journals (reports/ab_a_next/scoped_pilot_s0X/
VERIFICATION.json, `native_journal_audit.branch_outcomes`) plus the registered
analysis (scoped_analysis_cpu_001/FINAL_ANALYSIS.json) and the retrospective
commitment diagnostic (commitment_diagnostic_cpu_001/MECHANISM_RESULT.json),
then recomputes and asserts:

  * the registered normalized branch disposition counts over the expected
    denominator of 129 observed branch cells
    ({SUCCESS: 52, TIMEOUT: 71, ENVELOPE_REFUSAL: 6});
  * the matched diagnostic counts: 43 matched heads / 22 matched roots per
    arm paired against COMPLETE_NEW_PREFIX, with the exact registered
    outcome_pairs tables (pair order: NEW_PREFIX_status/other_arm_status);
  * the primary-stratum restriction: 35 matched heads / 18 matched roots per
    comparator, primary outcome_pairs, 2 opposite-head roots per comparator,
    and the predictor-admission denominators (17 eligible primary roots,
    {tie:16, positive:1}, tie_fraction, strata_with_nonzero, split_support);
  * the six-observation denominator as a consistency identity
    (matched 35 - short_before_six 1 = 34); the identity of the single short
    pair requires raw shared-control journals that are not vendored.

No provider calls, no simulation, standard library only.

Usage:
    python3 devin/work/a/reproduce_a2_stats.py

Writes devin/work/a/reproduction/INPUT_MANIFEST.json and RESULT.json.
Exit code 0 on PASS, 2 on any assertion failure.
"""

import hashlib
import json
import random
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent / "reproduction"

SHARD_GLOB = "reports/ab_a_next/scoped_pilot_s0*/VERIFICATION.json"
PROTOCOL = "plans/20261112_ab_a_next/A2_SCOPED_PILOT_PROTOCOL_001.json"
FINAL_ANALYSIS = "reports/ab_a_next/scoped_analysis_cpu_001/FINAL_ANALYSIS.json"
DIAGNOSTIC = "reports/ab_a_next/commitment_diagnostic_cpu_001/MECHANISM_RESULT.json"
COST_REPORT = "reports/ab_a_next/scoped_analysis_cpu_001/COST_REPORT.json"

# Parent-resolved and invalid cells are not normalized branch outcomes and are
# not vendored as journal rows; they remain inside the planned 192 cells.
NORMALIZED_STATUSES = {"SUCCESS", "TIMEOUT", "ENVELOPE_REFUSAL"}
REFERENCE_ARM = "COMPLETE_NEW_PREFIX"
COMPARED_ARMS = ("NEW_FIRST_ACTION_ONLY", "COMPLETE_OLD_TAIL")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    inputs = [
        (PROTOCOL, "frozen A2 prospective protocol (root/stratum bindings)"),
        (FINAL_ANALYSIS, "registered scoped analysis result"),
        (DIAGNOSTIC, "registered commitment diagnostic result"),
        (COST_REPORT, "registered shard cost report"),
    ]
    shard_paths = sorted(ROOT.glob(SHARD_GLOB))
    inputs += [(str(p.relative_to(ROOT)), f"accepted shard journal s{p.parent.name[-2:]}") for p in shard_paths]

    manifest = {
        "schema": "devin-a-reproduction-input-manifest-v1",
        "generated_by": "devin/work/a/reproduce_a2_stats.py",
        "inputs": [
            {"path": rel, "role": role, "bytes": (ROOT / rel).stat().st_size, "sha256": sha256(ROOT / rel)}
            for rel, role in inputs
        ],
    }

    protocol = json.loads((ROOT / PROTOCOL).read_text())
    final = json.loads((ROOT / FINAL_ANALYSIS).read_text())
    diag = json.loads((ROOT / DIAGNOSTIC).read_text())

    # --- aggregate bundled branch journal rows -------------------------------
    shard_jsons = [json.loads(p.read_text()) for p in shard_paths]
    rows = []
    for v in shard_jsons:
        rows.extend(v["native_journal_audit"]["branch_outcomes"])

    normalized = [r for r in rows if r["status"] in NORMALIZED_STATUSES]
    dispositions = dict(Counter(r["status"] for r in normalized))

    by_arm = {
        arm: {(r["root_id"], r["head"]): r["status"] for r in normalized if r["arm"] == arm}
        for arm in {r["arm"] for r in rows}
    }
    new = by_arm[REFERENCE_ARM]

    matched = {}
    for arm in COMPARED_ARMS:
        other = by_arm[arm]
        keys = set(other) & set(new)
        matched[arm] = {
            "matched_heads": len(keys),
            "matched_roots": len({k[0] for k in keys}),
            # Diagnostic convention: "COMPLETE_NEW_PREFIX status / other arm status".
            "outcome_pairs": dict(Counter(f"{new[k]}/{other[k]}" for k in keys)),
        }

    # --- primary-stratum restriction -------------------------------------------
    # A head's cut was ELIGIBLE iff all three arms have normalized outcome rows
    # (every vendored head has complete coverage; registered ELIGIBLE cuts = 43).
    # Predictor-gate eligibility: protocol primary_eligible root with both heads
    # fully covered. Root label = label_class(mean(NEW_y - OLD_y) over heads),
    # BRANCH_Y = SUCCESS:1 else 0, per research/ab_a_next/full_prefix_analysis.py.
    HEADS = (6101, 6102)
    BRANCH_Y = {"SUCCESS": 1, "TIMEOUT": 0, "ENVELOPE_REFUSAL": 0}
    coverage = Counter((r["root_id"], r["head"]) for r in normalized)
    eligible_heads = sum(1 for v in coverage.values() if v == len(protocol["arms"]))

    primary_roots = [r for r in protocol["roots"] if r["primary_eligible"]]
    new_y = {(r["root_id"], r["head"]): BRANCH_Y[r["status"]]
             for r in normalized if r["arm"] == REFERENCE_ARM}
    old_y = {(r["root_id"], r["head"]): BRANCH_Y[r["status"]]
             for r in normalized if r["arm"] == "COMPLETE_OLD_TAIL"}

    label_counts, split_support, nonzero_strata = Counter(), Counter(), set()
    for r in primary_roots:
        if not all((r["root_id"], h) in new_y and (r["root_id"], h) in old_y for h in HEADS):
            continue
        delta = sum(new_y[(r["root_id"], h)] - old_y[(r["root_id"], h)] for h in HEADS) / 2
        cat = "positive" if delta > 0 else "negative" if delta < 0 else "tie"
        label_counts[cat] += 1
        split_support.setdefault(r["split"], Counter())[cat] += 1
        if cat in ("positive", "negative"):
            nonzero_strata.add((r["nominal_time_epoch"], r["old_age"]))
    eligible_primary = sum(label_counts.values())

    # Recompute the predictor_admission predicates offline (scoped_pilot_analysis
    # gate()): thresholds from the protocol; `identified` holds when every head
    # cut has a known final status (registered cut_dispositions covers all 64
    # heads with no UNKNOWN/NOT_RUN) and every fully-covered head has non-None
    # arm values — guaranteed by the 3-arm coverage proxy already verified.
    rules = protocol["predictor_admission"]
    reg_cuts = diag["cut_dispositions"]
    identified = (sum(reg_cuts.values()) == 64
                  and "UNKNOWN" not in reg_cuts and "NOT_RUN" not in reg_cuts)
    admission_checks = {
        "eligible_primary_roots": eligible_primary >= rules["minimum_eligible_primary_roots"],
        "nonzero_root_labels": label_counts["positive"] + label_counts["negative"] >= rules["minimum_nonzero_root_labels"],
        "strata_with_nonzero": len(nonzero_strata) >= rules["minimum_strata_with_nonzero"],
        "maximum_tie_fraction": label_counts["tie"] / eligible_primary <= rules["maximum_tie_fraction"],
        "positive_root_labels": label_counts["positive"] >= rules["minimum_positive_root_labels"],
        "negative_root_labels": label_counts["negative"] >= rules["minimum_negative_root_labels"],
        "fit_positive": split_support["fit"]["positive"] >= rules["fit_minimum_positive"],
        "fit_negative": split_support["fit"]["negative"] >= rules["fit_minimum_negative"],
        "validation_positive": split_support["validation"]["positive"] >= rules["validation_minimum_positive"],
        "validation_negative": split_support["validation"]["negative"] >= rules["validation_minimum_negative"],
        "all_primary_branch_statuses_identified": identified,
    }

    # Cost report reconciliation: shard budget counters and archive receipts.
    cost = json.loads((ROOT / COST_REPORT).read_text())
    shard_budget = Counter()
    for v in shard_jsons:
        shard_budget.update(v["budget"]["counts"])

    prim_ids = {r["root_id"] for r in primary_roots}
    new_p = {k: v for k, v in new.items() if k[0] in prim_ids}
    primary = {}
    for arm in COMPARED_ARMS:
        other = {k: v for k, v in by_arm[arm].items() if k[0] in prim_ids}
        keys = set(other) & set(new_p)
        signs = {}
        for k in keys:
            signs.setdefault(k[0], []).append(int(new_p[k] == "SUCCESS") - int(other[k] == "SUCCESS"))
        primary[arm] = {
            "matched_heads": len(keys),
            "matched_roots": len({k[0] for k in keys}),
            "outcome_pairs": dict(Counter(f"{new_p[k]}/{other[k]}" for k in keys)),
            "roots_with_opposite_head_outcomes": sum(
                -1 in s and 1 in s for s in signs.values()),
        }

    # --- expected registered values -------------------------------------------
    expected_dispositions = final["branch_dispositions"]
    expected_denominator = final["observed_normalized_branch_cells"]
    registered = diag["all_strata"]

    checks = [
        ("shard journals present", len(shard_paths) == 8, f"{len(shard_paths)}/8"),
        ("planned roots", len(protocol["roots"]) == 32, len(protocol["roots"])),
        ("planned branch cells", len(protocol["roots"]) * len(protocol["heads"]) * len(protocol["arms"]) == 192,
         len(protocol["roots"]) * len(protocol["heads"]) * len(protocol["arms"])),
        ("normalized denominator == 129", len(normalized) == expected_denominator == 129, len(normalized)),
        ("dispositions match registered", dispositions == expected_dispositions,
         f"{dispositions} vs {expected_dispositions}"),
        ("normalized cells are 43 per arm", all(len(v) == 43 for v in by_arm.values()),
         {a: len(v) for a, v in by_arm.items()}),
    ]
    for arm in COMPARED_ARMS:
        reg = registered[arm]
        got = matched[arm]
        checks.append(
            (f"{arm} matched heads/roots",
             got["matched_heads"] == reg["matched_heads"] == 43
             and got["matched_roots"] == reg["matched_roots"] == 22,
             f"{got['matched_heads']}h/{got['matched_roots']}r"))
        checks.append(
            (f"{arm} outcome_pairs match diagnostic",
             got["outcome_pairs"] == reg["outcome_pairs"],
             f"{got['outcome_pairs']} vs {reg['outcome_pairs']}"))

    # Primary-stratum restricted statistics (MECHANISM_RESULT 'primary' block
    # and FINAL_ANALYSIS 'predictor_admission').
    reg_primary = diag["primary"]
    reg_gate = final["predictor_admission"]
    checks += [
        ("complete-coverage heads == 43 ELIGIBLE cuts",
         eligible_heads == 43, eligible_heads),
        ("eligible primary roots == 17", eligible_primary == reg_gate["eligible_primary_roots"] == 17,
         eligible_primary),
        ("excluded primary roots == 7",
         len(primary_roots) - eligible_primary == reg_gate["excluded_primary_roots"] == 7,
         len(primary_roots) - eligible_primary),
        ("root label counts {tie:16, positive:1}",
         dict(label_counts) == reg_gate["root_label_counts"], dict(label_counts)),
        ("tie fraction", abs(label_counts["tie"] / eligible_primary - reg_gate["tie_fraction"]) < 1e-12,
         label_counts["tie"] / eligible_primary),
        ("strata with nonzero labels == 1", len(nonzero_strata) == reg_gate["strata_with_nonzero"] == 1,
         sorted(nonzero_strata)),
        ("split support", {k: dict(v) for k, v in split_support.items()} == reg_gate["split_support"],
         {k: dict(v) for k, v in split_support.items()}),
        # predictor_admission checks: every predicate recomputed offline from
        # protocol thresholds + reproduced gate quantities, per
        # research/ab_a_next/scoped_pilot_analysis.py gate(). `identified`
        # uses the registered cut_dispositions (64 heads, all known final
        # statuses) plus complete coverage implying non-None values.
        ("admission checks recomputed",
         admission_checks == reg_gate["checks"], admission_checks),
        ("admission failed_conditions",
         [k for k, v in admission_checks.items() if not v]
         == reg_gate["failed_conditions"],
         [k for k, v in admission_checks.items() if not v]),
        ("admission decision status",
         ("A3_PREPARATION_ADMITTED" if all(admission_checks.values())
          else "CURRENT_FULL_PREFIX_LEARNING_VERSION_CLOSED")
         == reg_gate["status"], reg_gate["status"]),
        ("admission thresholds unchanged",
         reg_gate["thresholds"] == protocol["predictor_admission"],
         reg_gate["thresholds"]),
        ("cost report counts == shard budget sums",
         dict(shard_budget) == cost["counts"], dict(shard_budget)),
        ("cost report archive receipts == shard durable receipts",
         all(a["archive"] == shard_jsons[a["shard"] - 1]["durable"]
             and a["shard"] == shard_jsons[a["shard"] - 1]["shard"]
             for a in cost["archives"]),
         [a["archive"]["sha256"][:12] for a in cost["archives"]]),
    ]
    for arm in COMPARED_ARMS:
        reg = reg_primary[arm]
        got = primary[arm]
        checks.append(
            (f"primary {arm} matched heads/roots",
             got["matched_heads"] == reg["matched_heads"] == 35
             and got["matched_roots"] == reg["matched_roots"] == 18,
             f"{got['matched_heads']}h/{got['matched_roots']}r"))
        checks.append(
            (f"primary {arm} outcome_pairs",
             got["outcome_pairs"] == reg["outcome_pairs"],
             f"{got['outcome_pairs']} vs {reg['outcome_pairs']}"))
        checks.append(
            (f"primary {arm} opposite-head roots",
             got["roots_with_opposite_head_outcomes"] == reg["roots_with_opposite_head_outcomes"] == 2,
             got["roots_with_opposite_head_outcomes"]))
        # Six-observation denominator as a consistency identity: the diagnostic's
        # aligned_counts['6'] = matched - short_before_six. Which pair is short
        # needs raw shared-control journals (not vendored).
        short = sum(reg["short_before_six_pairs"].values())
        checks.append(
            (f"primary {arm} six-observation identity 35-1=34",
             got["matched_heads"] - short == reg["aligned_counts"]["6"]["heads"] == 34
             and reg["aligned_counts"]["6"]["roots"] == 18,
             f"{got['matched_heads']}-{short}={got['matched_heads']-short}"))

    # --- per-stratum matched tables + root-cluster bootstrap -------------------
    # Mirrors research/ab_a_next/full_prefix_analysis.py + prospective_strata.py:
    # cluster = one planned root with both heads and all branch outcomes;
    # eligibility 'excluded' when a head lacks all-3 coverage (0 unknown
    # registered); root bounds per prospective_strata.root_success_bounds;
    # stratum/overall means in Fraction arithmetic; strata ordered
    # EPOCHS x AGES = (24,1) (24,2) (24,3) (120,1) (120,2) (120,3).
    EPOCHS, AGES = (24, 120), (1, 2, 3)
    ALL_STRATA = [(e, a) for e in EPOCHS for a in (1, 2, 3, 5)]
    COMPARATORS = {"primary": "COMPLETE_OLD_TAIL", "sequence_vs_first": "NEW_FIRST_ACTION_ONLY"}

    def bounds_for(root_id, comparator_arm):
        lo = hi = Fraction(0)
        for h in HEADS:
            yn = BRANCH_Y.get(by_arm[REFERENCE_ARM].get((root_id, h)))
            yo = BRANCH_Y.get(by_arm[comparator_arm].get((root_id, h)))
            lo += ((0 if yn is None else yn) - (1 if yo is None else yo)) / 2
            hi += ((1 if yn is None else yn) - (0 if yo is None else yo)) / 2
        return lo, hi

    def lab(value):
        return "unknown" if value is None else (
            "positive" if value > 0 else "negative" if value < 0 else "tie")

    groups = []          # six primary strata, EPOCHS x AGES order
    strata_report = []   # per-stratum matched tables for RESULT.json (all 8)
    reg_strata = diag["strata"]
    reg_final_strata = final["statistics"]["strata"]
    for epoch, age in ALL_STRATA:
        roots = [r for r in protocol["roots"]
                 if (r["nominal_time_epoch"], r["old_age"]) == (epoch, age)]
        clusters = []
        stratum_rows = {"stratum": f"{epoch}/{age}", "planned_roots": len(roots),
                        "primary_eligible": age <= 3}
        support = {name: {"exact_root_labels": Counter(),
                          "head_labels": {str(h): Counter() for h in HEADS},
                          "opposite_head_signs": 0}
                   for name in COMPARATORS}
        stratum_bounds = {}
        for r in roots:
            rid = r["root_id"]
            eligible = all((rid, h) in new_y and (rid, h) in old_y
                           and (rid, h) in by_arm["NEW_FIRST_ACTION_ONLY"] for h in HEADS)
            cluster = {"root_id": rid,
                       "eligibility": "eligible" if eligible else "excluded"}
            if eligible:
                for name, arm in COMPARATORS.items():
                    cluster[name] = bounds_for(rid, arm)
                    lo, hi = cluster[name]
                    point = lo if lo == hi else None
                    support[name]["exact_root_labels"][lab(point)] += 1
                    signs = set()
                    for h in HEADS:
                        nv = new_y.get((rid, h))
                        ov = BRANCH_Y.get(by_arm[arm].get((rid, h)))
                        cat = lab(None if nv is None or ov is None else nv - ov)
                        support[name]["head_labels"][str(h)][cat] += 1
                        signs.add(cat)
                    if {"positive", "negative"} <= signs:
                        support[name]["opposite_head_signs"] += 1
            clusters.append(cluster)
        if age <= 3:
            groups.append(clusters)
        stratum_rows["root_eligibility"] = dict(
            Counter(c["eligibility"] for c in clusters))
        for name in COMPARATORS:
            req = [c[name] for c in clusters if c["eligibility"] == "eligible"]
            opt = stratum_rows["root_eligibility"].get("eligibility_unknown", 0)
            if req:
                lo = sum(Fraction(b[0]) for b in req) - opt
                hi = sum(Fraction(b[1]) for b in req) + opt
                den = len(req) + opt
                lb, ub = lo / den, hi / den
                stratum_bounds[name] = {"lower": float(lb), "upper": float(ub),
                                        "point": float(lb) if lb == ub else None}
            else:
                stratum_bounds[name] = {"lower": None, "upper": None, "point": None}
        stratum_rows["label_support"] = {
            name: {"exact_root_labels": dict(v["exact_root_labels"]),
                   "head_labels": {h: dict(c) for h, c in v["head_labels"].items()},
                   "opposite_head_signs": v["opposite_head_signs"]}
            for name, v in support.items()}
        for name in COMPARATORS:
            stratum_rows[name] = stratum_bounds[name]
        # Per-stratum dispositions: ELIGIBLE cuts and normalized branch cells
        # are derivable; the non-ELIGIBLE head identities are not vendored.
        covered = {(r["root_id"], h) for r in roots for h in HEADS
                   if coverage.get((r["root_id"], h), 0) == len(protocol["arms"])}
        stratum_rows["cut_eligible"] = len(covered)
        stratum_rows["cut_non_eligible"] = len(roots) * len(HEADS) - len(covered)
        stratum_rows["branch_normalized"] = dict(
            sorted(Counter(normalized_row["status"]
                           for normalized_row in normalized
                           if (normalized_row["root_id"], normalized_row["head"]) in covered).items()))
        stratum_rows["branch_non_normalized_cells"] = (
            stratum_rows["cut_non_eligible"] * len(protocol["arms"]))
        for arm in COMPARED_ARMS:
            other = {k: v for k, v in by_arm[arm].items() if k[0] in {c["root_id"] for c in clusters}}
            nwp = {k: v for k, v in new.items() if k[0] in {c["root_id"] for c in clusters}}
            keys = set(other) & set(nwp)
            signs = {}
            for k in keys:
                signs.setdefault(k[0], []).append(
                    int(nwp[k] == "SUCCESS") - int(other[k] == "SUCCESS"))
            stratum_rows[arm] = {
                "matched_heads": len(keys),
                "matched_roots": len({k[0] for k in keys}),
                "outcome_pairs": dict(Counter(f"{nwp[k]}/{other[k]}" for k in keys)),
                "roots_with_opposite_head_outcomes": sum(
                    -1 in s and 1 in s for s in signs.values()),
            }
        strata_report.append(stratum_rows)

    def mean_bounds(bounds_list, optional=0):
        required = [b for b in bounds_list if b is not None]
        lo = (sum(Fraction(b[0]) for b in required) - optional) / (len(required) + optional)
        hi = (sum(Fraction(b[1]) for b in required) + optional) / (len(required) + optional)
        return lo, hi

    def quantile(values, probability):
        ordered = sorted(values)
        pos = (len(ordered) - 1) * probability
        left = int(pos)
        right = min(left + 1, len(ordered) - 1)
        return ordered[left] + (ordered[right] - ordered[left]) * (pos - left)

    # Observed contrasts: stratum means over eligible roots, overall = mean of six.
    observed_bounds = {}
    for name in COMPARATORS:
        per_stratum = []
        for clusters in groups:
            eligible = [c[name] for c in clusters if c["eligibility"] == "eligible"]
            per_stratum.append(mean_bounds(eligible))
        observed_bounds[name] = tuple(
            sum(s[i] for s in per_stratum) / len(per_stratum) for i in range(2))

    # Frozen bootstrap: seed 2611161401, 5000 draws, percentile envelope.
    seed, replicates, confidence = 2611161401, 5000, 0.95
    rng = random.Random(seed)
    samples = {name: {"lower": [], "upper": []} for name in COMPARATORS}
    empty_by_stratum = [0] * 6
    for _ in range(replicates):
        endpoints = {name: [0.0, 0.0] for name in COMPARATORS}
        for index, group in enumerate(groups):
            draw = [group[rng.randrange(len(group))] for _ in group]
            required = [row for row in draw if row["eligibility"] == "eligible"]
            optional = sum(row["eligibility"] == "eligibility_unknown" for row in draw)
            if not required:
                empty_by_stratum[index] += 1
            for name in COMPARATORS:
                if not required:
                    lower, upper = -1.0, 1.0
                else:
                    lower, upper = map(float, mean_bounds(
                        [row[name] for row in required], optional))
                endpoints[name][0] += lower / 6
                endpoints[name][1] += upper / 6
        for name, (lower, upper) in endpoints.items():
            samples[name]["lower"].append(lower)
            samples[name]["upper"].append(upper)
    tail = (1 - confidence) / 2
    boot_contrasts = {}
    for name in COMPARATORS:
        boot_contrasts[name] = {
            "lower": min(float(observed_bounds[name][0]),
                         quantile(samples[name]["lower"], tail)),
            "upper": max(float(observed_bounds[name][1]),
                         quantile(samples[name]["upper"], 1 - tail)),
        }

    reg_boot = final["statistics"]["bootstrap"]
    checks += [
        ("strata eligibility counts (all 8 strata)",
         [{ "stratum": r["stratum"],
            "eligibility": {k: r["root_eligibility"].get(k, 0) for k in ("eligible","excluded","eligibility_unknown")}}
          for r in strata_report]
         == [{"stratum": f"{s['nominal_time_epoch']}/{s['old_age']}",
              "eligibility": s["root_eligibility"]} for s in reg_final_strata],
         [r["root_eligibility"] for r in strata_report]),
        ("strata planned roots (all 8)",
         [r["planned_roots"] for r in strata_report]
         == [s["planned_roots"] for s in reg_final_strata],
         [r["planned_roots"] for r in strata_report]),
        ("all_strata aligned[6] identity = matched - short (both arms)",
         all(diag["all_strata"][a]["aligned_counts"]["6"]["heads"]
             == matched[a]["matched_heads"]
             - sum(diag["all_strata"][a]["short_before_six_pairs"].values())
             and diag["all_strata"][a]["aligned_counts"]["6"]["roots"]
             == matched[a]["matched_roots"]
             for a in COMPARED_ARMS),
         [diag["all_strata"][a]["aligned_counts"]["6"] for a in COMPARED_ARMS]),
        ("observed normalized cuts accounting",
         eligible_heads + sum(v for k, v in reg_cuts.items() if k != "ELIGIBLE") == 64,
         f"{eligible_heads} covered + {sum(v for k, v in reg_cuts.items() if k != 'ELIGIBLE')} uncovered"),
        ("statistics metadata fields",
         final["statistics"]["heads"] == list(HEADS)
         and final["statistics"]["arms"] == protocol["arms"]
         and final["statistics"]["primary_strata"] == 6,
         final["statistics"]["heads"]),
        ("pose_diagnostics branches_with_controls == 129",
         final["pose_diagnostics"]["branches_with_controls"] == len(normalized),
         final["pose_diagnostics"]["branches_with_controls"]),
        ("no replay/training flags",
         final["automatic_replay"] is False
         and final["model_training_executed"] is False
         and diag["automatic_replay"] is False
         and all(v["automatic_replay"] is False for v in shard_jsons),
         "automatic_replay/model_training_executed all False"),
        ("observed primary contrast", [float(x) for x in observed_bounds["primary"]]
         == [final["statistics"]["contrasts"]["primary"]["lower"],
             final["statistics"]["contrasts"]["primary"]["upper"]],
         [float(x) for x in observed_bounds["primary"]]),
        ("observed sequence_vs_first contrast", [float(x) for x in observed_bounds["sequence_vs_first"]]
         == [final["statistics"]["contrasts"]["sequence_vs_first"]["lower"],
             final["statistics"]["contrasts"]["sequence_vs_first"]["upper"]],
         [float(x) for x in observed_bounds["sequence_vs_first"]]),
        ("bootstrap seed/replicates/unit",
         reg_boot["seed"] == seed and reg_boot["replicates_completed"] == replicates
         and reg_boot["independent_planned_roots"] == 24,
         f"{seed}/{replicates}/24"),
        ("bootstrap empty draws by stratum (bit-exact rng order)",
         empty_by_stratum == reg_boot["empty_conditional_draws_by_primary_stratum"],
         f"{empty_by_stratum} vs {reg_boot['empty_conditional_draws_by_primary_stratum']}"),
        ("bootstrap primary endpoints",
         boot_contrasts["primary"] == reg_boot["contrasts"]["primary"],
         f"{boot_contrasts['primary']} vs {reg_boot['contrasts']['primary']}"),
        ("bootstrap sequence_vs_first endpoints",
         boot_contrasts["sequence_vs_first"] == reg_boot["contrasts"]["sequence_vs_first"],
         f"{boot_contrasts['sequence_vs_first']} vs {reg_boot['contrasts']['sequence_vs_first']}"),
    ]
    reg_final_by_key = {f"{s['nominal_time_epoch']}/{s['old_age']}": s
                        for s in reg_final_strata}
    for row in strata_report:
        key = row["stratum"]
        reg = reg_strata[key]
        fa_row = reg_final_by_key[key]
        for name in COMPARATORS:
            checks.append(
                (f"stratum {key} {name} bounds",
                 row[name] == fa_row[name], row[name]))
            checks.append(
                (f"stratum {key} {name} label_support",
                 row["label_support"][name] == fa_row["label_support"][name],
                 row["label_support"][name]))
        checks.append(
            (f"stratum {key} cut ELIGIBLE count",
             row["cut_eligible"] == fa_row["cut_dispositions"].get("ELIGIBLE", 0),
             f"{row['cut_eligible']} vs {fa_row['cut_dispositions']}"))
        checks.append(
            (f"stratum {key} cut non-ELIGIBLE count",
             row["cut_non_eligible"] == sum(
                 v for k, v in fa_row["cut_dispositions"].items() if k != "ELIGIBLE"),
             f"{row['cut_non_eligible']} vs {fa_row['cut_dispositions']}"))
        checks.append(
            (f"stratum {key} branch normalized dispositions",
             row["branch_normalized"] == {
                 k: v for k, v in fa_row["branch_dispositions"].items()
                 if k in NORMALIZED_STATUSES},
             f"{row['branch_normalized']} vs {fa_row['branch_dispositions']}"))
        checks.append(
            (f"stratum {key} branch non-normalized cells",
             row["branch_non_normalized_cells"] == sum(
                 v for k, v in fa_row["branch_dispositions"].items()
                 if k not in NORMALIZED_STATUSES),
             f"{row['branch_non_normalized_cells']} vs {fa_row['branch_dispositions']}"))
        for arm in COMPARED_ARMS:
            got, want = row[arm], reg[arm]
            checks.append(
                (f"stratum {key} {arm} matched",
                 got["matched_heads"] == want["matched_heads"]
                 and got["matched_roots"] == want["matched_roots"],
                 f"{got['matched_heads']}h/{got['matched_roots']}r"))
            checks.append(
                (f"stratum {key} {arm} outcome_pairs",
                 got["outcome_pairs"] == want["outcome_pairs"], got["outcome_pairs"]))
            checks.append(
                (f"stratum {key} {arm} opposite-head roots",
                 got["roots_with_opposite_head_outcomes"]
                 == want["roots_with_opposite_head_outcomes"],
                 got["roots_with_opposite_head_outcomes"]))

    ok = all(c[1] for c in checks)
    result = {
        "status": "REPRODUCTION_PASS" if ok else "REPRODUCTION_FAIL",
        "reproduced": {
            "observed_normalized_branch_cells": len(normalized),
            "branch_dispositions": dispositions,
            "normalized_cells_per_arm": {a: len(v) for a, v in by_arm.items()},
            "matched_vs_COMPLETE_NEW_PREFIX": matched,
            "primary": {
                "matched_vs_COMPLETE_NEW_PREFIX": primary,
                "eligible_primary_roots": eligible_primary,
                "excluded_primary_roots": len(primary_roots) - eligible_primary,
                "root_label_counts": dict(label_counts),
                "tie_fraction": label_counts["tie"] / eligible_primary,
                "strata_with_nonzero": len(nonzero_strata),
                "split_support": {k: dict(v) for k, v in split_support.items()},
                "admission_checks": admission_checks,
                "admission_status": "A3_PREPARATION_ADMITTED" if all(admission_checks.values())
                else "CURRENT_FULL_PREFIX_LEARNING_VERSION_CLOSED",
            },
            "cost_report": {
                "budget_counts_from_shards": dict(shard_budget),
                "archive_receipts_match": all(
                    a["archive"] == shard_jsons[a["shard"] - 1]["durable"]
                    for a in cost["archives"]),
                "active_seconds_total_not_vendored": cost["active_seconds"],
            },
            "strata_matched_tables": strata_report,
            "bootstrap": {
                "seed": seed,
                "replicates_completed": replicates,
                "confidence": confidence,
                "method": "stdlib random.Random stratified whole-root draws, Fraction means, percentile envelope",
                "empty_conditional_draws_by_primary_stratum": empty_by_stratum,
                "observed_bounds": {n: [float(x) for x in b] for n, b in observed_bounds.items()},
                "contrasts": boot_contrasts,
            },
        },
        "registered": {
            "observed_normalized_branch_cells": expected_denominator,
            "branch_dispositions": expected_dispositions,
            "matched_vs_COMPLETE_NEW_PREFIX": {
                a: {k: registered[a][k] for k in ("matched_heads", "matched_roots", "outcome_pairs")}
                for a in COMPARED_ARMS
            },
            "primary": {
                "matched_vs_COMPLETE_NEW_PREFIX": {
                    a: {k: reg_primary[a][k] for k in (
                        "matched_heads", "matched_roots", "outcome_pairs",
                        "roots_with_opposite_head_outcomes")}
                    for a in COMPARED_ARMS
                },
                "eligible_primary_roots": reg_gate["eligible_primary_roots"],
                "excluded_primary_roots": reg_gate["excluded_primary_roots"],
                "root_label_counts": reg_gate["root_label_counts"],
                "tie_fraction": reg_gate["tie_fraction"],
                "strata_with_nonzero": reg_gate["strata_with_nonzero"],
                "split_support": reg_gate["split_support"],
            },
        },
        "checks": [{"check": c[0], "pass": c[1], "detail": c[2]} for c in checks],
        "scope": ("Offline recomputation from bundled accepted compact evidence only. "
                  "PARENT_SUCCESS/INVALID_INITIAL cells (63 of 192 planned) are not vendored "
                  "as journal rows; raw command/pose journals remain in the authorized Drive "
                  "archives. No provider queries."),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "INPUT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (OUT_DIR / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n")

    print(f"manifest: {len(manifest['inputs'])} inputs -> {OUT_DIR/'INPUT_MANIFEST.json'}")
    for c in result["checks"]:
        print(f"{'PASS' if c['pass'] else 'FAIL'} {c['check']}: {c['detail']}")
    print(result["status"])
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
