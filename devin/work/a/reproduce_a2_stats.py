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
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent / "reproduction"

SHARD_GLOB = "reports/ab_a_next/scoped_pilot_s0*/VERIFICATION.json"
PROTOCOL = "plans/20261112_ab_a_next/A2_SCOPED_PILOT_PROTOCOL_001.json"
FINAL_ANALYSIS = "reports/ab_a_next/scoped_analysis_cpu_001/FINAL_ANALYSIS.json"
DIAGNOSTIC = "reports/ab_a_next/commitment_diagnostic_cpu_001/MECHANISM_RESULT.json"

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
    rows = []
    for p in shard_paths:
        rows.extend(json.loads(p.read_text())["native_journal_audit"]["branch_outcomes"])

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
