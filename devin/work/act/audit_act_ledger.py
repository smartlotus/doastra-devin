#!/usr/bin/env python3
"""Offline audit of the archived ACT ledger (384 registered rows).

Reproduces the accepted success/failure arithmetic from
reports/three_lines_completion_20261104/act/final_results/ACT_RESULTS.csv,
groups rows into accepted / original UNKNOWN / known-unexecuted, and
cross-checks the published report table, derived.json and the paper's
confirmation claim. Read-only: no provider calls, no writes outside
devin/work/act/.

Usage (Python 3.11+):
    python3 -B devin/work/act/audit_act_ledger.py
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FINAL = ROOT / "reports/three_lines_completion_20261104/act/final_results"
PAPER = ROOT / "papers/20261105_strong_model_comparison"
OUT = Path(__file__).resolve().parent / "audit_act_ledger.json"

ACCEPTED = {"SUCCESS", "FAILURE"}
UNEXECUTED_MARKERS = {"NOT_RUN", "INVALID_INITIAL", "MISSING", "DUPLICATE", "FOREIGN"}


def group_key(row, kind):
    if kind == "model":
        return f"model:{row['model_id']}"
    if kind == "condition":
        return f"condition:{row['condition']}"
    return f"model_condition:{row['model_id']}/{row['condition']}"


def main():
    with (FINAL / "ACT_RESULTS.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads((FINAL / "ACT_SUMMARY.json").read_text())
    derived = json.loads((PAPER / "derived.json").read_text())["act"]

    ids = [r["id"] for r in rows]
    problems = []
    if len(ids) != 384 or len(set(ids)) != 384:
        problems.append(f"registered rows: {len(ids)} rows, {len(set(ids))} unique (expected 384/384)")

    accepted = [r for r in rows if r["outcome"] in ACCEPTED]
    unknown = [r for r in rows if r["outcome"].startswith("UNKNOWN") or r["source"] == "ORIGINAL_UNKNOWN_NO_REPLAY"]
    unexecuted = [r for r in rows if r["outcome"] in UNEXECUTED_MARKERS or (r["outcome"] not in ACCEPTED and r not in unknown)]
    partition = {"registered": len(rows), "accepted": len(accepted),
                 "original_unknown": len(unknown), "known_unexecuted": len(unexecuted)}

    outcome_counts = dict(Counter(r["outcome"] for r in accepted))

    table = []
    for kind in ("model", "condition", "model_condition"):
        keys = sorted({group_key(r, kind) for r in rows})
        for key in keys:
            cell = [r for r in rows if group_key(r, kind) == key]
            acc = [r for r in cell if r["outcome"] in ACCEPTED]
            unk = [r for r in cell if r in unknown]
            table.append({
                "group": key,
                "registered": len(cell),
                "accepted": len(acc),
                "success": sum(r["outcome"] == "SUCCESS" for r in acc),
                "failure": sum(r["outcome"] == "FAILURE" for r in acc),
                "unknown": len(unk),
            })

    # Published expectations (ACT_RESULT_REPORT.md table and derived.json)
    expected = {
        "model:24_7101": (96, 94, 26, 68, 2), "model:96_7101": (96, 96, 48, 48, 0),
        "model:24_7102": (96, 96, 30, 66, 0), "model:96_7102": (96, 96, 47, 49, 0),
        "condition:home": (192, 190, 76, 114, 2), "condition:target_x_p030": (192, 192, 75, 117, 0),
        "model_condition:24_7101/home": (48, 46, 13, 33, 2),
        "model_condition:96_7101/home": (48, 48, 25, 23, 0),
        "model_condition:24_7102/home": (48, 48, 17, 31, 0),
        "model_condition:96_7102/home": (48, 48, 21, 27, 0),
        "model_condition:24_7101/target_x_p030": (48, 48, 13, 35, 0),
        "model_condition:96_7101/target_x_p030": (48, 48, 23, 25, 0),
        "model_condition:24_7102/target_x_p030": (48, 48, 13, 35, 0),
        "model_condition:96_7102/target_x_p030": (48, 48, 26, 22, 0),
    }
    for row in table:
        exp = expected.get(row["group"])
        got = (row["registered"], row["accepted"], row["success"], row["failure"], row["unknown"])
        if exp != got:
            problems.append(f"{row['group']}: ledger {got} != published {exp}")

    # Cross-checks against summary and derived
    checks = {
        "accepted_outcomes_vs_summary": outcome_counts == summary["outcomes"],
        "unknown_ids_vs_summary": [r["id"] for r in unknown] == summary["unknown_no_replay"],
        "partition_vs_derived": (partition["accepted"], partition["known_unexecuted"], partition["original_unknown"])
            == (derived["partition"]["accepted"], derived["partition"]["known_unexecuted"], derived["partition"]["unknown_no_replay"]),
        "derived_n_k": (derived["n"], derived["k"]) == (len(accepted), outcome_counts.get("SUCCESS", 0)),
        "home_shift_vs_derived": all(
            derived[k] == v for k, v in
            {"home_n": 190, "home_k": 76, "shift_n": 192, "shift_k": 75}.items()),
        "recorded_costs_vs_csv": all(
            sum(int(r[key]) for r in accepted if r[key]) == summary["exact_recorded_costs"][key]["recorded_total"]
            for key in ("controls", "physics_steps", "neural_queries")),
        "confirmation_unavailable": summary["confirmatory_statistics_allowed"] is False
            and summary["registered_confirmation"] == "UNAVAILABLE_REQUIRES_ALL_384_VALID_OUTCOMES",
        "trajectory_coverage": sum(r["trajectory_available"] == "True" for r in rows) == 375,
    }
    for name, ok in checks.items():
        if not ok:
            problems.append(f"cross-check failed: {name}")

    unknown_detail = [{
        "id": r["id"], "outcome": r["outcome"], "source": r["source"],
        "cell": f"{r['model_id']}/{r['condition']}",
    } for r in unknown]

    result = {
        "audit": "offline_act_ledger_reproduction",
        "csv": str(FINAL / "ACT_RESULTS.csv"),
        "partition": partition,
        "accepted_outcomes": outcome_counts,
        "accepted_success_fraction": f"{outcome_counts.get('SUCCESS',0)}/{len(accepted)}",
        "group_table": table,
        "unknown_rows": unknown_detail,
        "cross_checks": checks,
        "problems": problems,
        "status": "PASS" if not problems else "FAIL",
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
