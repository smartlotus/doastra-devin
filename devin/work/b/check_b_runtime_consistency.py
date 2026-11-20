#!/usr/bin/env python3
"""b_runtime evidence consistency sweep.

Walks every JSON under devin/evidence/b_runtime/ and every DRIVE_INDEX
entry with group "b". Extracts declarative claims:

  archive  claims  — dicts carrying file_id (+sha256/bytes)
  endpoint claims  — dicts carrying "endpoint"
  terminal claims  — dicts carrying "terminal"
  counts   claims  — dicts carrying controls+physics_steps

Each claim's subject is derived from its source location: a file inside a
root directory claims for that dir (e.g. archive:root_02); a top-level
file claims for its stem; a DRIVE_INDEX entry claims for its label.

Assertions:
  - where >= 2 sources declare the same (subject, field), values must
    agree; any disagreement is FAIL with the conflicting fields listed.
  - single-source claims are reported as "declared_only" (unverifiable).
  - cumulative charge totals (rows where audited, observation counts for
    root_03) must fit within the frozen plan's per-root and total caps.

Exit 0 when there are no conflicts and caps hold, 2 otherwise.
"""

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
B_RUNTIME = REPO_ROOT / "devin/evidence/b_runtime"
DRIVE_INDEX_PATH = REPO_ROOT / "devin/evidence/DRIVE_INDEX.json"
PLAN_PATH = REPO_ROOT / "reports/ab_b/B02b/near_goal_intervention/prospective/CONDITIONAL_PLAN_001.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_root03_observation import cumulative_denominator  # noqa: E402

CLAIM_FIELDS = ("file_id", "sha256", "bytes", "endpoint", "notebook_uuid",
                "terminal", "controls", "physics_steps", "fte_queries",
                "native_policy_queries", "resets", "teacher_queries",
                "teacher_nfe", "optimizer_updates")


def claim_subject(path, rel_dir):
    if rel_dir and rel_dir != Path("."):
        return str(rel_dir)
    return Path(path).stem


CAP_KEYS = ("caps", "cap", "budget", "budgets", "limits", "max",
            "horizon", "allocation", "total_caps", "per_root_caps",
            "contract", "authorized", "timing")
ROW_KEYS = ("rows", "cells", "row_results")


def extract_claims(node, subject, claims, parent_key=None, in_rows=False):
    if isinstance(node, dict):
        kind = "cap" if parent_key in CAP_KEYS else "obs"
        if not in_rows and ("file_id" in node or "endpoint" in node
                            or "terminal" in node
                            or ("controls" in node and "physics_steps" in node)):
            for key in CLAIM_FIELDS:
                if key in node:
                    claims.setdefault((subject, kind + "." + key), []).append(node[key])
        for key, value in node.items():
            extract_claims(value, subject, claims,
                           parent_key=key,
                           in_rows=in_rows or key in ROW_KEYS)
    elif isinstance(node, list):
        for item in node:
            extract_claims(item, subject, claims,
                           parent_key=parent_key, in_rows=in_rows)


def check_consistency(plan):
    claims = {}
    for path in sorted(B_RUNTIME.rglob("*.json")):
        rel = path.relative_to(B_RUNTIME)
        subject = claim_subject(path, rel.parent)
        data = json.loads(path.read_text())
        extract_claims(data, subject, claims)
    index = json.loads(DRIVE_INDEX_PATH.read_text())
    index_subjects = []
    for entry in index["files"]:
        if entry.get("group") != "b":
            continue
        subject = str(entry.get("label") or entry.get("file_id"))
        index_subjects.append(subject)
        extract_claims(entry, subject, claims)

    report = {"subjects": {}, "conflicts": [], "declared_only": [],
              "index_b_entries": index_subjects}
    for (subject, field), values in sorted(claims.items()):
        distinct = sorted({json.dumps(v, sort_keys=True) for v in values})
        entry = report["subjects"].setdefault(subject, {})[field] = {
            "n_sources": len(values), "values": [json.loads(d) for d in distinct]}
        if len(distinct) > 1:
            report["conflicts"].append(
                {"subject": subject, "field": field,
                 "values": [json.loads(d) for d in distinct],
                 "n_sources": len(values)})
        elif len(values) == 1:
            report["declared_only"].append(
                {"subject": subject, "field": field, "value": values[0]})

    ledger = cumulative_denominator(plan)
    caps_ok = ledger["within_total_caps"] and all(
        v["observed"] <= v["cap"]
        for v in ledger["cumulative_charges_vs_total_caps"].values())
    report["caps"] = {"cumulative": ledger, "within_caps": caps_ok}

    report["pass"] = not report["conflicts"] and caps_ok
    return report


def main():
    plan = json.loads(PLAN_PATH.read_text())
    report = check_consistency(plan)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
