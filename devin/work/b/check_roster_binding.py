#!/usr/bin/env python3
"""Sealed-roster binding check for DoAstra B conditional root audits.

Verifies that every packaged audited root's eight head-by-arm rows bind
exactly to the sealed prospective roster — no seed, arm, or root
substitutions:

  * audit.root identity (id, role, cohort, reset_seed, physical_reset_sha256,
    native_vector_sha256) is identical in the frozen plan roster and the
    vendored seal audit (near_goal_prospective_root_seal_001);
  * each row's seed belongs to the two registered recovery endpoints and each
    arm is one of the four frozen policy arms; every (seed, arm) cell appears
    exactly once; every row names the audited root;
  * the original arm carries no assigned_step/exposure, intervention arms
    carry an assigned step (the exact PCG64 grid step is not re-derivable
    offline);
  * sealed scope preserved: the seal audit still lists 8 feasibility +
    32 validation + 128 confirmation roots, status
    PROSPECTIVE_RESET_SEAL_VERIFIED_ADMISSION_PENDING.

Usage:
  python3 devin/work/b/check_roster_binding.py [root_dir ...]

Defaults to every packaged root with an INDEPENDENT_AUDIT.json.
Exit 0 when all checks pass, 2 otherwise. Read-only; offline.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_root import (  # noqa: E402
    REPO_ROOT, DEFAULT_PLAN, EXPECTED_ARMS, load_json, expected_cells,
)

B_RUNTIME = REPO_ROOT / "devin/evidence/b_runtime"
SEAL_AUDIT_PATH = B_RUNTIME / "near_goal_prospective_root_seal_001/INDEPENDENT_AUDIT.json"
ROOT_IDENTITY_FIELDS = (
    "id", "role", "cohort", "reset_seed",
    "physical_reset_sha256", "native_vector_sha256",
)


def bind_root(root_dir, plan, sealed_roster):
    audit = load_json(root_dir / "INDEPENDENT_AUDIT.json")
    rows = audit.get("rows") or []
    audit_root = audit.get("root") or {}
    plan_root = next((r for r in plan["roots"] if r["id"] == audit_root.get("id")), {})
    sealed_root = sealed_roster.get(audit_root.get("id"), {})

    mismatches = {
        f: {"audit": audit_root.get(f), "plan": plan_root.get(f), "sealed": sealed_root.get(f)}
        for f in ROOT_IDENTITY_FIELDS
        if audit_root.get(f) != plan_root.get(f) or audit_root.get(f) != sealed_root.get(f)
    }

    expected = set(expected_cells(plan))
    seen = [(r.get("seed"), r.get("arm")) for r in rows]
    seeds = {int(e["seed"]) for e in plan["endpoints"]}
    arm_policy = {
        "original": lambda r: r.get("assigned_step") is None and r.get("exposure") == "NO_INTERVENTION",
        "fixed_sibling": lambda r: isinstance(r.get("assigned_step"), int),
        "random_sibling": lambda r: isinstance(r.get("assigned_step"), int),
        "fixed_reflected": lambda r: isinstance(r.get("assigned_step"), int),
    }
    bad_arm_rows = [
        [r.get("seed"), r.get("arm")]
        for r in rows
        if r.get("arm") not in arm_policy or not arm_policy[r["arm"]](r)
    ]
    result = {
        "root_dir": root_dir.name,
        "root_id": audit_root.get("id"),
        "identity_mismatches": mismatches,
        "cells_exact": set(seen) == expected and len(seen) == len(expected),
        "foreign_rows": [[s, a] for s, a in seen if a not in EXPECTED_ARMS or s not in seeds],
        "substituted_arms": sorted({a for _, a in seen if a not in EXPECTED_ARMS}),
        "substituted_seeds": sorted({s for s, _ in seen if s not in seeds}),
        "rows_naming_other_root": sorted({r.get("root") for r in rows} - {audit_root.get("id")}),
        "arm_policy_violations": bad_arm_rows,
        "sealed_scope": {
            "status": (load_json(SEAL_AUDIT_PATH).get("status")),
            "counts": {c: sum(1 for r in load_json(SEAL_AUDIT_PATH)["roots"] if r["cohort"] == c)
                       for c in ("feasibility", "validation", "confirmation")},
        },
    }
    result["pass"] = (
        not mismatches
        and result["cells_exact"]
        and not result["foreign_rows"]
        and not result["substituted_arms"]
        and not result["substituted_seeds"]
        and not result["rows_naming_other_root"]
        and not bad_arm_rows
        and result["sealed_scope"]["status"] == "PROSPECTIVE_RESET_SEAL_VERIFIED_ADMISSION_PENDING"
        and result["sealed_scope"]["counts"] == {"feasibility": 8, "validation": 32, "confirmation": 128}
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dirs", nargs="*", type=Path)
    parser.add_argument("--plan", type=Path, default=REPO_ROOT / DEFAULT_PLAN)
    args = parser.parse_args()
    plan = load_json(args.plan)
    sealed = load_json(SEAL_AUDIT_PATH)
    sealed_roster = {r["id"]: r for r in sealed["roots"]}
    root_dirs = args.root_dirs or [
        d for d in sorted(B_RUNTIME.iterdir())
        if d.is_dir() and (d / "INDEPENDENT_AUDIT.json").exists()
        and (load_json(d / "INDEPENDENT_AUDIT.json").get("root") or {}).get("id") in sealed_roster
    ]
    results = [bind_root(d, plan, sealed_roster) for d in root_dirs]
    print(json.dumps({"roots": results,
                      "pass": all(r["pass"] for r in results)}, indent=2, sort_keys=True))
    return 0 if all(r["pass"] for r in results) else 2


if __name__ == "__main__":
    sys.exit(main())
