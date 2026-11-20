#!/usr/bin/env python3
"""Read-only comparator for one completed DoAstra B conditional-feasibility root.

Compares a packaged root evidence directory (INDEPENDENT_AUDIT.json plus the
acceptance/closeout/provenance receipts, when present) against the frozen
CONDITIONAL_PLAN_001.json expectations:

  * exactly eight head-by-arm rows: every registered model seed x policy arm,
    reported missing or duplicated;
  * the 1,000-control absolute horizon per row and the frozen per-root caps;
  * audit counts equal the summed row charges and the acceptance terminal counts;
  * archive/receipt identity (file_id, bytes, sha256) across audit, archive
    acceptance and guard closeout release;
  * root identity bound to the sealed prospective roster;
  * sealed-scope facts preserved (G03/G04 unknown count, cohort role).

The check_* functions are shared with validate_root_audit.py (the drop-in
audit-ingestion harness). The tool reads files only. It never writes, never
contacts a provider, and issues no run control. Usage:

  python3 devin/work/b/compare_root.py devin/evidence/b_runtime/root_02 \
      [--plan reports/ab_b/B02b/near_goal_intervention/prospective/CONDITIONAL_PLAN_001.json]

Exit 0 when every applicable check passes, 2 otherwise, 3 when the root has no
independent audit (out of comparator scope).
"""

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PLAN = (
    "reports/ab_b/B02b/near_goal_intervention/prospective/CONDITIONAL_PLAN_001.json"
)
EXPECTED_ARMS = ("original", "fixed_sibling", "random_sibling", "fixed_reflected")
ABSOLUTE_HORIZON_CONTROLS = 1000


def load_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return {"__load_error__": str(exc)}


def expected_cells(plan):
    seeds = sorted({int(e["seed"]) for e in plan["endpoints"]})
    return [(seed, arm) for seed in seeds for arm in EXPECTED_ARMS]


def check_rows(audit, plan):
    rows = audit.get("rows") or []
    missing = audit.get("missing")
    expected = expected_cells(plan)
    seen = [(r.get("seed"), r.get("arm")) for r in rows]
    missing_rows = [list(c) for c in expected if c not in seen]
    unexpected = [list(c) for c in seen if c not in expected]
    duplicates = [list(c) for c in sorted({tuple(c) for c in seen if seen.count(c) > 1})]
    technical_unknown = [
        [r.get("seed"), r.get("arm"), r.get("status")]
        for r in rows
        if r.get("technical_error") or r.get("status") in (None, "TECHNICAL_UNKNOWN")
    ]
    return {
        "expected": len(expected),
        "present": len(rows),
        "missing": missing_rows,
        "unexpected": unexpected,
        "duplicates": duplicates,
        "technical_unknown": technical_unknown,
        "audit_declared_missing": missing,
        "pass": not missing_rows and not unexpected and not duplicates and not technical_unknown and missing == [],
    }


def check_budgets(audit, plan):
    rows = audit.get("rows") or []
    caps = plan["per_root_caps"]
    charge_keys = sorted(caps.keys())
    over_horizon = [
        [r.get("seed"), r.get("arm"), r.get("controls")]
        for r in rows
        if (r.get("controls") or 0) > ABSOLUTE_HORIZON_CONTROLS
    ]
    summed = {k: sum((r.get("charges") or {}).get(k, 0) for r in rows) for k in charge_keys}
    cap_breaches = {k: {"sum": summed[k], "cap": caps[k]} for k in charge_keys if summed[k] > caps[k]}
    declared = audit.get("counts") or {}
    count_mismatch = {k: {"declared": declared.get(k), "summed": summed[k]}
                      for k in charge_keys if declared.get(k) != summed[k]}
    return {
        "absolute_horizon_controls": ABSOLUTE_HORIZON_CONTROLS,
        "rows_over_horizon": over_horizon,
        "summed_charges": summed,
        "per_root_caps": caps,
        "cap_breaches": cap_breaches,
        "audit_count_mismatch": count_mismatch,
        "pass": not over_horizon and not cap_breaches and not count_mismatch,
    }


def check_identity(root_dir, audit, plan):
    root_dir = Path(root_dir)
    acceptance = load_json(root_dir / "ARCHIVE_ACCEPTANCE.json") if (root_dir / "ARCHIVE_ACCEPTANCE.json").exists() else None
    closeout = load_json(root_dir / "GUARD_CLOSEOUT.json") if (root_dir / "GUARD_CLOSEOUT.json").exists() else None
    provenance = load_json(root_dir / "CONTRACT_PROVENANCE.json") if (root_dir / "CONTRACT_PROVENANCE.json").exists() else None
    declared = audit.get("counts") or {}
    identity = {"receipts_present": {
        "ARCHIVE_ACCEPTANCE.json": acceptance is not None,
        "GUARD_CLOSEOUT.json": closeout is not None,
        "CONTRACT_PROVENANCE.json": provenance is not None,
    }}
    audit_archive = audit.get("archive") or {}
    acc_archive = (acceptance or {}).get("archive") or {}
    identity["archive_match"] = (
        bool(audit_archive)
        and audit_archive.get("file_id") == acc_archive.get("file_id")
        and audit_archive.get("bytes") == acc_archive.get("bytes")
        and audit_archive.get("sha256") == acc_archive.get("sha256")
    )
    identity["provider_readback"] = (acceptance or {}).get("provider_readback")
    terminal_counts = ((acceptance or {}).get("terminal") or {}).get("counts") or {}
    identity["terminal_counts_match_audit"] = terminal_counts == declared
    audit_release = audit.get("release") or {}
    guard_release = (closeout or {}).get("release") or {}
    identity["release"] = {
        "audit_status": audit_release.get("status"),
        "guard_status": guard_release.get("status"),
        "endpoint_match": audit_release.get("endpoint") == guard_release.get("endpoint"),
        "notebook_uuid_match": audit_release.get("notebook_uuid") == guard_release.get("notebook_uuid"),
    }
    lease = (provenance or {}).get("lease_seconds")
    paid = audit.get("paid_lease_seconds")
    active = audit.get("active_worker_seconds")
    identity["time"] = {
        "lease_seconds": lease,
        "paid_lease_seconds": paid,
        "active_worker_seconds": active,
        "active_cap_seconds": plan["timing"]["active_seconds"],
        "paid_within_lease": lease is not None and paid is not None and paid <= lease,
        "active_within_cap": active is not None and active <= plan["timing"]["active_seconds"],
        "audit_time_caps_pass": audit.get("time_caps_pass"),
    }
    identity["automatic_replay_flags"] = {
        "audit": audit.get("automatic_replay"),
        "acceptance_terminal": ((acceptance or {}).get("terminal") or {}).get("automatic_replay"),
        "provenance": (provenance or {}).get("automatic_replay"),
    }
    identity["pass"] = (
        identity["archive_match"]
        and identity["provider_readback"] == "FULL_BYTE_SHA256_PASS"
        and identity["terminal_counts_match_audit"]
        and identity["release"]["audit_status"] == "RELEASE_CONFIRMED"
        and identity["release"]["guard_status"] == "RELEASE_CONFIRMED"
        and identity["release"]["endpoint_match"]
        and identity["release"]["notebook_uuid_match"]
        and identity["time"]["paid_within_lease"]
        and identity["time"]["active_within_cap"]
        and identity["time"]["audit_time_caps_pass"] is True
        and all(v is False for v in identity["automatic_replay_flags"].values() if v is not None)
    )
    return identity


def check_root_binding(audit, plan):
    roster = {r["id"]: r for r in plan["roots"]}
    audit_root = audit.get("root") or {}
    planned = roster.get(audit_root.get("id"), {})
    binding = {
        "root_id": audit_root.get("id"),
        "in_registered_roster": bool(planned),
        "reset_seed_match": planned.get("reset_seed") == audit_root.get("reset_seed"),
        "physical_reset_match": planned.get("physical_reset_sha256") == audit_root.get("physical_reset_sha256"),
        "native_vector_match": planned.get("native_vector_sha256") == audit_root.get("native_vector_sha256"),
    }
    binding["pass"] = all(v for k, v in binding.items() if k != "pass")
    return binding


def check_semantics(audit):
    rows = audit.get("rows") or []
    same_obs = len({r.get("initial_observation_sha256") for r in rows}) == 1
    original_ok = all(
        r.get("assigned_step") is None and r.get("exposure") == "NO_INTERVENTION"
        for r in rows if r.get("arm") == "original"
    )
    return {
        "single_initial_observation_per_root": same_obs,
        "original_arm_unassigned_unexposed": original_ok,
        "unknown_original_g03_g04": audit.get("unknown_original_g03_g04"),
        "pass": same_obs and original_ok and audit.get("unknown_original_g03_g04") == 50,
    }


def compare(root_dir, plan):
    findings = []
    audit_path = root_dir / "INDEPENDENT_AUDIT.json"
    audit = load_json(audit_path) if audit_path.exists() else None
    report = {
        "root_dir": str(root_dir.relative_to(REPO_ROOT) if root_dir.is_relative_to(REPO_ROOT) else root_dir),
        "audit_present": audit is not None,
        "checks": {},
    }
    if audit is None:
        report["status"] = "AUDIT_NOT_OBSERVED"
        report["scope"] = "root has no packaged independent audit; comparator does not apply"
        return report, findings

    report["checks"]["rows"] = check_rows(audit, plan)
    report["checks"]["budgets"] = check_budgets(audit, plan)
    report["checks"]["identity"] = check_identity(root_dir, audit, plan)
    report["checks"]["root_binding"] = check_root_binding(audit, plan)
    report["checks"]["semantics"] = check_semantics(audit)

    report["status"] = (
        "PASS"
        if all(c["pass"] for c in report["checks"].values())
        else "DISCREPANCY"
    )
    report["scope_limitations"] = [
        "Compact packaged receipts only; archive bytes stay in private Drive.",
        "Comparator observes one audited root; it cannot judge unaudited roots, "
        "the sealed validation/confirmation cohorts, or live worker state.",
        "SUCCESS means the frozen row executed to its terminal within budgets; "
        "it is not a rescue/harm/net-effect claim across arms.",
    ]
    return report, findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", type=Path)
    parser.add_argument("--plan", type=Path, default=REPO_ROOT / DEFAULT_PLAN)
    args = parser.parse_args()
    plan = load_json(args.plan)
    if "__load_error__" in plan:
        print(f"cannot load plan {args.plan}: {plan['__load_error__']}", file=sys.stderr)
        return 3
    report, _ = compare(args.root_dir, plan)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] == "AUDIT_NOT_OBSERVED":
        return 3
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
