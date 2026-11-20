#!/usr/bin/env python3
"""Drop-in audit-ingestion validator for DoAstra B conditional roots.

Given one root's INDEPENDENT_AUDIT.json (the audit_conditional_pilot.py schema,
same as the packaged root_01/root_02 audits) this harness runs the full
row-level comparator checks, reconciles receipts at whichever level is
vendored, then emits the updated cumulative 64-cell ledger.

Receipt levels, tried in order:
  1. Full receipts — the audit sits in a root evidence dir containing
     ARCHIVE_ACCEPTANCE.json / GUARD_CLOSEOUT.json / CONTRACT_PROVENANCE.json
     (or --root-dir names such a dir): complete receipt identity checks.
  2. Observation — the audit belongs to root_03 and the vendored
     ROOT_03_CLOSEOUT_OBSERVATION.json exists: archive file_id/bytes/sha256,
     terminal counts and release receipt are cross-checked against the
     observation; paid-lease/active caps and release epochs stay
     AUDIT_NOT_OBSERVED.
  3. Audit-only — no receipts reachable: receipt checks report
     NOT_VERIFIABLE_OFFLINE and do not decide the status.

Usage:
  python3 devin/work/b/validate_root_audit.py <INDEPENDENT_AUDIT.json> \
      [--root-dir DIR] [--plan PATH]

Exit 0 when all verifiable checks pass, 2 on any discrepancy, 3 on invalid input.
Read-only; no provider calls; no run control.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_root import (  # noqa: E402
    REPO_ROOT, DEFAULT_PLAN, EXPECTED_ARMS, load_json,
    check_rows, check_budgets, check_identity, check_root_binding, check_semantics,
)

OBSERVATION_PATH = REPO_ROOT / "devin/evidence/b_runtime/ROOT_03_CLOSEOUT_OBSERVATION.json"
B_RUNTIME = REPO_ROOT / "devin/evidence/b_runtime"
RECEIPT_FILES = ("ARCHIVE_ACCEPTANCE.json", "GUARD_CLOSEOUT.json", "CONTRACT_PROVENANCE.json")


def receipts_available(root_dir):
    return root_dir is not None and all((root_dir / f).exists() for f in RECEIPT_FILES)


def check_against_observation(audit, observation):
    """Cross-check an audit against the vendored root_03 closeout observation."""
    obs_archive = observation.get("archive") or {}
    audit_archive = audit.get("archive") or {}
    obs_counts = observation.get("counts") or {}
    audit_counts = audit.get("counts") or {}
    result = {
        "level": "OBSERVATION",
        "observation": str(OBSERVATION_PATH.relative_to(REPO_ROOT)),
        "terminal": observation.get("terminal"),
        "archive_match": (
            audit_archive.get("file_id") == obs_archive.get("file_id")
            and audit_archive.get("bytes") == obs_archive.get("bytes")
            and audit_archive.get("sha256") == obs_archive.get("sha256")
        ),
        "archive_readback": observation.get("archive_acceptance_readback"),
        "counts_match_observation": obs_counts == audit_counts,
        "release_receipt": observation.get("guard_release_receipt"),
        "audit_release_status": (audit.get("release") or {}).get("status"),
        "audit_release_endpoint_match": (
            (audit.get("release") or {}).get("endpoint") == observation.get("colab_endpoint")
        ),
        "audit_release_uuid_match": (
            (audit.get("release") or {}).get("notebook_uuid") == observation.get("notebook_uuid")
        ),
        "not_verifiable": [
            "paid_lease_seconds vs contract lease",
            "active_worker_seconds vs 4,080 s cap",
            "audit-level release fields (requested/absence epochs, transport)",
        ],
    }
    result["pass"] = (
        result["terminal"] == "COLAB_CONDITIONAL_ROOT_COMPLETE"
        and result["archive_match"]
        and result["archive_readback"] == "FULL_BYTE_SHA256_PASS"
        and result["counts_match_observation"]
        and result["release_receipt"] == "RELEASE_CONFIRMED"
        and result["audit_release_status"] == "RELEASE_CONFIRMED"
        and result["audit_release_endpoint_match"]
        and result["audit_release_uuid_match"]
    )
    return result


def cumulative_ledger(plan, validated_audit):
    """Recount the 64-cell denominator including the validated audit once."""
    audited = {}
    skipped = []
    roster_ids = {r["id"] for r in plan["roots"]}
    for d in sorted(p for p in B_RUNTIME.iterdir() if p.is_dir()):
        audit_path = d / "INDEPENDENT_AUDIT.json"
        if audit_path.exists():
            audit = load_json(audit_path)
            rid = (audit.get("root") or {}).get("id")
            if rid in roster_ids:
                audited[rid] = len(audit.get("rows") or [])
            else:
                skipped.append(d.name)
    root_id = (validated_audit.get("root") or {}).get("id")
    if root_id in roster_ids:
        audited[root_id] = len(validated_audit.get("rows") or [])
    audited_cells = sum(audited.values())
    # root_03 stays pending-audit until its own independent audit validates.
    pending_cells = 0 if "feasibility-003" in audited else 8
    total = plan["paired_cells"]
    return {
        "audited_roots": audited,
        "non_conditional_audit_dirs_skipped": skipped,
        "independently_audited_cells": audited_cells,
        "observed_complete_pending_audit_cells": pending_cells,
        "unopened_cells": total - audited_cells - pending_cells,
        "planned_cells": total,
    }


def validate(audit_path, root_dir, plan):
    audit = load_json(Path(audit_path))
    if "__load_error__" in audit:
        return {"status": "INVALID_INPUT", "error": audit["__load_error__"]}
    report = {"audit": str(audit_path), "checks": {}}
    report["checks"]["rows"] = check_rows(audit, plan)
    report["checks"]["budgets"] = check_budgets(audit, plan)
    report["checks"]["root_binding"] = check_root_binding(audit, plan)
    report["checks"]["semantics"] = check_semantics(audit)

    if receipts_available(root_dir):
        identity = check_identity(root_dir, audit, plan)
        identity["level"] = "FULL_RECEIPTS"
        report["checks"]["identity"] = identity
    elif OBSERVATION_PATH.exists() and (audit.get("root") or {}).get("id") == "feasibility-003":
        report["checks"]["identity"] = check_against_observation(audit, load_json(OBSERVATION_PATH))
    else:
        report["checks"]["identity"] = {
            "level": "AUDIT_ONLY",
            "pass": True,
            "not_verifiable": "no acceptance/closeout/provenance receipts reachable; "
                              "archive, counts and release are audit-declared only",
        }

    report["cumulative_ledger"] = cumulative_ledger(plan, audit)
    report["status"] = (
        "PASS" if all(c["pass"] for c in report["checks"].values()) else "DISCREPANCY"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, help="INDEPENDENT_AUDIT.json to validate")
    parser.add_argument("--root-dir", type=Path, default=None,
                        help="evidence dir holding receipts (default: audit's parent dir)")
    parser.add_argument("--plan", type=Path, default=REPO_ROOT / DEFAULT_PLAN)
    args = parser.parse_args()
    plan = load_json(args.plan)
    if "__load_error__" in plan:
        print(f"cannot load plan {args.plan}: {plan['__load_error__']}", file=sys.stderr)
        return 3
    root_dir = args.root_dir or args.audit.parent
    report = validate(args.audit, root_dir, plan)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] == "INVALID_INPUT":
        return 3
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
