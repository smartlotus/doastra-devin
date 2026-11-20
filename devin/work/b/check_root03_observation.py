#!/usr/bin/env python3
"""Observation-level budget check for DoAstra B root_03 plus cumulative denominator.

root_03 has no packaged INDEPENDENT_AUDIT.json, so compare_root.py stays out of
scope. This script validates only what the vendored closeout observation and
DRIVE_INDEX actually carry, against frozen CONDITIONAL_PLAN_001.json budgets,
and labels every row-level item AUDIT_NOT_OBSERVED. It also tracks the
cumulative 64-cell audit denominator across roots 01-03.

Read-only; no provider calls; no run control.

  python3 devin/work/b/check_root03_observation.py

Exit 0 when every observation-level check passes, 2 otherwise.
"""

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
PLAN_PATH = REPO_ROOT / "reports/ab_b/B02b/near_goal_intervention/prospective/CONDITIONAL_PLAN_001.json"
OBSERVATION_PATH = REPO_ROOT / "devin/evidence/b_runtime/ROOT_03_CLOSEOUT_OBSERVATION.json"
DRIVE_INDEX_PATH = REPO_ROOT / "devin/evidence/DRIVE_INDEX.json"
B_RUNTIME = REPO_ROOT / "devin/evidence/b_runtime"
EXPECTED_ARMS = ("original", "fixed_sibling", "random_sibling", "fixed_reflected")


def load(path):
    return json.loads(Path(path).read_text())


def observation_checks(obs, plan, drive_index, xcheck=None):
    caps = plan["per_root_caps"]
    counts = obs.get("counts") or {}
    checks = {}

    checks["terminal"] = {
        "value": obs.get("terminal"),
        "pass": obs.get("terminal") == "COLAB_CONDITIONAL_ROOT_COMPLETE",
    }

    # Aggregate charge budgets are carried by the observation counts; the
    # 1,000-control per-row horizon cannot be checked without audit rows.
    breaches = {
        k: {"observed": counts.get(k), "cap": caps[k]}
        for k in caps
        if counts.get(k) is None or counts[k] > caps[k]
    }
    checks["aggregate_budgets"] = {
        "observed_counts": counts,
        "per_root_caps": caps,
        "breaches": breaches,
        "pass": not breaches,
    }

    # Archive identity: the vendored DRIVE_INDEX predates the root_03 closeout,
    # so the only verifiable statement is the observation's declared identity.
    archive = obs.get("archive") or {}
    indexed = {f.get("file_id"): f for f in drive_index.get("files", [])}
    indexed_entry = indexed.get(archive.get("file_id"))
    checks["archive"] = {
        "observed": archive,
        "readback": obs.get("archive_acceptance_readback"),
        "drive_index_entry": indexed_entry,
        "drive_index_match": (
            indexed_entry is not None
            and indexed_entry.get("bytes") == archive.get("bytes")
            and indexed_entry.get("sha256") == archive.get("sha256")
        ),
        "external_xcheck": (
            None if xcheck is None else {
                "status": xcheck.get("status"),
                "identity_match": (
                    xcheck.get("file_id") == archive.get("file_id")
                    and (xcheck.get("drive_metadata") or {}).get("size") == str(archive.get("bytes"))
                    and (xcheck.get("drive_metadata") or {}).get("sha256Checksum") == archive.get("sha256")
                ),
            }
        ),
        "pass": (
            bool(archive.get("file_id"))
            and archive.get("bytes") == 2119680
            and archive.get("sha256")
            == "9e178df7d0aa4df8727db35d7dd7a16cf2d8bc97a61408c29b609a8ef9b29a62"
            and obs.get("archive_acceptance_readback") == "FULL_BYTE_SHA256_PASS"
        ),
        "note": "DRIVE_INDEX lacks a root_03 entry (index predates closeout)" + (
            "; identity cross-validated by external Drive metadata x-check"
            if xcheck and xcheck.get("status") == "DRIVE_METADATA_XCHECK_PASS"
            else "; identity is observation-declared only"),
    }

    checks["release"] = {
        "receipt": obs.get("guard_release_receipt"),
        "endpoint": obs.get("colab_endpoint"),
        "notebook_uuid": obs.get("notebook_uuid"),
        "local_wrapper_status": obs.get("local_wrapper_status"),
        "pass": obs.get("guard_release_receipt") == "RELEASE_CONFIRMED"
        and bool(obs.get("colab_endpoint"))
        and bool(obs.get("notebook_uuid")),
    }
    checks["replay_flag"] = {
        "value": obs.get("automatic_replay"),
        "pass": obs.get("automatic_replay") is False,
    }
    checks["receipt_provenance"] = {
        "recorded_digests": sorted((obs.get("source_receipt_sha256") or {}).keys()),
        "pass": len(obs.get("source_receipt_sha256") or {}) == 4,
    }
    checks["audit_gap"] = {
        "declared": obs.get("root_03_independent_audit"),
        "independently_audited_rows_at_handoff": obs.get("independently_audited_rows_at_handoff"),
        "planned_rows": obs.get("planned_rows"),
        "pass": obs.get("root_03_independent_audit")
        == "NOT_OBSERVED_IN_ORIGINAL_RUNTIME_OR_DESIGNATED_REPORT",
    }

    checks["not_verifiable_at_observation_level"] = [
        "per-row (seed, arm) coverage of the eight expected cells",
        "1,000-control absolute horizon per row",
        "audit.counts vs summed row-charge reconciliation",
        "per-row trace and initial-observation identities",
        "paid_lease_seconds vs contract lease; active_worker_seconds vs 4,080 s cap",
        "audit-level release fields (requested/absence epochs, transport)",
        "DRIVE_INDEX cross-validation of the archive (entry absent)",
    ]
    checks["pass"] = all(
        c["pass"] for k, c in checks.items() if isinstance(c, dict) and "pass" in c
    )
    return checks


def cumulative_denominator(plan):
    expected_per_root = len({int(e["seed"]) for e in plan["endpoints"]}) * len(EXPECTED_ARMS)
    ledger = {"planned_cells": plan["paired_cells"], "roots": {}, "totals": {}}
    audited_rows = 0
    observed_complete = 0
    total_charges = {k: 0 for k in plan["total_caps"]}
    for name in sorted(p.name for p in B_RUNTIME.iterdir() if p.is_dir()):
        audit_path = B_RUNTIME / name / "INDEPENDENT_AUDIT.json"
        if audit_path.exists():
            audit = load(audit_path)
            rows = audit.get("rows") or []
            audited_rows += len(rows)
            for k, v in (audit.get("counts") or {}).items():
                if k in total_charges:
                    total_charges[k] += v
            ledger["roots"][name] = {"level": "INDEPENDENTLY_AUDITED", "rows": len(rows)}
        elif name == "root_03":
            observed_complete += expected_per_root
            obs = load(OBSERVATION_PATH)
            for k, v in (obs.get("counts") or {}).items():
                if k in total_charges:
                    total_charges[k] += v
            ledger["roots"][name] = {
                "level": "OBSERVED_COMPLETE_AUDIT_NOT_OBSERVED",
                "rows": expected_per_root,
            }
    ledger["totals"] = {
        "independently_audited_cells": audited_rows,
        "observed_complete_pending_audit_cells": observed_complete,
        "unopened_cells": plan["paired_cells"] - audited_rows - observed_complete,
        "planned_cells": plan["paired_cells"],
    }
    ledger["cumulative_charges_vs_total_caps"] = {
        k: {"observed": total_charges[k], "cap": plan["total_caps"][k]}
        for k in plan["total_caps"]
    }
    ledger["within_total_caps"] = all(
        total_charges[k] <= plan["total_caps"][k] for k in plan["total_caps"]
    )
    ledger["expected_rows_per_root"] = expected_per_root
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xcheck", type=Path, default=None,
                        help="external Drive metadata x-check receipt JSON")
    args = parser.parse_args()
    plan = load(PLAN_PATH)
    obs = load(OBSERVATION_PATH)
    drive_index = load(DRIVE_INDEX_PATH)
    xcheck = load(args.xcheck) if args.xcheck else None
    report = {
        "root_03_observation": observation_checks(obs, plan, drive_index, xcheck),
        "cumulative_denominator": cumulative_denominator(plan),
        "live_status": "UNKNOWN (original owner endpoint unreachable; vendored snapshot only)",
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    ok = report["root_03_observation"]["pass"] and report["cumulative_denominator"]["within_total_caps"]
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
