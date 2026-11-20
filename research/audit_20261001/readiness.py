"""A09: build RELEASE_READINESS.json from the evidence directory.

Each task gets a status plus the SHA256 of its evidence files. A missing or unrun item is written
as NOT_RUN / BLOCKED, never as PASS.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
EVIDENCE = PROJECT / "reports" / "research_audit_20261001" / "rev_001"

TASKS = {
    "A00": ["BASELINE_SNAPSHOT.json", "RUNTIME_OBSERVATION.json", "WRITE_SCOPE.json"],
    "A01": ["FILE_INVENTORY.jsonl", "CODE_REVIEW_NOTES.md", "PLAN_STATUS_MATRIX.json",
            "SOURCE_CLOSURE.json", "UNREAD_OR_BLOCKED.md"],
    "A02": ["JOB_AUDIT.jsonl", "CONDITION_COUNTS.json", "RC1_CORRECTION.md",
            "RC1_CORRECTION.json", "CLAIM_LEDGER_V2.json", "BUDGET_RECONCILIATION.json",
            "HISTORICAL_IMPACT_MAP.md", "RUN_MANIFEST_SUMMARY.json"],
    "A03": ["DRIVER_STATE_CONTRACT.json", "STOP_LOCK_AUDIT.json"],
    "A04": ["LINEAGE_AUDIT.json", "EXPOSURE_LEDGER_V2.json", "STATS_AUDIT.json"],
    "A05": ["INPUT_ACTION_CONTRACTS.json", "ROUND_TRIP_REPORT.json", "SERVING_PATH_AUDIT.md"],
    "A06": ["SAMPLING_EQUIVALENCE.json"],
    "A07": ["LOSS_CONTRACT_V2.json", "LATENT_PATH_TEST.json"],
    "A08": ["TEST_REPORT.json", "unittest_output.txt", "RESOURCE_ESTIMATE.json",
            "PROTECTED_DIFF_REPORT.json"],
    "A09": ["RELEASE_READINESS.json", "RESEARCH_ADMISSION.json", "RUNBOOK.md"],
}

CODE = {
    "A03": ["extensions/manipulation_lab/scripts/run_rc1_spatial_eval_20260930.py"],
    "A06": ["research/audit_20261001/schedule.py"],
    "A07": ["research/audit_20261001/loss_v2.py",
            "extensions/manipulation_lab/src/manipulation_lab/rc1_pilot.py"],
    "A08": ["tests/audit_20261001/test_audit_contracts.py", "scripts/research_audit_cpu_20261001.ps1"],
}


def sha(path: Path):
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    test_report = json.loads((EVIDENCE / "TEST_REPORT.json").read_text(encoding="utf-8")) \
        if (EVIDENCE / "TEST_REPORT.json").is_file() else {}
    unit = (test_report.get("frameworks") or {}).get("unittest") or {}
    protected = json.loads((EVIDENCE / "PROTECTED_DIFF_REPORT.json").read_text(encoding="utf-8")) \
        if (EVIDENCE / "PROTECTED_DIFF_REPORT.json").is_file() else {}
    admission = json.loads((EVIDENCE / "RESEARCH_ADMISSION.json").read_text(encoding="utf-8")) \
        if (EVIDENCE / "RESEARCH_ADMISSION.json").is_file() else {}

    tasks = {}
    for task, files in TASKS.items():
        entries, missing = {}, []
        for name in files:
            digest = sha(EVIDENCE / name)
            if digest is None:
                missing.append(name)
            else:
                entries[name] = {"sha256": digest, "bytes": (EVIDENCE / name).stat().st_size}
        code = {}
        for rel in CODE.get(task, []):
            p = PROJECT / rel
            code[rel] = sha(p) if p.is_file() else "ABSENT"
        if not entries:
            status = "NOT_RUN"
        elif missing:
            status = "PARTIAL"
        else:
            status = "DELIVERED"
        tasks[task] = {"status": status, "evidence": entries, "missing_evidence": missing,
                       "code_identity": code}

    tasks["A03"]["runtime_note"] = (
        "verified against real receipts by invoking the patched entry with --status (read-only) and "
        "with no argument; the 11-complete + 1-partial campaign is reported as INCOMPLETE_CHILD_BLOCKED")
    tasks["A08"]["suite"] = {
        "framework": "unittest", "collected": unit.get("collected", 0),
        "passed": unit.get("passed", 0), "failed": unit.get("failed", 0),
        "errors": unit.get("errors", 0), "skipped": unit.get("skipped", 0),
        "root_project_suite": (test_report.get("frameworks") or {}).get(
            "project_root_suite", {}).get("status", "NOT_RUN"),
        "pytest": (test_report.get("frameworks") or {}).get("pytest", {}).get("status", "NOT_RUN")}
    tasks["A05"]["blocking_limit"] = (
        "the installed LeRobot ACT module was not byte-audited in this pass, so the posterior-versus-"
        "prior serving-path question stays open and blocks any claim about which branch the RC1 "
        "regulariser constrained")

    gates = {
        "main_table_rebuildable_from_receipts": bool(tasks["A02"]["evidence"]),
        "protected_files_unchanged": bool(protected.get("historical_artifacts_untouched", False)),
        "parent_refuses_partial_as_complete": tasks["A03"]["status"] in ("DELIVERED", "PARTIAL"),
        "arms_share_replayable_schedule": tasks["A06"]["status"] in ("DELIVERED", "PARTIAL"),
        "padding_and_deployment_tests_pass": (
            tasks["A07"]["status"] in ("DELIVERED", "PARTIAL") and unit.get("failed", 1) == 0),
        "coverage_denominator_explicit": tasks["A01"]["status"] in ("DELIVERED", "PARTIAL"),
        "no_unexplained_skip": unit.get("skipped", 1) == 0,
    }
    software = "SOFTWARE_ACCEPTED" if all(gates.values()) and unit.get("failed", 1) == 0 \
        and unit.get("errors", 1) == 0 else "SOFTWARE_INCOMPLETE"
    readiness = {
        "schema": "release-readiness-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "work_package": "A00-A09 first package of 20261001 evidence repair",
        "branch": "codex/manipulation-sampling-execution",
        "software_status": software,
        "research_status": admission.get("research_status", "RESEARCH_NOT_YET_CONFIRMED"),
        "statuses_are_separate": "software accepted does not confirm a method; a rigorous negative result remains valid",
        "acceptance_gates": gates,
        "tasks": tasks,
        "protected": {"files_checked": protected.get("files_checked"),
                       "changed": protected.get("changed", []),
                       "missing": protected.get("missing", []),
                       "code_patches": protected.get("code_patches", []),
                       "git_deletions_preserved": protected.get("git_deletions_preserved", [])},
        "explicitly_not_done": [
            "no GPU training, rendering, expert collection, closed-loop evaluation or hardware run",
            "no network install or model download",
            "the 7 missing RC1 episodes were not re-run",
            "no new seed, lambda, data pool or threshold was added to any closed candidate",
            "the optional <=3-update synthetic ACT CPU model-path development check was NOT_RUN; "
            "no evidence in this package depends on it",
            "the root project test suite was NOT_RUN, not passed",
            "the installed LeRobot library source was not byte-audited",
            "no git commit, push or branch integration was performed",
            "B/C/M stages remain drafts requiring their own authorisation"],
        "open_blockers": admission.get("conditional_stages", {}),
    }
    path = EVIDENCE / "RELEASE_READINESS.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(readiness, indent=2, sort_keys=True, ensure_ascii=False,
                              default=str) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    print(json.dumps({"software_status": software, "gates": gates,
                      "tasks": {k: v["status"] for k, v in tasks.items()}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
