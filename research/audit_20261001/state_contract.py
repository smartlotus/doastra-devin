"""A03: state, authorisation and operation-safety contract (CPU, no imports of lab code).

Separates engineering / data / scientific status, decodes the legacy ambiguous exit code,
and refuses to aggregate a campaign as COMPLETE while any expected job lacks a valid
terminal receipt.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

SCHEMA = "research-job-v2"

ENGINEERING = ("PASS", "FAIL", "BLOCKED", "NOT_RUN")
DATA = ("COMPLETE", "INCOMPLETE", "CORRUPT", "UNAVAILABLE")
SCIENTIFIC = ("NOT_ASSESSED", "POSITIVE_DEV", "NEGATIVE_VALID", "INCONCLUSIVE",
              "TECHNICALLY_INADMISSIBLE", "CONFIRMED")

# The new entry points defined by 04 section 1.
EXIT_CODES = {0: "REQUEST_SUCCEEDED", 2: "INVALID_ARGUMENT_OR_CONTRACT", 3: "PAUSED",
              4: "BUDGET_EXHAUSTED", 5: "EXECUTION_FAILED", 6: "GATED_OR_BLOCKED"}

# Historical convention: the lab CLI returned 3 for pause, budget exhaustion and an
# incomplete-but-recorded evaluation alike. A legacy adapter must decode it from the run's
# own structured progress status, never from the number alone.
LEGACY_TERMINAL_STATUS = {
    "COMPLETE": ("COMPLETE", "child_satisfied"),
    "PAUSED": ("INCOMPLETE", "stop_queue"),
    "BUDGET_EXHAUSTED": ("INCOMPLETE", "terminate_budget_identity"),
    "FAILED": ("CORRUPT", "block_dependents"),
}
REQUIRED_MANIFEST_FIELDS = (
    "schema_version", "protocol_id", "protocol_digest", "job_id", "task_id",
    "task_contract_sha256", "input_contract_sha256", "action_contract_sha256",
    "source_closure_sha256", "dataset_sha256", "cohort_id", "optimizer_seed", "arm",
    "stage", "conditions", "budget_active_seconds", "authorization_digest")
BAD_VALUES = {"", "TODO", "UNBOUND", "None", "null", None}
SHA_LEN = 64


def _is_sha(value) -> bool:
    return (isinstance(value, str) and len(value) == SHA_LEN
            and all(c in "0123456789abcdef" for c in value.lower()))


def validate_job_record(job: dict) -> list:
    """Fail closed: unknown fields, missing fields and placeholder values are all defects."""
    errors = []
    if job.get("schema_version") != SCHEMA:
        errors.append(f"schema_version must be {SCHEMA}, got {job.get('schema_version')!r}")
    for field in REQUIRED_MANIFEST_FIELDS:
        if field not in job:
            errors.append(f"missing required field {field}")
            continue
        value = job[field]
        if isinstance(value, (str, type(None))) and value in BAD_VALUES:
            errors.append(f"field {field} is a placeholder: {value!r}")
        elif isinstance(value, (list, dict)) and not value:
            errors.append(f"field {field} is empty")
    for field in ("protocol_digest", "task_contract_sha256", "input_contract_sha256",
                  "action_contract_sha256", "source_closure_sha256", "dataset_sha256",
                  "authorization_digest"):
        if field in job and not _is_sha(job[field]):
            errors.append(f"{field} is not a sha256 hex digest: {job.get(field)!r}")
    if not isinstance(job.get("optimizer_seed"), int) or isinstance(job.get("optimizer_seed"), bool):
        errors.append("optimizer_seed must be an int")
    budget = job.get("budget_active_seconds")
    if not isinstance(budget, (int, float)) or isinstance(budget, bool) or budget < 0 \
            or budget != budget or budget == float("inf"):
        errors.append("budget_active_seconds must be a finite non-negative number")
    if not isinstance(job.get("conditions"), list) or not job.get("conditions"):
        errors.append("conditions must be a non-empty list")
    for field in job:
        if field not in REQUIRED_MANIFEST_FIELDS and field not in _OPTIONAL_FIELDS:
            errors.append(f"unrecognised field {field} (unknown fields fail closed)")
    return errors


_OPTIONAL_FIELDS = {"planned_jobs", "observed_jobs", "eligible_jobs", "exclusions",
                    "missing_jobs", "started_at_utc", "ended_at_utc", "status",
                    "updates_planned", "updates_completed", "checkpoint_sha256", "active_seconds",
                    "wall_seconds", "budget_compliant", "failure_type", "parent_job_id",
                    "recovery_sessions", "note"}


def decode_child_receipt(receipt: dict, *, returncode: int | None = None):
    """Map a child's structured receipt (plus legacy exit code) onto the three statuses."""
    status = (receipt or {}).get("status")
    engineering, data, scientific, action = None, None, None, None
    if status in LEGACY_TERMINAL_STATUS:
        data, action = LEGACY_TERMINAL_STATUS[status]
        engineering = {"COMPLETE": "PASS", "FAILED": "FAIL"}.get(
            status, "BLOCKED" if status == "PAUSED" else "BLOCKED")
        scientific = "NOT_ASSESSED"
    elif status is None:
        engineering, data, scientific = "BLOCKED", "UNAVAILABLE", "NOT_ASSESSED"
        action = "no_structured_status_in_receipt"
    else:
        engineering, data, scientific = "FAIL", "CORRUPT", "NOT_ASSESSED"
        action = f"unrecognised_child_status:{status}"
    completed = int((receipt or {}).get("completed_jobs") or 0)
    planned = int((receipt or {}).get("planned_jobs") or 0)
    if data == "COMPLETE" and planned and completed < planned:
        data = "INCOMPLETE"
        engineering = "BLOCKED"
        action = "refused_complete_because_receipt_counts_fall_short"
    budget_compliant = (receipt or {}).get("budget_compliant")
    return {
        "engineering_status": engineering, "data_status": data,
        "scientific_status": scientific, "parent_action": action,
        "legacy_returncode": returncode,
        "legacy_returncode_meaning": EXIT_CODES.get(returncode, "UNKNOWN_RETURNCODE"),
        "budget_compliant": budget_compliant,
        "collected_equals_budget_compliant": False,
    }


def campaign_state(expected_job_ids, job_results: dict, *, authorization_ok: bool,
                   stop_present: bool, contract_errors=None) -> dict:
    """A campaign is COMPLETE only if every expected job has a valid terminal receipt.

    job_results maps job_id -> decode_child_receipt() output. A PAUSED or
    BUDGET_EXHAUSTED child never counts toward completion, and exit code 3 is not
    treated as done.
    """
    expected = list(expected_job_ids)
    unexpected = sorted(set(job_results) - set(expected))
    missing = sorted(set(expected) - set(job_results))
    counts = {s: 0 for s in ("COMPLETE", "INCOMPLETE", "CORRUPT", "UNAVAILABLE")}
    blocked = []
    for job_id, res in job_results.items():
        if job_id not in expected:
            continue
        counts[res["data_status"]] = counts.get(res["data_status"], 0) + 1
        if res["parent_action"] in ("stop_queue", "terminate_budget_identity",
                                    "block_dependents"):
            blocked.append({"job_id": job_id, "parent_action": res["parent_action"]})
    all_complete = bool(expected) and not missing and not unexpected and \
        counts["COMPLETE"] == len(expected) and not contract_errors and authorization_ok \
        and not stop_present
    if not authorization_ok:
        verdict = "BLOCKED_NOT_AUTHORIZED"
    elif stop_present:
        verdict = "PAUSED_STOP_PRESENT"
    elif contract_errors:
        verdict = "BLOCKED_CONTRACT_INVALID"
    elif unexpected:
        verdict = "BLOCKED_UNEXPECTED_JOBS"
    elif missing:
        verdict = "INCOMPLETE_MISSING_RECEIPTS"
    elif blocked:
        verdict = "INCOMPLETE_CHILD_BLOCKED"
    elif all_complete:
        verdict = "COMPLETE"
    else:
        verdict = "INCOMPLETE"
    return {
        "verdict": verdict, "campaign_complete": all_complete,
        "expected_jobs": len(expected), "jobs_with_receipt": len(job_results) - len(unexpected),
        "missing_jobs": missing, "unexpected_jobs": unexpected,
        "data_status_counts": counts, "blocked_children": blocked,
        "contract_errors": list(contract_errors or []),
        "pause_is_not_failure": True, "technical_failure_is_not_policy_failure": True,
        "exit_3_is_not_completion": True,
        "note": "collection completeness and budget compliance are separate fields",
    }


def resolve_stop_path(project_root: Path) -> Path:
    """Single authoritative STOP location: the project root, not extensions/STOP.

    The historical drivers used LAB.parent, which resolves one level too high for the
    project root guard while the low-level runtime still checks the root STOP.
    """
    return Path(project_root) / "STOP"


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def self_test_fixture() -> dict:
    """The counterexample the acceptance gate names: 11 complete + 1 partial."""
    expected = [f"job{i:02d}" for i in range(12)]
    results = {}
    for i, job_id in enumerate(expected):
        if i < 11:
            results[job_id] = decode_child_receipt(
                {"status": "COMPLETE", "planned_jobs": 125, "completed_jobs": 125,
                 "budget_compliant": True}, returncode=0)
        else:
            results[job_id] = decode_child_receipt(
                {"status": "BUDGET_EXHAUSTED", "planned_jobs": 125, "completed_jobs": 118,
                 "budget_compliant": False}, returncode=3)
    return {
        "eleven_complete_one_partial": campaign_state(
            expected, results, authorization_ok=True, stop_present=False),
        "no_authorization": campaign_state(
            expected[:1], {"job00": results["job00"]}, authorization_ok=False,
            stop_present=False),
        "stop_present": campaign_state(expected[:1], {"job00": results["job00"]},
                                       authorization_ok=True, stop_present=True),
        "unknown_field_fail_closed": validate_job_record({
            "schema_version": SCHEMA, "protocol_id": "P", "protocol_digest": digest(1),
            "job_id": "j", "task_id": "cubeplace", "task_contract_sha256": digest(2),
            "input_contract_sha256": digest(3), "action_contract_sha256": digest(4),
            "source_closure_sha256": digest(5), "dataset_sha256": digest(6),
            "cohort_id": "c", "optimizer_seed": 1, "arm": "PAIRED_BC", "stage": "train",
            "conditions": ["home"], "budget_active_seconds": 600,
            "authorization_digest": digest(7), "surprise_field": 1}),
        "placeholder_fail_closed": validate_job_record({
            "schema_version": SCHEMA, "protocol_id": "TODO", "protocol_digest": "UNBOUND",
            "job_id": "j", "task_id": "cubeplace", "task_contract_sha256": "",
            "input_contract_sha256": digest(3), "action_contract_sha256": digest(4),
            "source_closure_sha256": digest(5), "dataset_sha256": digest(6),
            "cohort_id": "c", "optimizer_seed": "1", "arm": "A", "stage": "train",
            "conditions": [], "budget_active_seconds": -5, "authorization_digest": digest(7)}),
    }


def main() -> int:
    out = Path(__file__).resolve().parents[2] / "reports" / "research_audit_20261001" / "rev_001"
    contract = {
        "schema": "driver-state-contract-v1",
        "status_spaces": {"engineering": ENGINEERING, "data": DATA, "scientific": SCIENTIFIC},
        "new_exit_codes": EXIT_CODES,
        "legacy_exit_3_meanings": ["PAUSED", "BUDGET_EXHAUSTED", "incomplete-but-recorded"],
        "legacy_adapter_rule": "decode from the child's structured status field; a bare exit code never establishes completion",
        "parent_rules": [
            "PAUSED stops the queue", "BUDGET_EXHAUSTED terminates that budget identity",
            "FAILED blocks dependent nodes", "COMPLETE requires joint validation of the "
            "planned job set, per-job receipts and budget compliance"],
        "stop_path": "project root STOP is authoritative; extensions/STOP is not",
        "invariants": ["pause is not failure", "technical failure is not policy failure",
                       "collection complete != budget compliant", "missing stays missing"],
        "self_test_fixture": self_test_fixture(),
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "DRIVER_STATE_CONTRACT.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(contract, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    fixture = contract["self_test_fixture"]
    print(json.dumps({
        "eleven_complete_one_partial_verdict": fixture["eleven_complete_one_partial"]["verdict"],
        "campaign_complete": fixture["eleven_complete_one_partial"]["campaign_complete"],
        "no_auth": fixture["no_authorization"]["verdict"],
        "stop": fixture["stop_present"]["verdict"],
        "unknown_field_errors": len(fixture["unknown_field_fail_closed"]),
        "placeholder_errors": len(fixture["placeholder_fail_closed"]),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
