"""Read-only consistency check for NEW v2 drafts, never a launch authority.

No network, subprocesses, credential reads, cloud controls, or file writes.
Exit 2: placeholder draft; 1: invalid; 0: declarations consistent only.
"""
import argparse
import json
import math
from pathlib import Path

KINDS = {"ENVIRONMENT_PREPARATION", "COLLECTION", "TRAINING", "EVALUATION", "RECOVERY_AUDIT"}
LEVELS = {"DRIVE_MOUNT_READBACK", "PROVIDER_READBACK", "FRESH_VM_RESTORE_VERIFIED"}
RESERVES = ("save_reserve_seconds", "sync_reserve_seconds", "shutdown_reserve_seconds", "safety_margin_seconds")


def number(value, *, zero=False, integer=False):
    return (type(value) in (int, float) and (type(value) is int or math.isfinite(value))
            and (value >= 0 if zero else value > 0)
            and (not integer or type(value) is int))


def can_start_unit(elapsed, unit, lease, reserves):
    """Pure arithmetic, not a runtime controller or a current clock check."""
    if not all(number(v, zero=True) for v in (elapsed, unit, lease, *reserves)):
        raise ValueError("Finite nonnegative timing values required")
    return elapsed + unit <= lease - sum(reserves)


def check(document):
    errors = []
    if not isinstance(document, dict):
        return 1, {"status": "INVALID_DECLARATION", "launch_authorized": False, "errors": ["JSON object required"]}
    if document.get("schema") != "doastra.colab.job-draft.v2":
        return 1, {"status": "INVALID_DECLARATION", "launch_authorized": False, "errors": ["Only NEW v2 drafts; do not rewrite frozen v1 jobs"]}
    if document.get("status") == "DRAFT_NOT_LAUNCHABLE":
        return 2, {"status": "DRAFT_NOT_LAUNCHABLE", "launch_authorized": False}
    if document.get("status") != "CANDIDATE_FOR_OWNER_REVIEW":
        errors.append("status must be CANDIDATE_FOR_OWNER_REVIEW; checker cannot create READY")

    def obj(name):
        value = document.get(name)
        if not isinstance(value, dict):
            errors.append(name + " must be an object")
            return {}
        return value

    def text(value, name):
        if not isinstance(value, str) or not value.strip():
            errors.append(name + " requires an explicit value")

    def numeric(group, key, *, zero=False, integer=False):
        value = group.get(key)
        if not number(value, zero=zero, integer=integer):
            errors.append(key + " requires a finite " + ("nonnegative" if zero else "positive")
                          + (" integer" if integer else " number"))
            return None
        return value

    def level(value):
        return isinstance(value, str) and value in LEVELS

    for name in ("job_id", "owner", "authorization_source"):
        text(document.get(name), name)
    scope, runtime, cost = obj("scope"), obj("runtime"), obj("cost")
    pre, budget, storage = obj("preflight"), obj("budget"), obj("storage")
    recovery, monitor, failure = obj("recovery"), obj("monitor"), obj("failure_and_release")
    kind = scope.get("task_kind")
    if not isinstance(kind, str) or kind not in KINDS:
        errors.append("scope.task_kind must select one documented task kind")
        kind = None
    if runtime.get("hardware") not in ("CPU", "GPU"):
        errors.append("runtime.hardware must be CPU or GPU")
    for name in ("session_alias", "endpoint_on_allocation"):
        text(runtime.get(name), "runtime." + name)
    for name in ("authorized_account", "cu_accounting_scope"):
        text(cost.get(name), "cost." + name)
    times = {k: numeric(cost, k) for k in (*RESERVES, "max_lease_seconds", "max_unit_seconds", "max_total_wall_seconds", "authorization_wait_seconds")}
    used_wall = numeric(cost, "consumed_wall_seconds", zero=True)
    used_cu = numeric(cost, "consumed_cu", zero=True)
    total_cu = numeric(cost, "max_total_cu")
    numeric(cost, "max_allocations", integer=True)
    numeric(cost, "max_recovery_attempts", zero=True, integer=True)
    if used_cu is not None and total_cu is not None and used_cu >= total_cu:
        errors.append("No remaining CU budget")
    work_cutoff = None
    if all(v is not None for v in times.values()):
        work_cutoff = times["max_lease_seconds"] - sum(times[k] for k in RESERVES)
        if work_cutoff <= 0 or times["max_unit_seconds"] > work_cutoff:
            errors.append("Lease cannot fit one maximum unit plus all closeout reserves")
        if times["authorization_wait_seconds"] > work_cutoff:
            errors.append("Authorization wait exceeds new-work cutoff")
        if used_wall is not None and used_wall + times["max_lease_seconds"] > times["max_total_wall_seconds"]:
            errors.append("Recovery lease would reset or exceed cumulative wall budget")
    retry = numeric(failure, "sync_retry_budget_seconds", zero=True)
    if retry is not None and times["sync_reserve_seconds"] is not None and retry > times["sync_reserve_seconds"]:
        errors.append("Sync retries exceed reserved synchronization time")
    drive = pre.get("drive_probe", {})
    if not isinstance(drive, dict):
        drive = {}
    if drive.get("status") != "VERIFIED":
        errors.append("Drive write/readback is not declared verified")
    for name in ("receipt", "observed_at_utc"):
        text(drive.get(name), "preflight.drive_probe." + name)
    if not drive.get("endpoint") or drive.get("endpoint") != runtime.get("endpoint_on_allocation"):
        errors.append("Drive probe must bind this exact endpoint")
    if not level(drive.get("evidence_level")):
        errors.append("Drive probe evidence level must be explicit")
    if pre.get("existing_environment_checked") is not True:
        errors.append("Check reusable environment before rebuilding")
    text(pre.get("reuse_or_build_reason"), "preflight.reuse_or_build_reason")
    text(pre.get("capacity_receipt"), "preflight.capacity_receipt")
    text(storage.get("drive_root"), "storage.drive_root")
    byte_values = {k: numeric(budget, k, integer=True) for k in ("min_free_bytes", "checkpoint_reserve_bytes", "max_output_bytes")}
    capacity = {k: numeric(pre, k, integer=True) for k in ("observed_vm_free_bytes", "max_vm_peak_bytes", "max_retained_cloud_bytes", "observed_drive_free_bytes")}
    if all(v is not None for v in byte_values.values()):
        if byte_values["checkpoint_reserve_bytes"] > byte_values["max_output_bytes"]:
            errors.append("Maximum output cannot fit a single committed generation/archive")
        if all(v is not None for v in capacity.values()):
            if capacity["max_vm_peak_bytes"] < byte_values["checkpoint_reserve_bytes"]:
                errors.append("Declared VM peak omits the reserved generation/archive")
            if capacity["observed_vm_free_bytes"] < capacity["max_vm_peak_bytes"] + byte_values["min_free_bytes"]:
                errors.append("VM free space cannot fit declared peak plus floor")
            if capacity["max_retained_cloud_bytes"] > capacity["observed_drive_free_bytes"]:
                errors.append("Drive cannot retain all declared completed output")
    if not level(recovery.get("required_persistence_evidence")):
        errors.append("Choose actual required persistence level, no universal training default")
    text(recovery.get("safe_boundary"), "recovery.safe_boundary")
    mode = runtime.get("deadline_release_mode")
    if mode == "REMOTE_INDEPENDENT":
        text(runtime.get("deadline_release_receipt"), "runtime.deadline_release_receipt")
    elif mode == "LOCAL_CONTROLLER_REQUIRED":
        text(runtime.get("required_local_controller"), "runtime.required_local_controller")
    else:
        errors.append("Declare REMOTE_INDEPENDENT or LOCAL_CONTROLLER_REQUIRED release mode")
    numeric(monitor, "max_readonly_retries", zero=True, integer=True)
    numeric(monitor, "readonly_timeout_seconds")
    if kind in {"TRAINING", "COLLECTION", "EVALUATION"}:
        receipts = recovery.get("qualification_receipts")
        if not isinstance(receipts, list) or not receipts or not all(isinstance(x, str) and x.strip() for x in receipts):
            errors.append("This compute task requires applicable qualification receipt references")
    if kind == "TRAINING":
        text(recovery.get("step_zero_receipt"), "recovery.step_zero_receipt")
        numeric(recovery, "max_unconfirmed_generations", integer=True)
        numeric(recovery, "max_cloud_lag_seconds")
    for group, key in ((cost, "includes_setup_sync_and_failures"), (pre, "peak_includes_install_cache_archive_overlap"),
                       (storage, "retain_all_completed_cloud_checkpoints"), (monitor, "observer_is_readonly"),
                       (failure, "stop_training_on_sync_backpressure"), (failure, "verify_endpoint_released")):
        if group.get(key) is not True:
            errors.append(key + " must remain true")
    if cost.get("purchase_more_units") is not False or recovery.get("reset_cumulative_budget_on_recovery") is not False:
        errors.append("No automatic purchase or cumulative budget reset")
    if recovery.get("irreversible_unit_policy") != "RECONCILE_OPENED_COMMITTED_AND_EXIT_KEEP_UNKNOWN_NO_AUTOMATIC_REPLAY":
        errors.append("Irreversible/UNKNOWN units cannot default to automatic replay")
    return (1 if errors else 0), {
        "status": "INVALID_DECLARATION" if errors else "CONSISTENT_DECLARATION_ONLY",
        "errors": errors, "stop_new_work_after_allocation_seconds": work_cutoff,
        "launch_authorized": False,
        "not_verified": ["human authorization", "receipt authenticity or freshness", "real platform/resources", "scientific admission", "actual lifecycle or bounded I/O"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    args = parser.parse_args()
    try:
        document = json.loads(args.contract.read_text(encoding="utf-8-sig"))
        code, result = check(document)
    except (OSError, ValueError) as error:
        code, result = 1, {"status": "INVALID_INPUT", "error_type": type(error).__name__, "launch_authorized": False}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
