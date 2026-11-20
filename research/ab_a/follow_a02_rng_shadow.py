"""Bounded single writer: wait for the known GPU occupants, then run/archive once."""

import argparse
from datetime import datetime, timezone
import json
import os
import time

import operate_a02_rng_shadow as operation
from a02_cloud_native import write_json


OCCUPANTS = (
    "lotus30/doastra-ab-b-so100-graph-mesa-20261110-001",
    "lotus30/doastra-act-t4-fp32-native-20261104-059",
)


def record(status, **fields):
    value = dict(run_id=operation.RUN_ID, status=status, pid=os.getpid(),
                 observed_utc=datetime.now(timezone.utc).isoformat(), automatic_replay=False, **fields)
    write_json(operation.FOLDER / "FOLLOW_STATUS.json", value)
    print(json.dumps(value), flush=True)
    return value


def occupants(api):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    rows = []
    for ref in OCCUPANTS:
        req = ApiGetKernelSessionStatusRequest()
        req.user_name, req.kernel_slug = ref.split("/")
        req.version_label = "v1"
        rows.append(dict(ref=ref, version=1, status=sdk_read(api, "get_kernel_session_status", req).status.name))
    return rows


def follow(api, source_commit, *, resume_admission_error=False):
    original = operation.runtime.read(operation.FOLDER / "SAVE_RESPONSE.json")
    if original != {"error": operation.CAPACITY_ERROR}:
        raise ValueError("The controller requires the exact original capacity rejection")
    attempt_path = operation.FOLDER / "FOLLOW_ATTEMPT.json"
    intent = dict(
        pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(), source_commit=source_commit,
        capacity_wait_seconds=1800, compute_wait_seconds=2700, transfer_wait_seconds=900,
        original_response=original, immutable_freeze=operation.runtime.original.proof(operation.FOLDER / "FREEZE.json"),
        automatic_replay=False, maximum_additional_save_calls=1)
    if attempt_path.exists():
        previous = operation.runtime.read(attempt_path)
        if (not resume_admission_error or (operation.FOLDER / "FOLLOW_RESUME_001.json").exists()
                or (operation.FOLDER / "SAVE_CAPACITY_RETRY_001.json").exists()
                or operation.runtime.read(operation.FOLDER / "FOLLOW_STATUS.json")["status"] != "RECONCILE_SAME_IDENTITY_AFTER_ERROR"
                or previous["immutable_freeze"] != intent["immutable_freeze"]
                or previous["source_commit"] != source_commit):
            raise FileExistsError("Reconcile the original controller; do not start another")
        write_json(operation.FOLDER / "FOLLOW_RESUME_001.json", dict(**intent, previous_attempt=previous))
        remaining = max(0, datetime.fromisoformat(previous["started_utc"]).timestamp() + 1800 - time.time())
    else:
        if resume_admission_error:
            raise ValueError("Admission recovery requires the original controller evidence")
        write_json(attempt_path, intent)
        remaining = 1800
    deadline = time.monotonic() + remaining
    previous = None
    while True:
        if time.monotonic() >= deadline:
            return record("CAPACITY_WAIT_EXPIRED_NO_COMPUTE", scientific_calls=0)
        operation.publisher.allowed(operation.PUBLISH)
        rows = occupants(api)
        if rows != previous:
            record("WAITING_FOR_KNOWN_GPU_OCCUPANTS", occupants=rows)
            previous = rows
        if time.monotonic() >= deadline:
            return record("CAPACITY_WAIT_EXPIRED_NO_COMPUTE", scientific_calls=0)
        if any(row["status"] in operation.runtime.TERMINAL for row in rows):
            break
        time.sleep(30)
    saved = operation.launch(api, source_commit, retry_capacity=True)
    if saved.get("status") == "PROVIDER_REJECTED_WITHOUT_KERNEL":
        return record("CAPACITY_RETRY_REJECTED_NO_COMPUTE", response=saved, scientific_calls=0)
    record("EXACT_GPU_VERSION_SAVED", saved=saved)
    deadline = time.monotonic() + 2700
    previous = None
    while True:
        observed = operation.observe(api)
        status = observed["provider_status"]
        if status != previous:
            record("COMPUTE_" + status, compute=observed)
            previous = status
        if status in operation.runtime.TERMINAL:
            break
        if time.monotonic() >= deadline:
            return record("OBSERVATION_DEADLINE_RECONCILE_SAME_VERSION", compute=observed)
        time.sleep(30)
    if status != "COMPLETE":
        return record("COMPUTE_TERMINAL_NO_REPLAY", compute=observed)
    operation.publisher.allowed(operation.PUBLISH)
    if not (operation.PUBLISH / "TRANSFER_ATTEMPT.json").exists():
        attempted = operation.publisher.dispatch(source_commit, folder=operation.PUBLISH, bound=operation.binding())
        record("EXACT_ARCHIVE_TRANSFER_DISPATCHED", drive_file_id=attempted["drive_file_id"], head=attempted["head"])
    deadline = time.monotonic() + 900
    while True:
        receipt = operation.publisher.observe(folder=operation.PUBLISH, bound=operation.binding(),
                                              accept=operation.accept, compact_name=operation.RESULT)
        if receipt.get("status") == "A02_RNG_SHADOW_PASS_ENGINEERING_ONLY":
            return record("ACCEPTED_FULL_BYTE_DRIVE", archive=receipt["archive"], compute=receipt["compute"])
        if receipt.get("status") == "CLOUD_TRANSFER_NEEDS_SAME_OBJECT_RECONCILIATION":
            return record("TRANSFER_RECONCILIATION_REQUIRED", receipt=receipt)
        if time.monotonic() >= deadline:
            return record("TRANSFER_OBSERVATION_DEADLINE_RECONCILE_SAME_OBJECT", receipt=receipt)
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--resume-admission-error", action="store_true")
    args = parser.parse_args()
    from research.kaggle_adapter_20261024.account import authenticated_api
    with operation.publisher.writer(operation.PUBLISH):
        try:
            follow(authenticated_api(), args.source_commit, resume_admission_error=args.resume_admission_error)
        except Exception as error:
            # Keep signed URLs, access tokens and session credentials out of logs.
            record("RECONCILE_SAME_IDENTITY_AFTER_ERROR", error_type=type(error).__name__)
            raise SystemExit(1) from None
