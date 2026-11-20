"""Finish the two frozen AB-B seed groups through the existing Save and Drive routes."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from watch_formal import write


CONTRACT = "08550fcb752071c41f3cbbdaa6442a69e098b6366d5884c354856ce900f7031c"
TASK = Path(__file__).resolve().parents[3]
ROOT = TASK.parents[1]
RUNTIME = ROOT / ".runtime/ab_b_local_20261110/bottleneck_formal_002"
MANIFEST = RUNTIME.parent / "bottleneck_inputs_001/staging/AB_B_BOTTLENECK_INPUT.json"
ENTRY = TASK / "research/ab_b/bottleneck_contract.py"
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def invoke(arguments, timeout=180, interpreter=sys.executable):
    env = os.environ.copy()
    proxy = env.get("AB_B_KAGGLE_PROXY", "http://127.0.0.1:1089")
    env.update(HTTP_PROXY=proxy, HTTPS_PROXY=proxy, AB_B_DRIVE_PROXY=proxy)
    env["PYTHONPATH"] = os.pathsep.join(map(str, (
        ROOT, ENTRY.parent, ROOT / ".runtime/ops_ab_b/research/ab_b")))
    process = subprocess.run([interpreter, "-B", *map(str, arguments)], cwd=ROOT,
                             env=env, capture_output=True, timeout=timeout)
    if process.returncode:
        # Transport errors can contain signed URLs. The existing operation
        # writes its local intent before any ambiguous Save or relay dispatch.
        raise RuntimeError(f"{Path(arguments[0]).name} returned {process.returncode}")
    return json.loads(process.stdout)


def action(operation, shard):
    return invoke([ENTRY, operation, "--phase", "formal", "--shard", shard, "--project-root", ROOT])


def quota():
    return invoke(["-m", "research.kaggle_adapter_20261024.account"], 60)["quota"]


def accepted_analysis(control, name):
    path = control / name
    if not path.exists():
        result = invoke([HERE / "analyze_formal.py", RUNTIME, MANIFEST], 240,
                        interpreter=sys._base_executable)
        write(path, result)
    result = read(path)
    if result["contract_id"] != CONTRACT:
        raise ValueError("analysis belongs to another contract")
    return result


def exact_status(folder, shard):
    report = folder / "OBSERVER_REPORT.json"
    if report.exists():
        observed = read(report)
        saved = read(folder / "SAVE_RESPONSE.json")
        if (observed.get("observation_status") == "TERMINAL_OBSERVED"
                and (observed.get("contract_id"), observed.get("shard"), observed.get("kernel_id"),
                     observed.get("version")) == (CONTRACT, shard, saved["kernelId"], saved["versionNumber"])):
            return observed
    return invoke([HERE / "watch_formal.py", "once", folder], 60)


def stopped(shard=None):
    directories = [ROOT, RUNTIME]
    if shard is not None:
        directories.append(RUNTIME / f"shard_{shard:02d}")
    return any((directory / "STOP").exists() for directory in directories)


def process_exists(pid):
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x1000, False, pid)
    if handle:
        kernel.CloseHandle(handle)
        return True
    if ctypes.get_last_error() == 87:
        return False
    raise ctypes.WinError(ctypes.get_last_error())


def advance(control, spec):
    for stage in spec["shards"]:
        shard = stage["id"]
        folder = RUNTIME / f"shard_{shard:02d}"
        if stopped(shard):
            return dict(status="STOP_REQUESTED", shard=shard, terminal=True)
        if (folder / "ARCHIVE_ACCEPTANCE.json").exists():
            continue
        transfer = folder / "drive_relay/TRANSFER_ATTEMPT.json"
        if transfer.exists():
            result = action("observe", shard)
            status = result["status"]
            if status.endswith("RELAY_EVENT_PENDING") and time.time() - transfer.stat().st_mtime > 1200:
                return dict(status="SAME_RELAY_EVENT_RECONCILIATION_REQUIRED", shard=shard, terminal=True)
            return dict(status=status, shard=shard, delay=60,
                        terminal=status.endswith("NEEDS_SAME_OBJECT_RECONCILIATION"))
        if (folder / "SAVE_RESPONSE.json").exists():
            observed = exact_status(folder, shard)
            if (observed["contract_id"], observed["shard"], observed["ref"]) != (CONTRACT, shard, stage["cloud_ref"]):
                raise ValueError("unexpected observed formal Save identity")
            if observed["provider_status"] == "COMPLETE":
                if stopped(shard):
                    return dict(status="STOP_REQUESTED", shard=shard, terminal=True)
                return dict(status=action("publish", shard)["status"], shard=shard, delay=60)
            if observed["provider_status"] in {"RUNNING", "QUEUED", "CANCEL_REQUESTED"}:
                return dict(status=observed["provider_status"], shard=shard, delay=300, observation=observed)
            return dict(status="PROVIDER_TERMINAL_RECONCILIATION", shard=shard, terminal=True, observation=observed)
        if (folder / "SAVE_ATTEMPT.json").exists() or shard == 1:
            return dict(status="EXACT_SAVE_RECONCILIATION_REQUIRED", shard=shard, terminal=True)
        prefix = accepted_analysis(control, "FIRST_GROUP_AUDIT.json")
        rows = prefix["shards"]
        if (prefix["missing_unaccepted_shards"] != [2] or len(rows) != 1 or rows[0]["status"] != "COMPLETE"
                or rows[0]["counts"]["optimizer_updates"] != 3000 or len(rows[0]["evaluations"]) != 60
                or any(row["status"] in {"NOT_RUN", "TECHNICAL_UNKNOWN"} for row in rows[0]["evaluations"])
                or len(rows[0]["physical_roots"]) != 20):
            return dict(status="FIRST_GROUP_INCOMPLETE", shard=1, terminal=True)
        if prefix["timing"]["observed_stage_remaining_under_upper_seconds"] < stage["lease_seconds"]:
            return dict(status="REMAINING_STAGE_TIME_INSUFFICIENT", shard=shard, terminal=True)
        available = quota()
        gpu = available["gpuQuota"]
        total, used, reserved = (float(gpu[key].removesuffix("s"))
                                 for key in ("totalTimeAllowed", "timeUsed", "timeReserved"))
        free = total - used - reserved
        if gpu.get("isPayToScaleEnabled") is True:
            return dict(status="FREE_QUOTA_ONLY_REQUIRED", shard=shard, terminal=True)
        if free < stage["lease_seconds"]:
            return dict(status="WAITING_FOR_FREE_GPU_QUOTA", shard=shard, delay=1800,
                        free_seconds=free, required_seconds=stage["lease_seconds"],
                        quota_refresh_utc=available.get("quotaRefreshTime"))
        if stopped(shard):
            return dict(status="STOP_REQUESTED", shard=shard, terminal=True)
        prepared = folder / "SHARD_PREPARED.json"
        if not prepared.exists():
            action("prepare", shard)
        elif datetime.now(timezone.utc) >= datetime.fromisoformat(read(prepared)["latest_compute_start_utc"]):
            action("refresh-unsent", shard)
        if stopped(shard):
            return dict(status="STOP_REQUESTED", shard=shard, terminal=True)
        response = action("submit", shard)
        return dict(status="SUBMITTED", shard=shard, delay=300, save=response)
    final = accepted_analysis(control, "FORMAL_AUDIT.json")
    fully_executed = (not final["missing_unaccepted_shards"]
                     and all(row["status"] == "COMPLETE" for row in final["shards"])
                     and final["cumulative_attempts"]["optimizer_updates"] == 6000
                     and sum(len(row["evaluations"]) for row in final["shards"]) == 120)
    return dict(status="FORMAL_AUDIT_COMPLETE" if fully_executed else "FORMAL_AUDIT_INCOMPLETE",
                terminal=True, audit_path=str(control / "FORMAL_AUDIT.json"),
                decision=final["analysis"]["decision"])


def run(control, deadline):
    spec = read(RUNTIME / "CONTRACT_FROZEN.json")
    claimed = spec.pop("contract_id")
    digest = sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if claimed != CONTRACT or digest != CONTRACT:
        raise ValueError("the exact formal contract is required")
    with (control / "OWNER.json").open("x", encoding="utf8") as stream:
        json.dump(dict(pid=os.getpid(), contract_id=CONTRACT, started_utc=datetime.now(timezone.utc).isoformat(),
                       observation_deadline_utc=deadline.isoformat()), stream)
    failures = 0
    while datetime.now(timezone.utc) < deadline:
        try:
            state = advance(control, spec)
            failures = 0
        except (RuntimeError, OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
            failures += 1
            state = dict(status="OPERATION_NEEDS_RECONCILIATION" if failures >= 3 else "OPERATION_READ_OR_CALL_RETRY",
                         error_type=type(error).__name__, consecutive_errors=failures,
                         terminal=failures >= 3, delay=120)
        state.update(contract_id=CONTRACT, at=datetime.now(timezone.utc).isoformat(), automatic_replay=False)
        write(control / "STATUS.json", state)
        if state.get("terminal"):
            write(control / "REPORT.json", state)
            return
        wake = min(time.time() + state.get("delay", 300), deadline.timestamp())
        while time.time() < wake:
            if stopped(state.get("shard")):
                break
            time.sleep(min(30, max(0, wake - time.time())))
    write(control / "REPORT.json", dict(status="CONTINUATION_WINDOW_ELAPSED", contract_id=CONTRACT,
          at=datetime.now(timezone.utc).isoformat(), automatic_replay=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", required=True, type=datetime.fromisoformat)
    parser.add_argument("--attempt", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    if args.until.tzinfo is None or not 0 < (args.until-datetime.now(timezone.utc)).total_seconds() <= 72*3600:
        parser.error("use a UTC offset and a bounded future time within 72 hours")
    if args.attempt > 1:
        previous = RUNTIME / f"continuation_{args.attempt-1:03d}"
        previous_owner = read(previous / "OWNER.json")
        previous_report = read(previous / "REPORT.json")
        if (previous_owner["contract_id"] != CONTRACT or previous_report["contract_id"] != CONTRACT
                or not previous_report.get("terminal") or process_exists(previous_owner["pid"])):
            parser.error("the exact previous controller must have closed and its process exited")
    controller = RUNTIME / f"continuation_{args.attempt:03d}"
    controller.mkdir(exist_ok=True)
    run(controller, args.until)
