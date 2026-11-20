"""One-shot, branch-local supervisor for the frozen budget microprofile."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "src"))

from manipulation_lab.learning import TrainSpec, runtime_identity
from manipulation_lab.budget import budget_contract
from manipulation_lab.runtime import Blocked, preflight
from manipulation_lab.specs import TaskSpec
from manipulation_lab.storage import ROOT, digest, file_hash, identity, inside, read_json, write_json


PROFILE_ID = "budget_microprofile_20260924_001"
SPEC_PATH = ROOT / "reports/training_budget_audit_20260924/timing_001/MICROPROFILE_SPEC.json"
RESULT_PATH = SPEC_PATH.parent / "MICROPROFILE.json"
EXPECTED_BUDGET = {
    "updates_per_arm_max": 20,
    "active_seconds_per_arm_max": 60,
    "total_active_seconds_max": 120,
    "whole_wall_window_seconds_max": 180,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_json(path):
    try:
        return read_json(path) if path.is_file() else None
    except (OSError, ValueError):
        return None


def validate_static_spec(path):
    path = inside(path)
    require(path == SPEC_PATH.resolve(), "One-click launcher accepts only its frozen microprofile spec")
    spec = read_json(path)
    require(spec.get("schema_version") == "training-budget-microprofile-candidate-v1"
            and spec.get("profile_id") == PROFILE_ID and spec.get("status") == "PREPARED_NOT_RUN",
            "Microprofile identity/status drift")
    require(spec.get("effect_metrics_permitted") is False and spec.get("rollout_permitted") is False,
            "This launcher is for engineering timing only")
    budget = spec.get("budget")
    require(isinstance(budget, dict), "Microprofile budget is missing")
    for name, expected in EXPECTED_BUDGET.items():
        require(type(budget.get(name)) is int and budget[name] == expected,
                f"Microprofile {name} must stay frozen at {expected}")
    order = spec.get("arm_order")
    require(order == ["uniform", "motion_balanced"] and [row.get("name") for row in spec.get("arms", [])] == order,
            "Microprofile must contain exactly the frozen sequential arms")
    require(not RESULT_PATH.exists(), "MICROPROFILE.json already exists; this run identity is spent")
    require(not (ROOT / ".runtime/worker.lock").exists(), "Manipulation-lab worker lock exists")
    require(not (ROOT / ".runtime/STOP").exists(), "Manipulation-lab STOP is active")
    existing_operator_stop = os.environ.get("MANIPULATION_LAB_STOP")
    if existing_operator_stop:
        require(not inside(existing_operator_stop).exists(), "An existing branch-local operator STOP is active")

    source = spec.get("source_identity", {})
    for relative, expected_hash in source.get("key_code_file_sha256", {}).items():
        require(file_hash(inside(relative)) == expected_hash, f"Frozen code file drift: {relative}")
    dataset = spec["input"]
    dataset_path = inside(dataset["dataset_path"])
    subset_path = inside(dataset["subset_manifest_path"])
    require(file_hash(dataset_path / "bundle.json") == dataset["dataset_bundle_sha256"],
            "Frozen dataset bundle changed")
    require(file_hash(subset_path) == dataset["subset_manifest_sha256"],
            "Frozen train subset changed")
    bundle = read_json(dataset_path / "bundle.json")["payload"]
    current_code = digest(identity(TaskSpec(**bundle["task_contract"]["spec"]), True))
    require(current_code == source.get("code_identity_sha256"), "Frozen source identity changed")
    require(runtime_identity() == source.get("runtime_expected_from_experiment_002"),
            "LeRobot runtime identity changed")

    seeds = spec.get("candidate_seed_audit", {})
    chosen = {seeds.get("initialization_seed"), seeds.get("sampler_seed"), seeds.get("order_seed")}
    require(chosen == {86201, 86202, 86203}, "Fresh microprofile seeds changed")
    require(not chosen & {row["seed"] for row in bundle["attempts"]},
            "Microprofile seed overlaps a source demonstration")
    for manifest_path in (ROOT / ".runtime/training").glob("*/manifest.json"):
        training = read_json(manifest_path).get("identity", {}).get("training", {})
        require(not chosen & {training.get("seed"), training.get("sampler_seed")},
                "Microprofile seed overlaps an existing branch training run")

    configs = []
    for arm in spec["arms"]:
        mode = arm["name"]
        config_path = inside(arm["config_path"])
        run_path = inside(arm["run_path"])
        require(config_path == (ROOT / "configs" / f"budget_microprofile_20260924_001_{mode}.json").resolve(),
                f"Unexpected {mode} config path")
        require(run_path == (ROOT / ".runtime/training" / f"budget_microprofile_20260924_001_{mode}").resolve(),
                f"Unexpected {mode} run path")
        require(not run_path.exists(), f"Exact {mode} run already exists; do not overwrite or rename it")
        require(file_hash(config_path) == arm["config_sha256"], f"{mode} config checksum changed")
        values = read_json(config_path)
        require(asdict(TrainSpec(**values)) == values, f"{mode} TrainSpec defaults or fields changed")
        require(values == {**spec["common_train_spec_excluding_sampling_mode"], "sampling_mode": mode},
                f"{mode} config differs from the frozen common contract")
        require(values["purpose"] == "development_only" and values["resource_scope"] == "manipulation_lab"
                and values["device"] == "cuda" and values["updates"] == 20 and values["max_seconds"] == 60,
                f"{mode} is outside the bounded engineering scope")
        configs.append((arm, run_path))
    return spec, configs


def should_start_second_arm(remaining_wall_seconds, arm_cap_seconds):
    return remaining_wall_seconds >= arm_cap_seconds


def monitor_child(process, *, deadline, request_stop, status_reader,
                  clock=time.monotonic, sleep=time.sleep, output=print):
    stop_requested = False
    next_display = clock()
    while process.poll() is None:
        now = clock()
        if now >= deadline and not stop_requested:
            request_stop("whole_wall_window_exhausted")
            stop_requested = True
        if now >= next_display:
            row = status_reader() or {}
            raw_active = row.get("active_total_seconds", row.get("elapsed_seconds", 0.0))
            active = (float(raw_active) if isinstance(raw_active, (int, float))
                      and not isinstance(raw_active, bool) and math.isfinite(raw_active) else 0.0)
            output(f"step {row.get('done', 0)}/{row.get('total', 20)} "
                   f"active {active:.1f}/60s "
                   f"window remaining {max(0.0, deadline-now):.1f}s "
                   f"{row.get('status', 'STARTING')}")
            next_display = now + 2
        sleep(0.5)
    return process.returncode, stop_requested


def collect_arm(arm, run, log_path, exit_code):
    report_path = run / "TRAINING_REPORT.json"
    ledger_path = run / "BUDGET_LEDGER.json"
    manifest_path = run / "manifest.json"
    report, ledger, manifest = safe_json(report_path), safe_json(ledger_path), safe_json(manifest_path)
    row = {"arm": arm["name"], "run_path": arm["run_path"], "config_sha256": arm["config_sha256"],
           "worker_exit_code": exit_code, "log_path": str(log_path.relative_to(ROOT)).replace("\\", "/"),
           "report_present": report is not None, "checkpoint_valid": False, "trace_valid": False}
    if report is None or ledger is None or manifest is None:
        row["status"] = "NO_REPORT_OR_LEDGER"
        return row
    config = read_json(inside(arm["config_path"]))
    row.update(status=report.get("status", "UNKNOWN"), steps=report.get("steps"),
               planned=report.get("planned"), active_total_seconds=report.get("active_total_seconds"),
               wall_seconds=report.get("wall_seconds"), budget_compliant=report.get("budget_compliant"),
               overrun_seconds=report.get("overrun_seconds"),
               final_validation_l1=report.get("final_validation_l1"),
               stage_seconds=ledger.get("stage_seconds"),
               accounted_active_stage_seconds=ledger.get("accounted_active_stage_seconds"),
               unattributed_active_seconds=ledger.get("unattributed_active_seconds"),
               manifest_sha256=file_hash(manifest_path), report_sha256=file_hash(report_path),
               ledger_sha256=file_hash(ledger_path))
    if (manifest.get("identity", {}).get("training") != config
            or manifest.get("budget_contract") != budget_contract(config)
            or report.get("budget_contract") != budget_contract(config)
            or ledger.get("budget_contract") != budget_contract(config)):
        row["status"] = "INVALID_TRAINING_IDENTITY"
        return row
    active = report.get("active_total_seconds")
    accounted = ledger.get("accounted_active_stage_seconds")
    unattributed = ledger.get("unattributed_active_seconds")
    numbers = (active, report.get("wall_seconds"), accounted, unattributed,
               ledger.get("active_total_seconds"), report.get("overrun_seconds"))
    if (report.get("budget_contract_version") != 2 or ledger.get("budget_contract_version") != 2
            or ledger.get("status") != report.get("status")
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or value < 0 for value in numbers)
            or not math.isclose(active, ledger["active_total_seconds"], rel_tol=0, abs_tol=1e-6)
            or not math.isclose(accounted + unattributed, active, rel_tol=0, abs_tol=1e-6)
            or type(report.get("steps")) is not int or not 0 <= report["steps"] <= 20):
        row["status"] = "INVALID_BUDGET_REPORT"
        return row
    archive = run / "source.zip"
    row["source_archive_valid"] = archive.is_file() and file_hash(archive) == manifest.get("source_archive_sha256")
    if not row["source_archive_valid"]:
        row["status"] = "INVALID_SOURCE_ARCHIVE"
        return row
    checkpoint_name = report.get("checkpoint")
    if checkpoint_name:
        checkpoint = inside(checkpoint_name)
        if run in checkpoint.parents and (checkpoint / "checkpoint.json").is_file() and (checkpoint / "state.pt").is_file():
            receipt = read_json(checkpoint / "checkpoint.json")
            row["checkpoint_step"] = receipt.get("step")
            row["checkpoint_sha256"] = receipt.get("sha256")
            row["checkpoint_valid"] = (receipt.get("step") == report.get("steps")
                                       and receipt.get("identity") == manifest.get("identity_hash")
                                       and file_hash(checkpoint / "state.pt") == receipt.get("sha256"))
    trace = run / "SAMPLING_TRACE.json"
    if trace.is_file():
        row["trace_sha256"] = file_hash(trace)
        trace_record = read_json(trace)
        updates = trace_record.get("updates")
        row["trace_valid"] = (row["trace_sha256"] == report.get("sampling_trace_sha256")
                              and trace_record.get("updates_recorded") == report.get("steps")
                              and isinstance(updates, list) and len(updates) == report.get("steps")
                              and trace_record.get("status") == ("complete" if report.get("complete") else "partial"))
    if report.get("checkpoint_committed") and not row["checkpoint_valid"]:
        row["status"] = "INVALID_CHECKPOINT"
    elif not row["trace_valid"]:
        row["status"] = "INVALID_TRACE"
    return row


def launch(spec_path):
    spec, arms = validate_static_spec(spec_path)
    powershell = shutil.which("powershell.exe") or shutil.which("pwsh.exe")
    require(powershell is not None, "Windows PowerShell is required to use scripts/run.ps1")
    claim = ROOT / ".runtime/control/budget_microprofile_20260924_001.launch.lock"
    token = {"pid": os.getpid(), "created_at_epoch": time.time(), "profile_id": PROFILE_ID}
    write_json(claim, token)
    attempt = uuid.uuid4().hex[:12]
    stop_marker = ROOT / ".runtime/control" / f"{PROFILE_ID}_{attempt}.STOP"
    attempted = []
    start_mono = start_epoch = deadline = None
    deadline_stop = interrupted = False
    blocked_reason = None
    try:
        preflight(render=True, scope="manipulation_lab", run=arms[0][1])
        print("Branch GPU preflight passed. Starting bounded engineering microprofile.", flush=True)
        start_mono, start_epoch = time.monotonic(), time.time()
        deadline = start_mono + spec["budget"]["whole_wall_window_seconds_max"]
        for index, (arm, run) in enumerate(arms):
            remaining = deadline - time.monotonic()
            if index and not should_start_second_arm(remaining, spec["budget"]["active_seconds_per_arm_max"]):
                blocked_reason = "Not enough whole-window time remains to admit the second arm"
                break
            if index:
                try:
                    preflight(render=True, scope="manipulation_lab", run=run)
                except Blocked as exc:
                    blocked_reason = f"Second-arm branch preflight blocked: {exc}"
                    break
                remaining = deadline - time.monotonic()
                if not should_start_second_arm(remaining, spec["budget"]["active_seconds_per_arm_max"]):
                    blocked_reason = "Second-arm preflight consumed the required whole-window headroom"
                    break
            log_path = SPEC_PATH.parent / f"{PROFILE_ID}_{attempt}_{arm['name']}.log"
            command = [powershell, "-NoProfile", "-File", str(ROOT / "scripts/run.ps1"), "train",
                       "--run", arm["run_path"], "--config", arm["config_path"],
                       "--dataset", spec["input"]["dataset_path"]]
            env = os.environ.copy()
            env["MANIPULATION_LAB_STOP"] = str(stop_marker)
            creation_flags = (getattr(subprocess, "CREATE_NO_WINDOW", 0) |
                              getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)) if os.name == "nt" else 0

            def request_stop(reason):
                nonlocal blocked_reason
                if not stop_marker.exists():
                    try:
                        write_json(stop_marker, {"profile_id": PROFILE_ID, "reason": reason,
                                                 "requested_at_epoch": time.time()})
                        print(f"\nSafe STOP requested: {reason}; waiting for a committed checkpoint.", flush=True)
                    except OSError as exc:
                        blocked_reason = f"STOP marker write failed; worker still has its per-arm cap: {exc}"
                        print(f"\n{blocked_reason}", file=sys.stderr, flush=True)

            with log_path.open("x", encoding="utf-8", newline="\n") as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                         stderr=subprocess.STDOUT, creationflags=creation_flags)
                print(f"{arm['name']} started, PID {child.pid}; log {log_path}", flush=True)
                try:
                    exit_code, stopped = monitor_child(
                        child, deadline=deadline, request_stop=request_stop,
                        status_reader=lambda: safe_json(run / "progress.json"),
                        output=lambda line: print(f"\r{arm['name']}: {line}  ", end="", flush=True))
                    deadline_stop = deadline_stop or stopped
                except KeyboardInterrupt:
                    request_stop("operator_keyboard_interrupt")
                    interrupted = True
                    while child.poll() is None:
                        try:
                            time.sleep(0.5)
                        except KeyboardInterrupt:
                            print("Waiting for the worker to commit its checkpoint; STOP is already requested.", flush=True)
                    exit_code = child.returncode
                except Exception as exc:
                    request_stop("supervisor_monitor_error")
                    blocked_reason = f"Supervisor monitor error: {type(exc).__name__}: {exc}"
                    while child.poll() is None:
                        try:
                            time.sleep(0.5)
                        except KeyboardInterrupt:
                            print("Waiting for the worker to commit its checkpoint; STOP is already requested.", flush=True)
                    exit_code = child.returncode
                print(flush=True)
            try:
                row = collect_arm(arm, run, log_path, exit_code)
            except (Exception, KeyboardInterrupt) as exc:
                interrupted = interrupted or isinstance(exc, KeyboardInterrupt)
                row = {"arm": arm["name"], "run_path": arm["run_path"],
                       "config_sha256": arm["config_sha256"],
                       "worker_exit_code": exit_code,
                       "log_path": str(log_path.relative_to(ROOT)).replace("\\", "/"),
                       "status": "ARTIFACT_INSPECTION_ERROR",
                       "error": f"{type(exc).__name__}: {exc}"}
                blocked_reason = "Worker artifacts could not be verified"
            attempted.append(row)
            print(f"{arm['name']} finished: {row['status']} at {row.get('steps', 0)}/20 updates.", flush=True)
            if interrupted or deadline_stop or time.monotonic() >= deadline:
                break
            if row["status"] not in ("COMPLETE", "BUDGET_EXHAUSTED") or row.get("budget_compliant") is not True:
                blocked_reason = f"First arm did not pass its engineering exit gate: {row['status']}"
                break
            if row.get("checkpoint_valid") is not True or row.get("trace_valid") is not True:
                blocked_reason = f"First arm evidence is incomplete: {row['status']}"
                break
    except Blocked as exc:
        blocked_reason = f"Branch GPU preflight blocked: {exc}"
        if start_mono is None:
            print(blocked_reason, file=sys.stderr)
            return 3
    finally:
        if claim.is_file() and read_json(claim) == token:
            claim.unlink()

    if start_mono is None:
        return 3
    whole_wall = time.monotonic() - start_mono
    total_active = sum(
        value for row in attempted
        for value in (row.get("active_total_seconds"),)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value) and value >= 0)
    all_complete = len(attempted) == 2 and all(
        row.get("status") == "COMPLETE" and row.get("steps") == 20
        and row.get("budget_compliant") is True and row.get("checkpoint_valid") is True
        and row.get("trace_valid") is True
        and isinstance(row.get("final_validation_l1"), (int, float))
        and not isinstance(row.get("final_validation_l1"), bool)
        and math.isfinite(row["final_validation_l1"])
        for row in attempted)
    if any(row.get("status") == "BUDGET_OVERRUN" for row in attempted):
        status = "BUDGET_OVERRUN"
    elif whole_wall > spec["budget"]["whole_wall_window_seconds_max"] or total_active > spec["budget"]["total_active_seconds_max"]:
        status = "WINDOW_OVERRUN"
    elif interrupted or deadline_stop or blocked_reason or not all_complete:
        status = "PARTIAL"
    else:
        status = "COMPLETE"
    result = {
        "schema_version": "training-budget-microprofile-result-v1",
        "profile_id": PROFILE_ID, "status": status,
        "spec_sha256": file_hash(SPEC_PATH), "launcher_sha256": file_hash(__file__),
        "started_at_epoch": start_epoch,
        "finished_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "whole_window_wall_seconds": whole_wall,
        "whole_window_cap_seconds": spec["budget"]["whole_wall_window_seconds_max"],
        "whole_window_overrun_seconds": max(0.0, whole_wall - spec["budget"]["whole_wall_window_seconds_max"]),
        "total_active_seconds": total_active,
        "total_active_cap_seconds": spec["budget"]["total_active_seconds_max"],
        "deadline_stop_requested": deadline_stop,
        "operator_interrupted": interrupted,
        "blocked_reason": blocked_reason,
        "arms": attempted,
        "effect_metrics": None,
        "rollout_performed": False,
        "test_partition_used": False,
        "n9_state_inspected": False,
        "old_balanced_run_resumed": False,
    }
    write_json(RESULT_PATH, result)
    print(json.dumps({"status": status, "result": str(RESULT_PATH),
                      "arms": [(row["arm"], row["status"], row.get("steps")) for row in attempted],
                      "whole_window_wall_seconds": round(whole_wall, 3)}, ensure_ascii=False), flush=True)
    return 0 if status == "COMPLETE" else 3


def main(argv=None):
    parser = argparse.ArgumentParser(description="Bounded branch-only training-budget microprofile")
    parser.add_argument("--spec", default=str(SPEC_PATH))
    parser.add_argument("--launch", action="store_true", help="Launch after explicit user authorization")
    args = parser.parse_args(argv)
    if not args.launch:
        spec, arms = validate_static_spec(args.spec)
        print(json.dumps({"status": "STATIC_READY", "profile_id": spec["profile_id"],
                          "arms": [arm["name"] for arm, _ in arms], "training_started": False}, ensure_ascii=False))
        return 0
    return launch(args.spec)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (Blocked, FileExistsError, ValueError, OSError) as exc:
        print(f"Microprofile refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(3)
