"""Bounded fault injection against this script's own development worker only.

Kills one owned CPU training process after a committed checkpoint, then uses
the normal operator recovery and compares with an uninterrupted control.
"""
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["PYTHONPATH"] = str(ROOT / "src")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTHONNOUSERSITE"] = "1"

from manipulation_lab import operator
from manipulation_lab.learning import load_checkpoint
from manipulation_lab.runtime import owner_alive
from manipulation_lab.storage import file_hash, inside, read_json, write_json


def await_terminal(operation, timeout=180):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        path = operation / "state.json"
        if path.exists():
            state = read_json(path)
            proc = operation / "process.json"
            if state["status"] in ("COMPLETE", "FAILED", "PAUSED") and proc.exists() and not owner_alive(read_json(proc)):
                return state
        time.sleep(.1)
    raise TimeoutError(f"Operation did not become terminal: {operation}")


def main():
    import psutil
    reports = ROOT / "reports/operator_delivery_20260922"
    inputs = ROOT / ".runtime/control/crash_drill_inputs"
    inputs.mkdir(parents=True, exist_ok=False)
    collection = {"run": ".runtime/rehearsals/learning_rgb16", "task": "cube_place", "seeds": list(range(730000, 730016)), "max_seconds": 120}
    config = read_json(ROOT / "configs/act_recovery_dev.json")
    config.update(updates=24, checkpoint_every=6, seed=84211, max_seconds=180)
    write_json(inputs / "collect.json", collection)
    write_json(inputs / "train.json", config)
    plan = read_json(ROOT / "configs/operator_development_smoke.json")
    plan.update(name="CPU checkpoint crash-recovery drill", collection_config=str(inputs / "collect.json"),
                training_config=str(inputs / "train.json"), dataset="datasets/learning_dev16_v1",
                training_run=".runtime/training/operator_crash_drill", comparison="reports/operator_crash_drill/paired.json")
    plan["evaluation"].update(baseline_run=".runtime/evaluation/crash_unused_baseline", run=".runtime/evaluation/crash_unused_eval",
                              spatial_run=".runtime/evaluation/crash_unused_spatial")
    write_json(inputs / "plan.json", plan)
    dispatched = operator.launch(inputs / "plan.json", ["train"])
    operation = inside(dispatched["operation"])
    run = inside(plan["training_run"])
    print(f"Started bounded crash drill: {operation}", flush=True)
    checkpoint = run / "checkpoints/step_000006"
    deadline = time.monotonic() + 120
    while not (checkpoint / "checkpoint.json").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("Checkpoint 6 was not committed; no process was killed")
        state_file = operation / "state.json"
        if state_file.exists() and read_json(state_file)["status"] == "FAILED":
            raise RuntimeError(read_json(state_file))
        time.sleep(.03)
    token = read_json(ROOT / ".runtime/worker.lock")
    state = read_json(operation / "state.json")
    process = psutil.Process(token["pid"])
    command = process.cmdline()
    ancestors = {p.pid for p in process.parents()}
    if token["run"] != str(run) or not owner_alive(token) or "train" not in command or str(run) not in command:
        raise RuntimeError("Refusing fault injection: worker identity does not match the owned development run")
    if not state.get("child") or state["child"]["pid"] not in ancestors:
        raise RuntimeError("Refusing fault injection: process is not our coordinator's child")
    checkpoint_hash = file_hash(checkpoint / "state.pt")
    if read_json(operation / "state.json")["status"] != "RUNNING":
        raise RuntimeError("Worker finished before injection; no process was killed")
    process.kill()  # Deliberate TerminateProcess, only after all ownership checks above.
    print(f"Terminated only owned development worker PID {token['pid']} after checkpoint 6", flush=True)
    failed = await_terminal(operation)
    if failed["status"] != "FAILED":
        raise AssertionError("Forced process exit was not surfaced as a failure")
    write_json(reports / "crash_before_resume.json", {"operation": str(operation), "state": failed, "worker": token,
                                                       "checkpoint_step": 6, "checkpoint_sha256": checkpoint_hash})
    operator.resume(operation)
    recovered = await_terminal(operation)
    if recovered["status"] != "COMPLETE" or file_hash(checkpoint / "state.pt") != checkpoint_hash:
        raise AssertionError("Recovery did not preserve the committed checkpoint")
    print("Interrupted training recovered; running the identical uninterrupted control", flush=True)
    plan["training_run"] = ".runtime/training/operator_crash_control"
    write_json(inputs / "control_plan.json", plan)
    control_op = inside(operator.launch(inputs / "control_plan.json", ["train"])["operation"])
    control = await_terminal(control_op)
    if control["status"] != "COMPLETE":
        raise AssertionError(control)
    resumed = load_checkpoint(run / "checkpoints/step_000024")
    reference = load_checkpoint(inside(plan["training_run"]) / "checkpoints/step_000024")
    import torch
    equal = all(torch.equal(resumed["model"][k], reference["model"][k]) for k in resumed["model"])
    if not equal or resumed["losses"] != reference["losses"] or resumed["sampler"] != reference["sampler"]:
        raise AssertionError("Crash recovery differs from uninterrupted optimizer/RNG/sampler execution")
    result = {"status": "PASS", "scope": "owned CPU development worker hard termination, not physical power-off or CUDA bitwise certification",
              "operation": str(operation), "control_operation": str(control_op), "final_updates": 24,
              "committed_checkpoint_6_unchanged": True, "final_parameters_bitwise_equal": equal,
              "loss_sequence_equal": True, "sampler_equal": True, "archived_dead_lock": list(str(p) for p in (ROOT / ".runtime/control/recovered_locks").glob("*.json"))}
    write_json(reports / "CRASH_RECOVERY.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
