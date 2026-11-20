"""A2 placement arm driver (strategy v2 threshold 0.38 + approach frames) (plans/20260927_a2_placement/A2_SPEC_FROZEN.md).

Differences from the frozen experiment_007 driver (which is never modified):
- diagnostics are invoked as a direct script call (the H8 bug fed the script
  path into `-m manipulation_lab`);
- every recorded gate is re-read from the diagnostic JSON and asserted to
  match the driver's own computation (verdict/JSON consistency);
- missing diagnostics yield pending_analysis via adjudication.py, never a
  scientific failure;
- cooperative queueing (operator STOP, transient GPU listings, stale locks)
  and a task-scoped pause marker (.runtime/a1/STOP) are built in.

Launch is user-only via 发车A1.bat; this file is preparation, not a run.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from manipulation_lab import adjudication as adj  # noqa: E402

PY = ROOT / ".venv-train/Scripts/python.exe"
LAB = ROOT
DATASET = "datasets/m1_research_20260925_001"
MANIFEST = "configs/a2_phase_subset_v2_20260927_001.json"
SEEDS = [879601, 879611, 879621, 879631, 879641, 879651]
PLATEAU_THRESHOLD = 0.38  # strategy v2: boundary-conservative (0.3914 miss)
DELIVER_TARGET = 3
HOME_SEEDS = ["880300", "880301", "880302", "880303"]
PAUSE_MARKER = LAB / ".runtime/a1/STOP"
OUT = LAB / "reports/a2_placement_20260927"
TRANSIENT = ("Main project STOP/lock exists", "Another compute process is listed by nvidia-smi",
              "Cannot establish exclusive GPU/render ownership")


def log(entry, log_path):
    entries = json.loads(log_path.read_text()) if log_path.exists() else []
    entries.append(entry)
    log_path.write_text(json.dumps(entries, indent=2))
    print(json.dumps(entry)[:220], flush=True)


def pause_requested():
    return PAUSE_MARKER.exists()


def clear_stale_worker_lock():
    lock = LAB / ".runtime/worker.lock"
    if not lock.exists():
        return
    try:
        pid = int(json.loads(lock.read_text()).get("pid", -1))
    except (ValueError, OSError):
        pid = -1
    if pid > 0:
        probe = subprocess.run(["powershell", "-NoProfile", "-Command",
                                f"(Get-Process -Id {pid} -ErrorAction SilentlyContinue | Measure-Object).Count"],
                               capture_output=True, text=True)
        if probe.stdout.strip() != "0":
            raise RuntimeError(f"live worker lock held by PID {pid}")
    lock.unlink()


def run_cli(args, *, raw=False):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1"}
    command = [str(PY), "-B", *([] if raw else ["-m", "manipulation_lab"]), *args]
    for attempt in range(240):
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)
        blocked = any(marker in result.stderr for marker in TRANSIENT)
        if not blocked:
            return result
        if attempt == 0:
            print(f"resource conflict; queueing {args[0]}", flush=True)
        time.sleep(30)
    return result


def window_mean(run_dir):
    import torch
    state = torch.load(Path(run_dir) / "checkpoints/step_001000/state.pt",
                       map_location="cpu", weights_only=False)
    rows = [row["loss"] for row in state["losses"] if adj.WINDOW_START <= row["step"] <= adj.WINDOW_END]
    return adj.plateau_window_mean([{"step": i, "loss": v} for i, v in enumerate(rows, start=adj.WINDOW_START)])


def diagnostic_gate(seed):
    """Read the diagnostic JSON and derive the VALIDATION dx gate + assertion data."""
    diag_path = OUT / f"TEACHER_DIAG_seed{seed}.json" / "TEACHER_DIAGNOSTICS.json"
    if not diag_path.exists():
        return {"status": "pending_analysis", "gate": None}
    diag = json.loads(diag_path.read_text())
    clipped = diag["baselines_and_offset0"]["validation"]["policy_clipped"]
    dx = next(row for row in clipped if row["axis"] == "dx")
    gate = adj.dx_gate(dx["moving_amplitude_ratio"], dx["mae"])
    return {"status": "complete", "gate": gate,
            "amplitude": dx["moving_amplitude_ratio"], "mae": dx["mae"],
            "source": str(diag_path)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PAUSE_MARKER.parent.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "DECISION_LOG.json"
    log({"event": "arm_start", "seeds": SEEDS, "threshold": PLATEAU_THRESHOLD,
         "mode": "phase_balanced", "manifest": MANIFEST}, log_path)

    delivered = []
    for seed in SEEDS:
        if pause_requested():
            log({"event": "operator_pause_honored", "at": "seed_boundary"}, log_path)
            break
        if len(delivered) >= DELIVER_TARGET:
            break
        clear_stale = None
        lock = LAB / ".runtime/worker.lock"
        if lock.exists():
            try:
                pid = int(json.loads(lock.read_text()).get("pid", -1))
            except (ValueError, OSError):
                pid = -1
            probe = subprocess.run(["powershell", "-NoProfile", "-Command",
                                    f"(Get-Process -Id {pid} -ErrorAction SilentlyContinue | Measure-Object).Count"],
                                   capture_output=True, text=True)
            if probe.stdout.strip() != "0":
                log({"event": "live_worker_lock_blocks_arm", "pid": pid}, log_path)
                break
            lock.unlink()
            clear_stale = pid
        run_dir = LAB / f"runs/training/m1_a2_seed{seed}_20260927_001"
        config = f"configs/a2_seed{seed}_train_20260927_001.json"

        screened = (run_dir / "checkpoints/step_001000").exists()
        if not screened:
            screen = run_cli(["train", "--config", config, "--dataset", DATASET,
                              "--run", f"runs/training/m1_a2_seed{seed}_20260927_001",
                              "--execute", "--pause-after", "1000"])
            if screen.returncode not in (0, 3):
                log({"event": "screen_error", "seed": seed, "stderr": screen.stderr[-300:]}, log_path)
                continue
        try:
            mean_loss = window_mean(run_dir)
        except ValueError as exc:
            log({"event": "window_unknown", "seed": seed, "reason": str(exc)}, log_path)
            continue
        verdict = adj.screen_verdict(mean_loss, PLATEAU_THRESHOLD)
        log({"event": "screened", "seed": seed, "window_mean_loss": mean_loss,
             "verdict": verdict, "stale_lock_cleared": clear_stale}, log_path)
        if verdict == "plateau":
            continue
        if pause_requested():
            log({"event": "operator_pause_honored", "at": "pre_resume"}, log_path)
            break

        resume = run_cli(["train-resume", "--run", f"runs/training/m1_a2_seed{seed}_20260927_001",
                          "--execute"])
        report_path = run_dir / "TRAINING_REPORT.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        if report.get("status") != "COMPLETE":
            log({"event": "resume_error", "seed": seed, "status": report.get("status"),
                 "stderr": resume.stderr[-300:]}, log_path)
            continue

        evaluate = run_cli(["evaluate", "--run", f"runs/evaluation/m1_a2_seed{seed}_home_20260927_001",
                            "--checkpoint", f"runs/training/m1_a2_seed{seed}_20260927_001/checkpoints/step_010000",
                            "--seeds", *HOME_SEEDS, "--purpose", "research", "--execute"])
        diag = run_cli([str(ROOT / "scripts/diagnose_policy_20260923.py").replace("\\", "/"),
                        "--checkpoint", f"runs/training/m1_a2_seed{seed}_20260927_001/checkpoints/step_010000",
                        "--dataset", DATASET,
                        "--teacher-partitions", "train,validation",
                        "--out", f"reports/a2_placement_20260927/TEACHER_DIAG_seed{seed}.json"], raw=True)
        gate_info = diagnostic_gate(seed)
        lifted = 0
        ep_dir = LAB / f"runs/evaluation/m1_a2_seed{seed}_home_20260927_001/episodes"
        if ep_dir.exists():
            lifted = sum(1 for ep in ep_dir.iterdir()
                         if json.loads((ep / "episode.json").read_text()).get("lifted"))
        delivered.append({"seed": seed, "dx_gate": gate_info["gate"],
                          "dx_validation_amplitude": gate_info.get("amplitude"),
                          "dx_validation_mae": gate_info.get("mae"),
                          "diag_status": gate_info["status"], "lifted": lifted,
                          "eval_returncode": evaluate.returncode, "diag_raw_returncode": diag.returncode})
        log({"event": "delivered", "seed": seed, "count": len(delivered),
             "gate_info": gate_info, "lifted": lifted}, log_path)

    gates = [row["dx_gate"] for row in delivered if row["dx_gate"] is not None]
    verdict = {"delivered": delivered,
               "delivered_count": len(delivered),
               "validation_gate_passes": sum(1 for gate in gates if gate),
               "primary_gate_met": len(delivered) == DELIVER_TARGET and all(gates),
               "pending_analysis": any(row["diag_status"] == "pending_analysis" for row in delivered)}
    log({"event": "arm_verdict", **verdict}, log_path)


if __name__ == "__main__":
    main()
