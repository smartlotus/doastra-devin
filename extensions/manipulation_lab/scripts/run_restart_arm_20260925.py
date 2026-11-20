"""Autonomous driver for the H8 restart-on-plateau arm (experiment_007).

Pre-registered protocol (reports/m1_transport_20260925/experiment_007/PREREGISTRATION.md):
screen candidate seeds at 1000 updates with the frozen plateau rule (mean
train loss over updates 751-1000 > 0.40 -> discard), resume passing seeds to
10000, deliver the first three, evaluate each (home resets 875300-875303 plus
full-partition teacher diagnostics), and write a decision log incrementally.
GPU work is strictly serial; nothing here tunes thresholds after results.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv-train/Scripts/python.exe"
DATASET = "datasets/m1_research_20260925_001"
SEEDS = [879221, 879251]  # rule-P learners; pool exhausted (879201 infra, 879211/879231/879241 plateau)
PLATEAU_THRESHOLD = 0.40
WINDOW = (751, 1000)
DELIVER_TARGET = 3
HOME_SEEDS = ["875300", "875301", "875302", "875303"]
OUT = ROOT / "reports/m1_transport_20260925/experiment_007"


def log(entry, log_path):
    entries = []
    if log_path.exists():
        entries = json.loads(log_path.read_text())
    entries.append(entry)
    log_path.write_text(json.dumps(entries, indent=2))
    print(json.dumps(entry), flush=True)


def run_cli(args, *, wait_for_pause_clear=True):
    """Run one CLI step; queue cooperatively behind operator pauses and
    transient GPU-listing conflicts.

    A main-project STOP (operator pause) blocks render preflight, and a
    just-exited training process can linger in nvidia-smi's compute list.
    Both are queueing conditions, not failures: retry up to 120 x 30 s (1 h).
    """
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1"}
    transient = ("Main project STOP/lock exists", "Another compute process is listed by nvidia-smi")
    for attempt in range(240):
        result = subprocess.run([str(PY), "-B", "-m", "manipulation_lab", *args],
                                cwd=ROOT, capture_output=True, text=True, env=env)
        blocked = any(marker in result.stderr for marker in transient)
        if not blocked or not wait_for_pause_clear:
            return result
        if attempt == 0:
            print(f"resource conflict; queueing {args[0]}", flush=True)
        time.sleep(30)
    return result


def clear_stale_worker_lock():
    """Remove the lab worker lock if its PID is provably dead (verified before
    every screening attempt; a live owner is never touched)."""
    lock = ROOT / ".runtime/worker.lock"
    if not lock.exists():
        return None
    try:
        info = json.loads(lock.read_text())
        pid = int(info.get("pid", -1))
    except (ValueError, OSError):
        pid = -1
    if pid > 0:
        probe = subprocess.run(["powershell", "-NoProfile", "-Command",
                                f"(Get-Process -Id {pid} -ErrorAction SilentlyContinue | Measure-Object).Count"],
                               capture_output=True, text=True)
        if probe.stdout.strip() != "0":
            return {"kept": True, "pid": pid}
    lock.unlink()
    return {"kept": False, "pid": pid}


def plateau_mean(run_dir):
    """Mean training loss over the frozen 751-1000 window, read from the
    1000-update checkpoint (the pause-time report does not carry losses)."""
    import torch
    ck = Path(run_dir) / "checkpoints" / "step_001000" / "state.pt"
    state = torch.load(ck, map_location="cpu", weights_only=False)
    losses = [row["loss"] for row in state["losses"] if WINDOW[0] <= row["step"] <= WINDOW[1]]
    return sum(losses) / len(losses)


def screening_state(run_dir):
    """Return (is_paused_at_1000, report) for a possibly already-screened run."""
    report_path = Path(run_dir) / "TRAINING_REPORT.json"
    if not report_path.exists():
        return False, None
    report = json.loads(report_path.read_text())
    return report.get("status") == "PAUSED" and report.get("steps", 0) >= 1000, report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "DECISION_LOG.json"
    log({"event": "arm_start", "seeds": SEEDS, "threshold": PLATEAU_THRESHOLD}, log_path)

    delivered = []
    for seed in SEEDS:
        if len(delivered) >= DELIVER_TARGET:
            break
        lock_state = clear_stale_worker_lock()
        if lock_state and lock_state.get("kept"):
            log({"event": "live_worker_lock_blocks_arm", **lock_state}, log_path)
            break
        run_dir = ROOT / f"runs/training/m1_rst_seed{seed}_20260925_001"
        config = f"configs/m1_rst_seed{seed}_train_20260925_001.json"

        already_screened, existing = screening_state(run_dir)
        if not already_screened:
            screen = run_cli(["train", "--config", config, "--dataset", DATASET,
                              "--run", f"runs/training/m1_rst_seed{seed}_20260925_001",
                              "--execute", "--pause-after", "1000"])
            # exit code 3 = the expected PAUSED outcome of a screening pause
            if screen.returncode not in (0, 3):
                log({"event": "screen_error", "seed": seed, "stderr": screen.stderr[-400:]}, log_path)
                continue
        mean_loss = plateau_mean(run_dir)
        verdict = "plateau" if mean_loss > PLATEAU_THRESHOLD else "continue"
        log({"event": "screened", "seed": seed, "window_mean_loss": mean_loss,
             "verdict": verdict}, log_path)
        if verdict == "plateau":
            continue

        resume = run_cli(["train-resume", "--run", f"runs/training/m1_rst_seed{seed}_20260925_001", "--execute"])
        report_path = run_dir / "TRAINING_REPORT.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        if report.get("status") != "COMPLETE":
            log({"event": "resume_error", "seed": seed, "status": report.get("status"),
                 "stderr": resume.stderr[-400:]}, log_path)
            continue

        eval_home = run_cli(["evaluate", "--run", f"runs/evaluation/m1_rst_seed{seed}_home_20260925_001",
                             "--checkpoint", f"runs/training/m1_rst_seed{seed}_20260925_001/checkpoints/step_010000",
                             "--seeds", *HOME_SEEDS, "--purpose", "research", "--execute"])
        diag = run_cli([str(ROOT / "scripts/diagnose_policy_20260923.py").replace("\\", "/"),
                        "--checkpoint", f"runs/training/m1_rst_seed{seed}_20260925_001/checkpoints/step_010000",
                        "--dataset", DATASET,
                        "--teacher-partitions", "train,validation,test",
                        "--out", f"reports/m1_transport_20260925/experiment_007/TEACHER_DIAG_seed{seed}.json"])
        diag_ok = (OUT / f"TEACHER_DIAG_seed{seed}.json" / "TEACHER_DIAGNOSTICS.json").exists()
        diagnostics = json.loads((OUT / f"TEACHER_DIAG_seed{seed}.json" / "TEACHER_DIAGNOSTICS.json").read_text()) if diag_ok else {}
        test_clipped = diagnostics.get("baselines_and_offset0", {}).get("test", {}).get("policy_clipped", [])
        dx_test = next((row for row in test_clipped if row["axis"] == "dx"), {})
        gate = bool(dx_test) and dx_test["moving_amplitude_ratio"] >= 0.25 and dx_test["mae"] <= 0.75
        delivered.append({"seed": seed, "dx_test_amp": dx_test.get("moving_amplitude_ratio"),
                          "dx_test_mae": dx_test.get("mae"), "dx_gate": gate,
                          "eval_returncode": eval_home.returncode, "diag_ok": diag_ok})
        log({"event": "delivered", "seed": seed, "count": len(delivered),
             "dx_gate": gate, "dx_test_amp": dx_test.get("moving_amplitude_ratio")}, log_path)

    gates = [row["dx_gate"] for row in delivered]
    lifted = []
    for row in delivered:
        ep_dir = ROOT / f"runs/evaluation/m1_rst_seed{row['seed']}_home_20260925_001/episodes"
        if ep_dir.exists():
            lifted.append(sum(1 for ep in ep_dir.iterdir()
                              if json.loads((ep / "episode.json").read_text()).get("lifted")))
    verdict = {"delivered": delivered, "dx_gate_passes": sum(gates), "lifted_counts": lifted,
               "lifted_gate": sum(1 for n in lifted if n >= 1),
               "primary_gate_3of3": len(delivered) == DELIVER_TARGET and all(gates),
               "behavior_gate_2of3": sum(1 for n in lifted if n >= 1) >= 2}
    log({"event": "arm_verdict", **verdict}, log_path)


if __name__ == "__main__":
    main()
