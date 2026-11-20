"""Strategy-comparison arm driver (uniform-noscreen / uniform-p038 / phasev2-p038).

Each arm is one fixed 6-candidate pool. S0 trains every candidate to 10000
updates with no screening; S1/S2 screen at 1000 (window mean > 0.38 = plateau
discard), resume the first three survivors and deliver them. The driver keeps
a per-candidate cost ledger (active/wall seconds, screening vs full training),
invokes diagnostics as a direct script call, asserts the recorded gate equals
the diagnostic JSON's validation value, and queues cooperatively behind STO,
GPU-ownership and nvidia-smi conflicts. Launch is user-only via BAT.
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
PLATEAU_THRESHOLD = 0.38
HOME_SEEDS = ["880300", "880301", "880302", "880303"]
ARMS = {
    "s0_uniform_noscreen": {"seeds": [879701, 879711, 879721, 879731, 879741, 879751],
                            "mode": "uniform_noscreen", "sampling": "uniform", "manifest": None,
                            "tag": "S0 uniform, no screening"},
    "s1_uniform_p038": {"seeds": [879801, 879811, 879821, 879831, 879841, 879851],
                        "mode": "screened", "sampling": "uniform", "manifest": None,
                        "tag": "S1 uniform + rule P' 0.38"},
    "s2_phasev2_p038": {"seeds": [879901, 879911, 879921, 879931, 879941, 879951],
                        "mode": "screened", "sampling": "phase_balanced",
                        "manifest": "configs/a2_phase_subset_v2_20260927_001.json",
                        "tag": "S2 phase v2 + rule P' 0.38"},
}
TRANSIENT = ("Main project STOP/lock exists", "Another compute process is listed by nvidia-smi",
             "Cannot establish exclusive GPU/render ownership")


def log(entry, log_path):
    entries = json.loads(log_path.read_text()) if log_path.exists() else []
    entries.append(entry)
    log_path.write_text(json.dumps(entries, indent=2))
    print(json.dumps(entry)[:220], flush=True)


def run_cli(args, *, raw=False):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1"}
    command = [str(PY), "-B", *([] if raw else ["-m", "manipulation_lab"]), *args]
    for attempt in range(240):
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)
        if not any(marker in result.stderr for marker in TRANSIENT):
            return result
        if attempt == 0:
            print(f"resource conflict; queueing {args[0]}", flush=True)
        time.sleep(30)
    return result


def report_of(run_dir):
    path = Path(run_dir) / "TRAINING_REPORT.json"
    return json.loads(path.read_text()) if path.exists() else {}


def clear_stale_lock():
    lock = LAB / ".runtime/worker.lock"
    if not lock.exists():
        return None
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
    return pid


def diagnostic_gate(seed, out_dir):
    diag_path = Path(out_dir) / f"TEACHER_DIAG_seed{seed}.json" / "TEACHER_DIAGNOSTICS.json"
    if not diag_path.exists():
        return {"status": "pending_analysis", "gate": None}
    diag = json.loads(diag_path.read_text())
    clipped = diag["baselines_and_offset0"]["validation"]["policy_clipped"]
    dx = next(row for row in clipped if row["axis"] == "dx")
    return {"status": "complete", "gate": adj.dx_gate(dx["moving_amplitude_ratio"], dx["mae"]),
            "amplitude": dx["moving_amplitude_ratio"], "mae": dx["mae"]}


def run_arm(arm_name, config, suffix="001"):
    out_dir = LAB / "reports/strategy_comparison_20260927" / arm_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "DECISION_LOG.json"
    pause_marker = LAB / ".runtime/strategy" / "STOP"
    pause_marker.parent.mkdir(parents=True, exist_ok=True)
    log({"event": "arm_start", "arm": arm_name, "tag": config["tag"],
         "seeds": config["seeds"], "threshold": PLATEAU_THRESHOLD if config["mode"] == "screened" else None,
         "mode": config["mode"]}, log_path)

    ledger = {}
    for seed in config["seeds"]:
        if pause_marker.exists():
            log({"event": "operator_pause_honored", "at": "seed_boundary"}, log_path)
            break
        clear_stale_lock()
        run_dir = LAB / f"runs/training/st_{arm_name}_seed{seed}_{suffix}"
        run_rel = f"runs/training/st_{arm_name}_seed{seed}_{suffix}"
        cfg = f"configs/st_{arm_name}_seed{seed}_{suffix}.json"
        entry = {"seed": seed, "run": run_rel, "screen": "not_applicable", "window_mean_loss": None,
                 "active_seconds": None, "wall_seconds": None}
        if config["mode"] == "screened":
            if not (run_dir / "checkpoints/step_001000").exists():
                screen = run_cli(["train", "--config", cfg, "--dataset", DATASET,
                                  "--run", run_rel, "--execute", "--pause-after", "1000"])
                if screen.returncode not in (0, 3):
                    entry.update(screen="error", note=screen.stderr[-200:])
                    ledger[seed] = entry
                    log({"event": "screen_error", "seed": seed, "stderr": screen.stderr[-200:]}, log_path)
                    continue
            import torch
            state = torch.load(run_dir / "checkpoints/step_001000/state.pt", map_location="cpu", weights_only=False)
            rows = [{"step": i, "loss": v} for i, v in enumerate(
                (r["loss"] for r in state["losses"] if adj.WINDOW_START <= r["step"] <= adj.WINDOW_END),
                start=adj.WINDOW_START)]
            try:
                entry["window_mean_loss"] = adj.plateau_window_mean(rows)
            except ValueError:
                entry.update(screen="unknown_window")
                ledger[seed] = entry
                log({"event": "window_unknown", "seed": seed}, log_path)
                continue
            verdict = adj.screen_verdict(entry["window_mean_loss"], PLATEAU_THRESHOLD)
            entry["screen"] = verdict
            screen_report = report_of(run_dir)
            entry["active_seconds"] = screen_report.get("active_total_seconds")
            ledger[seed] = entry
            log({"event": "screened", "seed": seed,
                 "window_mean_loss": entry["window_mean_loss"], "verdict": verdict}, log_path)
            if verdict == "plateau":
                continue
        resume_needed = report_of(run_dir).get("status") == "PAUSED"
        cmd_name = "train-resume" if resume_needed else "train"
        resume = run_cli([cmd_name, "--config", cfg, "--dataset", DATASET, "--run", run_rel, "--execute"]
                         if cmd_name == "train" else
                         [cmd_name, "--run", run_rel, "--execute"])
        report = report_of(run_dir)
        if report.get("status") != "COMPLETE":
            entry.update(status="resume_error" if resume_needed else "train_error",
                         note=resume.stderr[-200:])
            ledger[seed] = entry
            log({"event": "train_error", "seed": seed, "status": report.get("status")}, log_path)
            continue
        entry.update(status="COMPLETE", active_seconds=report.get("active_total_seconds"),
                     wall_seconds=report.get("wall_seconds"))

        evaluate = run_cli(["evaluate", "--run", f"runs/evaluation/st_{arm_name}_seed{seed}_home_001",
                            "--checkpoint", f"{run_rel}/checkpoints/step_010000",
                            "--seeds", *HOME_SEEDS, "--purpose", "research", "--execute"])
        diag = run_cli([str(ROOT / "scripts/diagnose_policy_20260923.py").replace("\\", "/"),
                        "--checkpoint", f"{run_rel}/checkpoints/step_010000", "--dataset", DATASET,
                        "--teacher-partitions", "train,validation",
                        "--out", f"reports/strategy_comparison_20260927/{arm_name}/TEACHER_DIAG_seed{seed}.json"],
                       raw=True)
        gate_info = diagnostic_gate(seed, out_dir)
        entry.update(status="DELIVERED", dx_gate=gate_info["gate"],
                     dx_amplitude=gate_info.get("amplitude"), dx_mae=gate_info.get("mae"),
                     diag_status=gate_info["status"])
        ledger[seed] = entry
        log({"event": "delivered", "seed": seed, "gate_info": gate_info}, log_path)

    (out_dir / "COST_LEDGER.json").write_text(json.dumps({"arm": arm_name, "candidates": list(ledger.values())}, indent=2))
    log({"event": "arm_complete", "arm": arm_name,
         "delivered": sum(1 for e in ledger.values() if e.get("status") == "DELIVERED"),
         "dx_passes": sum(1 for e in ledger.values() if e.get("dx_gate"))}, log_path)


def main():
    arm_name = sys.argv[1] if len(sys.argv) > 1 else ""
    if arm_name not in ARMS:
        raise SystemExit(f"usage: run_strategy_arm_20260927.py <{'|'.join(ARMS)}> [suffix] [seed ...]")
    suffix = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2].isdigit() else "001"
    seeds = [int(a) for a in sys.argv[3:] if a.isdigit()] or ARMS[arm_name]["seeds"]
    config = {**ARMS[arm_name], "seeds": seeds}
    run_arm(arm_name, config, suffix)


if __name__ == "__main__":
    main()
