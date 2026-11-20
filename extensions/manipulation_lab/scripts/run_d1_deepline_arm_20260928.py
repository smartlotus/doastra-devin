"""D1 deep-band confirmation arm driver (rule v3 two-window flow).

Frozen protocol (plans/20260928_d1_deepline/D1_PREREGISTRATION.md):
screen each candidate at 1000 updates; rule v3 (window 751-1000 mean):
<= 0.31 accept, 0.31-0.38 pending (resume to 2000, second window 1751-2000
must also be <= 0.31), > 0.38 discard. Accepted seeds resume to 10000,
then home evaluation (880300-880303) and full-partition diagnostics
(train/validation only - test stays sealed). Per-pool verdict: delivered
seeds with home success >= 1 must be >= 2/3; both pools must pass.
Launch is user-only via the D1 BATs.
"""
import json
import math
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
HOME_SEEDS = ["880300", "880301", "880302", "880303"]
POOLS = {
    "d1_pool1": {"seeds": [881001, 881011, 881021, 881031, 881041, 881051],
                 "tag": "D1 pool 1 (uniform, rule v3)"},
    "d1_pool2": {"seeds": [882001, 882011, 882021, 882031, 882041, 882051],
                 "tag": "D1 pool 2 (uniform, rule v3)"},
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


def window_mean(run_dir, start, end):
    import torch
    state = torch.load(Path(run_dir) / "checkpoints" / f"step_{end:06d}" / "state.pt",
                       map_location="cpu", weights_only=False)
    rows = [{"step": row["step"], "loss": row["loss"]} for row in state["losses"]
            if isinstance(row["step"], int) and start <= row["step"] <= end]
    return adj.plateau_window_mean(rows, start=start, end=end)


def clear_stale_lock():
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


def diagnostic_gate(seed, out_dir):
    diag_path = Path(out_dir) / f"TEACHER_DIAG_seed{seed}.json" / "TEACHER_DIAGNOSTICS.json"
    if not diag_path.exists():
        return {"status": "pending_analysis", "gate": None}
    diag = json.loads(diag_path.read_text())
    clipped = diag["baselines_and_offset0"]["validation"]["policy_clipped"]
    dx = next(row for row in clipped if row["axis"] == "dx")
    return {"status": "complete", "gate": adj.dx_gate(dx["moving_amplitude_ratio"], dx["mae"]),
            "amplitude": dx["moving_amplitude_ratio"], "mae": dx["mae"]}


def run_pool(pool_name, config):
    out_dir = LAB / "reports/d1_deepline_20260928" / pool_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "DECISION_LOG.json"
    pause_marker = LAB / ".runtime/d1/STOP"
    pause_marker.parent.mkdir(parents=True, exist_ok=True)
    log({"event": "pool_start", "pool": pool_name, "tag": config["tag"],
         "seeds": config["seeds"], "rule": "v3"}, log_path)

    delivered = []
    for seed in config["seeds"]:
        if pause_marker.exists():
            log({"event": "operator_pause_honored", "at": "seed_boundary"}, log_path)
            break
        clear_stale_lock()
        run_dir = LAB / f"runs/training/{pool_name}_seed{seed}_20260928_001"
        run_rel = f"runs/training/{pool_name}_seed{seed}_20260928_001"
        cfg = f"configs/{pool_name}_seed{seed}_20260928_001.json"

        if not (run_dir / "checkpoints/step_001000").exists():
            screen = run_cli(["train", "--config", cfg, "--dataset", DATASET,
                              "--run", run_rel, "--execute", "--pause-after", "1000"])
            if screen.returncode not in (0, 3):
                log({"event": "screen_error", "seed": seed, "stderr": screen.stderr[-200:]}, log_path)
                continue
        try:
            w1 = window_mean(run_dir, adj.WINDOW_START, adj.WINDOW_END)
        except ValueError as exc:
            log({"event": "window_unknown", "seed": seed, "reason": str(exc)}, log_path)
            continue
        v3 = adj.rule_v3_verdict(w1)
        log({"event": "screened", "seed": seed, "w1": w1, "verdict": v3["verdict"]}, log_path)
        if v3["verdict"] == "discard":
            continue
        if v3["second_window_required"]:
            if pause_marker.exists():
                log({"event": "operator_pause_honored", "at": "pre_second_window"}, log_path)
                break
            if not (run_dir / "checkpoints/step_002000").exists():
                second = run_cli(["train-resume", "--run", run_rel, "--execute", "--pause-after", "2000"])
                if second.returncode not in (0, 3):
                    log({"event": "second_window_error", "seed": seed,
                         "stderr": second.stderr[-200:]}, log_path)
                    continue
            try:
                w2 = window_mean(run_dir, 1751, 2000)
            except ValueError as exc:
                log({"event": "window_unknown", "seed": seed, "stage": "second_window",
                     "reason": str(exc)}, log_path)
                continue
            second_verdict = adj.rule_v3_second_window(w2)
            log({"event": "second_window", "seed": seed, "w2": w2, "verdict": second_verdict}, log_path)
            if second_verdict == "discard":
                continue
        if pause_marker.exists():
            log({"event": "operator_pause_honored", "at": "pre_resume"}, log_path)
            break

        final = run_cli(["train-resume", "--run", run_rel, "--execute"])
        report_path = run_dir / "TRAINING_REPORT.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        if report.get("status") != "COMPLETE":
            log({"event": "resume_error", "seed": seed, "status": report.get("status"),
                 "returncode": final.returncode, "stderr_tail": (final.stderr or "")[-200:]},
                log_path)
            continue

        evaluate = run_cli(["evaluate", "--run", f"runs/evaluation/d1_{pool_name}_seed{seed}_home_20260928_001",
                            "--checkpoint", f"{run_rel}/checkpoints/step_010000",
                            "--seeds", *HOME_SEEDS, "--purpose", "research", "--execute"])
        diag = run_cli([str(ROOT / "scripts/diagnose_policy_20260923.py").replace("\\", "/"),
                        "--checkpoint", f"{run_rel}/checkpoints/step_010000", "--dataset", DATASET,
                        "--teacher-partitions", "train,validation",
                        "--out", f"reports/d1_deepline_20260928/{pool_name}/TEACHER_DIAG_seed{seed}.json"],
                       raw=True)
        gate_info = diagnostic_gate(seed, out_dir)
        home_successes = 0
        ep_dir = LAB / f"runs/evaluation/d1_{pool_name}_seed{seed}_home_20260928_001/episodes"
        if ep_dir.exists():
            home_successes = sum(1 for ep in ep_dir.iterdir()
                                 if json.loads((ep / "episode.json").read_text()).get("success"))
        delivered.append({"seed": seed, "home_successes": home_successes,
                          "dx_gate": gate_info["gate"], "dx_amplitude": gate_info.get("amplitude"),
                          "diag_status": gate_info["status"]})
        log({"event": "delivered", "seed": seed, "home_successes": home_successes,
             "gate_info": gate_info}, log_path)

    with_home = sum(1 for d in delivered if d["home_successes"] >= 1)
    verdict = {"pool": pool_name, "delivered": delivered, "delivered_count": len(delivered),
               "seeds_with_home_success": with_home,
               "primary_gate_met": len(delivered) >= 1 and with_home >= max(1, math.ceil(2 * len(delivered) / 3)),
               "pending_analysis": any(d["diag_status"] == "pending_analysis" for d in delivered)}
    log({"event": "pool_verdict", **verdict}, log_path)


def main():
    pool_name = sys.argv[1] if len(sys.argv) > 1 else ""
    if pool_name not in POOLS:
        raise SystemExit(f"usage: run_d1_deepline_arm_20260928.py <{'|'.join(POOLS)}>")
    run_pool(pool_name, POOLS[pool_name])


if __name__ == "__main__":
    main()
