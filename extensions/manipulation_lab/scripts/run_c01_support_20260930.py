"""C-NOMINAL-SUPPORT-V1 campaign driver — 4 students, 200 fresh home episodes.

Mirrors the proven D1 driver mechanics (`run_d1_deepline_arm_20260928.py`): the lab CLI is
invoked through the dedicated training venv, units are idempotent (a completed training or
evaluation is skipped on every re-entry), the project STOP file pauses at unit boundaries,
and every dispatch requires the recorded user authorization marker.  No early-loss
screening, no adjudication: all four students train to step_010000 and are evaluated.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
sys.path.insert(0, str(LAB / "src"))

PY = LAB / ".venv-train/Scripts/python.exe"
SMALL_DATASET = "datasets/m1_research_20260925_001"
MERGED_DATASET = "datasets/c01_support_merged_20260930"
SEEDS = (883101, 883201)
AUTH_MARKER = LAB / "reports/c01_support_freeze_20260930/C01_LAUNCH_AUTHORIZATION.json"
STOP = ROOT / "STOP"
TRAIN_SPEC = {"updates": 10000, "batch_size": 4, "learning_rate": 0.0001,
              "chunk_size": 16, "action_steps": 4, "dim_model": 128, "encoder_layers": 2,
              "max_seconds": 2700, "checkpoint_every": 250, "device": "cuda",
              "purpose": "research", "resource_scope": "shared_project",
              "sampling_mode": "uniform", "task_reference": "goal_position_v1"}
RESET_BASE = 890000
RESETS_PER_MODEL = 50

UNITS = []
for arm, dataset in (("SMALL13", SMALL_DATASET), ("MERGED77", MERGED_DATASET)):
    for seed in SEEDS:
        index = len(UNITS)
        UNITS.append({
            "id": f"{arm}_seed{seed}", "arm": arm, "seed": seed, "dataset": dataset,
            "train_run": f"runs/training/c01_{arm.lower()}_seed{seed}_20260930_001",
            "eval_run": f"runs/evaluation/c01_{arm.lower()}_seed{seed}_home_20260930_001",
            "reset_seeds": list(range(RESET_BASE + index * RESETS_PER_MODEL,
                                      RESET_BASE + (index + 1) * RESETS_PER_MODEL)),
            "checkpoint": f"runs/training/c01_{arm.lower()}_seed{seed}_20260930_001"
                          f"/checkpoints/step_010000"})


def log(entry, path):
    entry = dict(entry, at=time.strftime("%Y-%m-%d %H:%M:%S"))
    with Path(path).open("a", encoding="utf8") as stream:
        stream.write(json.dumps(entry, default=str) + "\n")


def require_authorized():
    if not AUTH_MARKER.is_file():
        raise SystemExit(f"authorization marker absent: {AUTH_MARKER}")
    record = json.loads(AUTH_MARKER.read_text(encoding="utf-8-sig"))
    if record.get("protocol_id") != "C-NOMINAL-SUPPORT-V1" \
            or record.get("execution_enabled") is not True \
            or not record.get("authorized_by_user"):
        raise SystemExit("authorization marker does not match C-NOMINAL-SUPPORT-V1")
    return record


def read_unit_progress(run_path):
    path = LAB / run_path / "progress.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def attempt_state(run_path):
    """done / failed / partial / absent for one training attempt directory."""
    if not (LAB / run_path / "manifest.json").is_file():
        return "absent"
    progress = read_unit_progress(run_path)
    if progress.get("status") == "COMPLETE":
        return "done"
    if progress.get("status") == "FAILED":
        return "failed"
    return "partial"


def select_attempt(base_run):
    """Pick the working attempt for a unit.

    The lab refuses to resume a FAILED run by design, so a failed attempt stays on disk
    as evidence and the next sequence suffix is used for a fresh attempt.  A completed
    attempt is always reused (idempotent re-entry).
    """
    prefix = base_run.rsplit("_", 1)[0]
    number = 1
    existing = []
    while True:
        candidate = f"{prefix}_{number:03d}"
        if (LAB / candidate).exists():
            existing.append(candidate)
            number += 1
            continue
        for candidate in reversed(existing):
            if attempt_state(candidate) == "done":
                return candidate
        return f"{prefix}_{number:03d}"


def unit_paths(unit):
    """Working (train_run, eval_run, checkpoint) for one unit under the attempt rule."""
    train_run = select_attempt(unit["train_run"])
    suffix = train_run.rsplit("_", 1)[-1]
    eval_run = unit["eval_run"][:-3] + suffix
    checkpoint = train_run + "/checkpoints/step_010000"
    return train_run, eval_run, checkpoint


def training_complete(unit):
    train_run, _eval_run, checkpoint = unit_paths(unit)
    progress = read_unit_progress(train_run)
    return progress.get("stage") == "train" and progress.get("status") == "COMPLETE" \
        and (LAB / checkpoint).is_dir()


def evaluation_complete(unit):
    _train_run, eval_run, _checkpoint = unit_paths(unit)
    record = read_unit_progress(eval_run)
    return record.get("stage") == "evaluate" and record.get("status") == "COMPLETE" \
        and int(record.get("done", 0)) >= RESETS_PER_MODEL


TRANSIENT = ("Main project STOP/lock exists",
             "Another compute process is listed by nvidia-smi",
             "Cannot establish exclusive GPU/render ownership")


def run_cli(args, *, attempts=60, wait=30):
    """Lab CLI with D1-style bounded retries over transient GPU/ownership races."""
    import os

    print("[c01]", " ".join(args), flush=True)
    env = {**os.environ, "PYTHONPATH": str(LAB / "src"), "PYTHONUTF8": "1"}
    for attempt in range(attempts):
        result = subprocess.run([str(PY), "-B", "-m", "manipulation_lab", *args],
                                cwd=str(LAB), env=env, capture_output=True, text=True)
        tail = (result.stdout or "").strip().splitlines()[-3:]
        for line in tail:
            print("   ", line, flush=True)
        if result.returncode == 0:
            return result
        if any(marker in (result.stderr or "") for marker in TRANSIENT) \
                and attempt < attempts - 1:
            print(f"[c01] transient resource conflict; retry {attempt + 1} in {wait}s",
                  flush=True)
            time.sleep(wait)
            continue
        raise RuntimeError(f"lab CLI exited {result.returncode}: {args} :: "
                           f"{(result.stderr or '')[-1500:]}")


def write_unit_config(unit):
    config = dict(TRAIN_SPEC, seed=unit["seed"], sampler_seed=unit["seed"] + 1)
    path = LAB / f"configs/c01_{unit['id'].lower()}_20260930.json"
    if not path.exists():
        path.write_text(json.dumps(config, indent=1), encoding="utf8")
    return path


def run_unit(unit, log_path):
    train_run, eval_run, checkpoint = unit_paths(unit)
    if training_complete(unit):
        print(f"[c01] training already complete: {unit['id']} ({train_run})", flush=True)
    else:
        if STOP.exists():
            return False
        state = attempt_state(train_run) if (LAB / train_run).exists() else "absent"
        if state == "partial":
            # a PAUSED attempt can resume its own schedule
            progress = read_unit_progress(train_run)
            print(f"[c01] resuming paused training from step "
                  f"{progress.get('done', 0)} for {unit['id']}", flush=True)
            run_cli(["train-resume", "--run", train_run, "--execute"])
        else:
            # fresh or after a FAILED attempt (which stays on disk as evidence)
            prior = (LAB / train_run).exists()
            reason = "after a FAILED attempt" if prior else ""
            print(f"[c01] fresh training attempt {train_run} for {unit['id']} {reason}".strip(),
                  flush=True)
            config = write_unit_config(unit)
            run_cli(["train", "--run", train_run, "--config", str(config),
                     "--dataset", unit["dataset"], "--execute"])
        log({"event": "trained", "unit": unit["id"], "run": train_run,
             "checkpoint": checkpoint}, log_path)
    if evaluation_complete(unit):
        print(f"[c01] evaluation already complete: {unit['id']} ({eval_run})", flush=True)
        return True
    if STOP.exists():
        return False
    if not (LAB / checkpoint).is_dir():
        raise RuntimeError(f"final checkpoint missing after training: {checkpoint}")
    seeds = [str(s) for s in unit["reset_seeds"]]
    run_cli(["evaluate", "--run", eval_run, "--checkpoint", checkpoint,
             "--seeds", *seeds, "--purpose", "research", "--execute",
             "--max-seconds", "600"])
    log({"event": "evaluated", "unit": unit["id"],
         "episodes": RESETS_PER_MODEL}, log_path)
    return True


def campaign_status():
    rows = []
    for unit in UNITS:
        rows.append({"unit": unit["id"],
                     "trained": training_complete(unit),
                     "evaluated": evaluation_complete(unit)})
    stop = STOP.exists()
    marker = AUTH_MARKER.is_file()
    print(json.dumps({"protocol": "C-NOMINAL-SUPPORT-V1", "units": rows,
                      "stop_file": stop, "authorization_marker": marker}, indent=2))


def campaign(start=False, resume=False):
    require_authorized()
    log_path = LAB / "reports/c01_support_freeze_20260930/campaign_log.jsonl"
    if start and STOP.exists():
        raise SystemExit("STOP exists; use Resume (this driver never deletes it on Start)")
    if resume and STOP.exists():
        STOP.unlink()
        log({"event": "stop_cleared_by_resume"}, log_path)
    for unit in UNITS:
        if STOP.exists():
            print("[c01] STOP present; campaign paused at a unit boundary", flush=True)
            return 3
        log({"event": "unit_start", "unit": unit["id"]}, log_path)
        for technical_retry in range(2):
            try:
                run_unit(unit, log_path)
                break
            except (RuntimeError, OSError) as exc:
                if technical_retry == 0 and "identity" not in str(exc).lower()                         and "drift" not in str(exc).lower():
                    log({"event": "declared_technical_retry", "unit": unit["id"],
                         "error": str(exc)[:200]}, log_path)
                    print(f"[c01] transient unit death, declared retry in 120s: "
                          f"{str(exc)[:120]}", flush=True)
                    time.sleep(120)
                    continue
                raise
    print("[c01] campaign COMPLETE: 4 students trained and evaluated", flush=True)
    log({"event": "campaign_complete"}, log_path)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--start", action="store_true")
    group.add_argument("--resume", action="store_true")
    group.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    if args.status:
        campaign_status()
        return 0
    return campaign(start=args.start, resume=args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
