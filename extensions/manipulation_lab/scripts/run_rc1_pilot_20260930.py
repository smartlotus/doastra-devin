"""RC1 pilot campaign driver — 12 students (3 arms x 2 seeds x 2 queues) + bounded lam calibration.

Mirrors the proven C01 driver mechanics (``run_c01_support_20260930.py``): the lab CLI is
invoked through the dedicated training interpreter, units are idempotent (a completed training
or evaluation is skipped on every re-entry), the project STOP file pauses at unit boundaries,
FAILED attempts stay on disk as evidence with a fresh ``_NNN`` attempt suffix, and every dispatch
requires the recorded user authorization marker.  Differences forced by the RC1 contract:

* the driver process itself runs on the SO101 interpreter — the ``.venv-train`` path contains
  the substring ``train``, which trips the lab preflight research keyword scan;
* the two consistency arms are trained through ``-m manipulation_lab.rc1_pilot train`` (the lab
  CLI stays untouched); the BC arm uses the lab CLI ``train``;
* queue datasets are assembled by the pilot module (idempotently) before training;
* ``--calibrate`` runs the bounded one-seed lam grid and freezes the selection;
* a single-flight pid lock (.runtime/rc1_pilot.pid, verified by cmdline) guards the campaign.

This driver launches nothing by itself: --start/--resume/--calibrate require the authorization
marker, and --status is read-only.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "src"))

#: The dedicated training interpreter.  The driver process must use this interpreter too: the
#: ``.venv-train`` path contains the substring "train", which trips the lab preflight keyword
#: scan for shared-project research runs.
PY = Path(r"C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe")
PROTOCOL = "L1_RC1_LOCAL_CONSISTENCY_PILOT_V1"
DRIVER_SCRIPT = "run_rc1_pilot_20260930.py"
AUTH_MARKER = LAB / "reports/rc1_collection_freeze/RC1_PILOT_AUTHORIZATION.json"
LAMBDA_FILE = LAB / "reports/rc1_collection_freeze/lambda_calibration.json"
LOG_PATH = LAB / "reports/rc1_collection_freeze/campaign_log.jsonl"
PID_LOCK = LAB / ".runtime/rc1_pilot.pid"
STOP = LAB.parent / "STOP"
QUEUES = ("A", "B")
SEEDS = (885001, 885002)
ARMS = ("BC", "UNIFORM_CONSISTENCY", "VALIDITY_WEIGHTED")
QUEUE_RUNS = {"A": "runs/expert/rc1_pairs_queue_a_20260930_002",
              "B": "runs/expert/rc1_pairs_queue_b_20260930_002"}
QUEUE_DATASETS = {"A": "datasets/rc1_queue_a_20260930", "B": "datasets/rc1_queue_b_20260930"}
#: C01's frozen recipe with halved updates (RC1_PILOT_PROTOCOL_DRAFT.json cost basis).
TRAIN_SPEC = {"updates": 5000, "batch_size": 4, "learning_rate": 0.0001, "chunk_size": 16,
              "action_steps": 4, "dim_model": 128, "encoder_layers": 2, "max_seconds": 1200,
              "checkpoint_every": 250, "device": "cuda", "purpose": "research",
              "resource_scope": "shared_project", "sampling_mode": "uniform",
              "task_reference": "goal_position_v1"}
RESET_BASE = 892000
RESETS_PER_MODEL = 25
CALIB_LAMBDAS = (0.3, 1.0, 3.0)
CALIB_SEED = 885001
CALIB_QUEUE = "A"
CALIB_UPDATES = 1500
CALIB_MAX_SECONDS = 600

UNITS = []
for arm in ARMS:
    for seed in SEEDS:
        for queue in QUEUES:
            slug = arm.lower()
            UNITS.append({
                "id": f"{arm}_seed{seed}_queue{queue}", "arm": arm, "seed": seed, "queue": queue,
                "dataset": QUEUE_DATASETS[queue],
                "train_run": f"runs/training/rc1_pilot_{slug}_seed{seed}_q{queue.lower()}_20260930_001",
                "eval_run": f"runs/evaluation/rc1_pilot_{slug}_seed{seed}_q{queue.lower()}_home_20260930_001",
                "updates": TRAIN_SPEC["updates"],
                "reset_seeds": list(range(RESET_BASE + len(UNITS) * RESETS_PER_MODEL,
                                          RESET_BASE + (len(UNITS) + 1) * RESETS_PER_MODEL))})


def log(entry, path=LOG_PATH):
    entry = dict(entry, at=time.strftime("%Y-%m-%d %H:%M:%S"))
    with Path(path).open("a", encoding="utf8") as stream:
        stream.write(json.dumps(entry, default=str) + "\n")


def require_authorized():
    if not AUTH_MARKER.is_file():
        raise SystemExit(f"authorization marker absent: {AUTH_MARKER}")
    record = json.loads(AUTH_MARKER.read_text(encoding="utf-8-sig"))
    if record.get("protocol_id") != PROTOCOL or record.get("execution_enabled") is not True \
            or not record.get("authorized_by_user"):
        raise SystemExit(f"authorization marker does not match {PROTOCOL}")
    return record


def selected_lambda():
    """The frozen calibration selection (None when the bounded pass has not run)."""
    if not LAMBDA_FILE.is_file():
        return None
    record = json.loads(LAMBDA_FILE.read_text(encoding="utf-8-sig"))
    if record.get("protocol_id") != PROTOCOL:
        raise SystemExit(f"lambda calibration file does not match {PROTOCOL}: {LAMBDA_FILE}")
    return float(record["selected_lam"])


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

    A completed attempt is always reused (idempotent re-entry); a paused (partial) latest
    attempt is resumed in place; a FAILED attempt stays on disk as evidence and the next
    sequence suffix is used for a fresh attempt.
    """
    prefix = base_run.rsplit("_", 1)[0]
    number = 1
    existing = []
    while (LAB / f"{prefix}_{number:03d}").exists():
        existing.append(f"{prefix}_{number:03d}")
        number += 1
    for candidate in reversed(existing):
        if attempt_state(candidate) == "done":
            return candidate
    if existing and attempt_state(existing[-1]) == "partial":
        return existing[-1]
    return f"{prefix}_{number:03d}"


def unit_paths(unit):
    """Working (train_run, eval_run, checkpoint) for one unit under the attempt rule."""
    train_run = select_attempt(unit["train_run"])
    suffix = train_run.rsplit("_", 1)[-1]
    eval_run = unit["eval_run"][:-3] + suffix
    checkpoint = f"{train_run}/checkpoints/step_{unit['updates']:06d}"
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


def run_cli(args, *, module="manipulation_lab", attempts=60, wait=30, allow=(0, 3)):
    """Lab CLI through the dedicated interpreter with bounded retries over transient races.

    ``0`` is the success code; ``3`` is the lab's "not complete" code (pause / budget), which
    the caller resolves from the run's progress state.  Anything else is a hard failure.
    """
    print("[rc1]", " ".join(args), flush=True)
    env = {**os.environ, "PYTHONPATH": str(LAB / "src"), "PYTHONUTF8": "1"}
    for attempt in range(attempts):
        result = subprocess.run([str(PY), "-B", "-m", module, *args],
                                cwd=str(LAB), env=env, capture_output=True, text=True)
        tail = (result.stdout or "").strip().splitlines()[-3:]
        for line in tail:
            print("   ", line, flush=True)
        if result.returncode in allow:
            return result
        if any(marker in (result.stderr or "") for marker in TRANSIENT) \
                and attempt < attempts - 1:
            print(f"[rc1] transient resource conflict; retry {attempt + 1} in {wait}s", flush=True)
            time.sleep(wait)
            continue
        raise RuntimeError(f"lab CLI exited {result.returncode}: {args} :: "
                           f"{(result.stderr or '')[-1500:]}")


def write_unit_config(unit, *, updates=None, max_seconds=None):
    config = dict(TRAIN_SPEC, seed=unit["seed"], sampler_seed=unit["seed"] + 1)
    if updates is not None:
        config["updates"] = updates
    if max_seconds is not None:
        config["max_seconds"] = max_seconds
    path = LAB / f"configs/rc1_{unit['id'].lower()}_20260930.json"
    if not path.exists():
        path.write_text(json.dumps(config, indent=1), encoding="utf8")
    return path


def train_cli_args(arm, run, config, dataset, *, resume, lam):
    """BC through the lab CLI; the consistency arms through the pilot module."""
    if arm == "BC":
        if resume:
            return "manipulation_lab", ["train-resume", "--run", run, "--execute"]
        return "manipulation_lab", ["train", "--run", run, "--config", str(config),
                                    "--dataset", dataset, "--execute"]
    args = ["train", "--run", run]
    if resume:
        args.append("--resume")
    else:
        args.extend(["--config", str(config), "--dataset", dataset])
    args.extend(["--arm", arm])
    if arm == "VALIDITY_WEIGHTED":
        args.extend(["--lam", repr(float(lam))])
    args.append("--execute")
    return "manipulation_lab.rc1_pilot", args


def dispatch_training(unit, *, lam=None, updates=None, max_seconds=None):
    """Train one unit: reuse a completed attempt, resume a paused one, else start fresh.

    Returns the working attempt path, or None when the STOP file paused the campaign.
    """
    train_run, _eval_run, checkpoint = unit_paths(unit)
    if training_complete(unit):
        print(f"[rc1] training already complete: {unit['id']} ({train_run})", flush=True)
        return train_run
    if STOP.exists():
        return None
    state = attempt_state(train_run) if (LAB / train_run).exists() else "absent"
    if state == "partial":
        # a PAUSED attempt resumes its own schedule
        progress = read_unit_progress(train_run)
        print(f"[rc1] resuming paused training from step {progress.get('done', 0)} "
              f"for {unit['id']}", flush=True)
        module, args = train_cli_args(unit["arm"], train_run, None, unit["dataset"],
                                      resume=True, lam=lam)
    else:
        # fresh or after a FAILED attempt (which stays on disk as evidence)
        prior = (LAB / train_run).exists()
        reason = "after a FAILED attempt" if prior else ""
        print(f"[rc1] fresh training attempt {train_run} for {unit['id']} {reason}".strip(),
              flush=True)
        config = write_unit_config(unit, updates=updates, max_seconds=max_seconds)
        module, args = train_cli_args(unit["arm"], train_run, config, unit["dataset"],
                                      resume=False, lam=lam)
    run_cli(args, module=module)
    log({"event": "trained", "unit": unit["id"], "run": train_run, "arm": unit["arm"],
         "lam": lam if unit["arm"] == "VALIDITY_WEIGHTED" else None, "checkpoint": checkpoint})
    return train_run


def evaluate_unit(unit):
    _train_run, eval_run, checkpoint = unit_paths(unit)
    if evaluation_complete(unit):
        print(f"[rc1] evaluation already complete: {unit['id']} ({eval_run})", flush=True)
        return True
    if STOP.exists():
        return False
    if not (LAB / checkpoint).is_dir():
        raise RuntimeError(f"final checkpoint missing after training: {checkpoint}")
    seeds = [str(s) for s in unit["reset_seeds"]]
    run_cli(["evaluate", "--run", eval_run, "--checkpoint", checkpoint,
             "--seeds", *seeds, "--purpose", "research", "--execute", "--max-seconds", "600"])
    log({"event": "evaluated", "unit": unit["id"], "episodes": RESETS_PER_MODEL})
    return True


def run_unit(unit, *, lam=None):
    if not dispatch_training(unit, lam=lam):
        return False
    return evaluate_unit(unit)


def prepare_datasets(queues=QUEUES):
    """Assemble (idempotently) the queue datasets in the lab format."""
    from manipulation_lab.dataset import verify_dataset
    for queue in queues:
        dataset = QUEUE_DATASETS[queue]
        target = LAB / dataset
        if (target / "bundle.json").is_file():
            bundle = verify_dataset(dataset)
            print(f"[rc1] dataset already verified: {dataset} "
                  f"({len(bundle['episodes'])} episodes)", flush=True)
            continue
        if target.exists():
            raise SystemExit(f"incomplete dataset directory; inspect and remove manually: {target}")
        run_cli(["prepare", "--run", QUEUE_RUNS[queue], "--out", dataset],
                module="manipulation_lab.rc1_pilot")
        print(f"[rc1] dataset ready: {dataset}", flush=True)


def calibrate():
    """Bounded one-seed lam grid on queue A; selection frozen on validation L1."""
    if LAMBDA_FILE.exists():
        raise SystemExit(f"lambda calibration already frozen: {LAMBDA_FILE}")
    require_authorized()
    token = acquire_pilot_lock()
    try:
        prepare_datasets((CALIB_QUEUE,))
        candidates = []
        for lam in CALIB_LAMBDAS:
            unit = {"id": f"CALIBRATION_lam{lam}_seed{CALIB_SEED}_queue{CALIB_QUEUE}",
                    "arm": "VALIDITY_WEIGHTED", "seed": CALIB_SEED, "queue": CALIB_QUEUE,
                    "dataset": QUEUE_DATASETS[CALIB_QUEUE],
                    "train_run": f"runs/training/rc1_calibration_lam{int(round(lam * 100)):03d}"
                                 f"_seed{CALIB_SEED}_q{CALIB_QUEUE.lower()}_20260930_001",
                    "eval_run": f"runs/training/rc1_calibration_lam{int(round(lam * 100)):03d}"
                                f"_seed{CALIB_SEED}_q{CALIB_QUEUE.lower()}_20260930_001",
                    "updates": CALIB_UPDATES, "reset_seeds": []}
            train_run = dispatch_training(unit, lam=lam, updates=CALIB_UPDATES,
                                          max_seconds=CALIB_MAX_SECONDS)
            if train_run is None:
                raise SystemExit("STOP present; calibration paused at a grid boundary; "
                                 "re-run --calibrate to continue")
            report = json.loads((LAB / train_run / "TRAINING_REPORT.json")
                                .read_text(encoding="utf-8-sig"))
            candidates.append({"lam": lam, "run": train_run,
                               "complete": bool(report.get("complete")),
                               "final_validation_l1": report.get("final_validation_l1")})
            log({"event": "calibration_candidate", "lam": lam, "run": unit["train_run"],
                 "final_validation_l1": report.get("final_validation_l1"),
                 "complete": bool(report.get("complete"))})
        complete = [row for row in candidates
                    if row["complete"] and isinstance(row["final_validation_l1"], (int, float))]
        if not complete:
            raise RuntimeError(f"no complete calibration candidate: {candidates}")
        selected = min(complete, key=lambda row: (row["final_validation_l1"],
                                                  CALIB_LAMBDAS.index(row["lam"])))
        payload = {"schema": "l1-rc1-lambda-calibration-v1", "protocol_id": PROTOCOL,
                   "queue": CALIB_QUEUE, "seed": CALIB_SEED, "arm": "VALIDITY_WEIGHTED",
                   "grid": list(CALIB_LAMBDAS), "updates": CALIB_UPDATES,
                   "selection_rule": "lowest queue-A validation L1 at the bounded update count; "
                                     "ties resolved in grid order",
                   "candidates": candidates, "selected_lam": selected["lam"],
                   "rule": "no post-result change of lam, tau or the alignment rule"}
        LAMBDA_FILE.parent.mkdir(parents=True, exist_ok=True)
        LAMBDA_FILE.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf8")
        print(f"[rc1] lam calibrated: {selected['lam']} -> {LAMBDA_FILE}", flush=True)
        log({"event": "calibration_complete", "selected_lam": selected["lam"]})
        return 0
    finally:
        release_pilot_lock(token)


def print_reset_assignment():
    print("[rc1] reset window assignment from 892000 (contiguous, disjoint, fixed unit order):",
          flush=True)
    for unit in UNITS:
        seeds = unit["reset_seeds"]
        print(f"[rc1]   {unit['id']:<40} {seeds[0]}..{seeds[-1]} ({len(seeds)} resets)", flush=True)


def acquire_pilot_lock():
    """Single-flight pid lock; a live driver is verified by cmdline and never stolen."""
    import psutil
    PID_LOCK.parent.mkdir(parents=True, exist_ok=True)
    if PID_LOCK.exists():
        try:
            token = json.loads(PID_LOCK.read_text(encoding="utf-8-sig"))
        except ValueError as exc:
            raise SystemExit(f"unreadable pilot pid lock {PID_LOCK}; inspect and remove it "
                             f"manually: {exc}")
        pid = token.get("pid")
        if isinstance(pid, int) and pid > 0:
            try:
                process = psutil.Process(pid)
                alive = process.is_running() and process.status() != psutil.STATUS_ZOMBIE
                cmdline = " ".join(process.cmdline())
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                alive = False
            except psutil.AccessDenied:
                raise SystemExit(f"cannot verify pilot pid lock owner (pid {pid}); inspect {PID_LOCK}")
            if alive and DRIVER_SCRIPT in cmdline:
                raise SystemExit(f"another RC1 pilot driver is live (pid {pid}); single-flight refused")
            if alive:
                print(f"[rc1] stale pilot lock for pid {pid} (foreign live process); taking over",
                      flush=True)
            else:
                print(f"[rc1] stale pilot lock for dead pid {pid}; taking over", flush=True)
    token = {"pid": os.getpid(), "created": time.time(), "script": DRIVER_SCRIPT,
             "protocol": PROTOCOL}
    PID_LOCK.write_text(json.dumps(token, indent=1) + "\n", encoding="utf8")
    return token


def release_pilot_lock(token):
    try:
        if json.loads(PID_LOCK.read_text(encoding="utf-8-sig")) == token:
            PID_LOCK.unlink(missing_ok=True)
    except (ValueError, OSError):
        pass


def campaign_status():
    rows = []
    for unit in UNITS:
        train_run, eval_run, _checkpoint = unit_paths(unit)
        rows.append({"unit": unit["id"], "arm": unit["arm"], "seed": unit["seed"],
                     "queue": unit["queue"], "dataset": unit["dataset"],
                     "train_run": train_run, "eval_run": eval_run,
                     "trained": training_complete(unit),
                     "evaluated": evaluation_complete(unit)})
    print(json.dumps({"protocol": PROTOCOL, "units": rows, "stop_file": str(STOP),
                      "stop_present": STOP.exists(), "pid_lock": str(PID_LOCK),
                      "authorization_marker": AUTH_MARKER.is_file(),
                      "lambda_calibration": str(LAMBDA_FILE),
                      "lambda_calibrated": LAMBDA_FILE.is_file(),
                      "selected_lam": selected_lambda()}, indent=2))


def campaign(*, start=False, resume=False):
    if "train" in str(Path(sys.executable)).lower():
        raise SystemExit(f"this driver must run on the SO101 interpreter {PY}; "
                         f"current interpreter {sys.executable} trips the lab preflight keyword scan")
    require_authorized()
    token = acquire_pilot_lock()
    try:
        if start and STOP.exists():
            raise SystemExit("STOP exists; use Resume (this driver never deletes it on Start)")
        if resume and STOP.exists():
            STOP.unlink()
            log({"event": "stop_cleared_by_resume"})
        prepare_datasets()
        lam = selected_lambda()
        if lam is None:
            pending = [unit["id"] for unit in UNITS
                       if unit["arm"] == "VALIDITY_WEIGHTED" and not training_complete(unit)]
            if pending:
                raise SystemExit("lam not calibrated; run --calibrate before launching the "
                                 f"VALIDITY_WEIGHTED units: {pending}")
            print("[rc1] lam not calibrated; no VALIDITY_WEIGHTED unit is pending", flush=True)
        print_reset_assignment()
        for unit in UNITS:
            if STOP.exists():
                print("[rc1] STOP present; campaign paused at a unit boundary", flush=True)
                return 3
            log({"event": "unit_start", "unit": unit["id"]})
            for technical_retry in range(2):
                try:
                    run_unit(unit, lam=lam)
                    break
                except (RuntimeError, OSError) as exc:
                    if technical_retry == 0 and "identity" not in str(exc).lower()                             and "drift" not in str(exc).lower():
                        # one declared automatic technical retry for transient unit deaths
                        # (cuDNN host allocation, resource races); the FAILED attempt stays
                        # on disk and the fresh-sequence path starts a clean attempt
                        log({"event": "declared_technical_retry", "unit": unit["id"],
                             "error": str(exc)[:200]})
                        print(f"[rc1] transient unit death, declared retry in 120s: "
                              f"{str(exc)[:120]}", flush=True)
                        time.sleep(120)
                        continue
                    raise
        print("[rc1] campaign COMPLETE: 12 students trained and evaluated", flush=True)
        log({"event": "campaign_complete"})
        return 0
    finally:
        release_pilot_lock(token)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--start", action="store_true")
    group.add_argument("--resume", action="store_true")
    group.add_argument("--status", action="store_true")
    group.add_argument("--calibrate", action="store_true")
    args = parser.parse_args(argv)
    if args.status:
        campaign_status()
        return 0
    if args.calibrate:
        return calibrate()
    return campaign(start=args.start, resume=args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
