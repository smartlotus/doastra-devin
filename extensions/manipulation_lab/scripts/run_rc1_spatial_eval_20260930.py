"""RC1 pilot spatial evaluation — shifted-condition read for the registered pilot students.

Runs the lab evaluator in --spatial mode for every pilot student over one shared seed base, so
every arm is measured on identical base resets.

Repaired in this revision (2026-10-01 evidence-repair package, task A03):
  * no argument now means help only; a run requires an explicit --start plus --authorization;
  * the authoritative STOP is the project root STOP, matching the low-level runtime guard;
  * a child's structured progress receipt decides completion.  A PAUSED, BUDGET_EXHAUSTED or
    FAILED child is never logged as done, and a finished loop is never reported as a complete
    campaign;
  * exit 3 is decoded from the child's recorded status, never treated as success.
Historical behaviour preserved: the transient-retry policy, the failed-attempt sequencing that
keeps a FAILED training attempt as evidence, and the per-model idempotent resume.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
PROJECT_ROOT = LAB.parents[1]
PY = r"C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe"
STOP = PROJECT_ROOT / "STOP"
RUN_STOP = LAB / "STOP"
ARMS = ("bc", "uniform_consistency", "validity_weighted")
SEEDS = (885001, 885002)
QUEUES = ("qa", "qb")
SEED_BASE = 893000
SEEDS_PER_MODEL = 25
CONDITIONS_PER_MODEL = 5
TRANSIENT = ("Main project STOP/lock exists",
             "Another compute process is listed by nvidia-smi",
             "Cannot establish exclusive GPU/render ownership")
# New entry-point convention (04 section 1).
EXIT_OK, EXIT_USAGE, EXIT_PAUSED, EXIT_BUDGET, EXIT_FAILED, EXIT_BLOCKED = 0, 2, 3, 4, 5, 6
TERMINAL_INCOMPLETE = ("PAUSED", "BUDGET_EXHAUSTED", "FAILED", "RUNNING", "LOADING")


def select_attempt(base_run):
    prefix = base_run.rsplit("_", 1)[0]
    number, existing = 1, []
    while (LAB / f"{prefix}_{number:03d}").exists():
        existing.append(f"{prefix}_{number:03d}")
        number += 1
    for candidate in reversed(existing):
        progress = LAB / candidate / "progress.json"
        if progress.is_file():
            record = json.loads(progress.read_text(encoding="utf-8-sig"))
            if record.get("status") == "COMPLETE":
                return candidate
    return f"{prefix}_{number:03d}"


def models():
    out = []
    for arm in ARMS:
        for seed in SEEDS:
            for queue in QUEUES:
                base = f"runs/training/rc1_pilot_{arm}_seed{seed}_{queue}_20260930_001"
                train_run = select_attempt(base)
                progress = LAB / train_run / "progress.json"
                if not progress.is_file() or json.loads(
                        progress.read_text(encoding="utf-8-sig")).get("status") != "COMPLETE":
                    raise RuntimeError(f"training not complete: {train_run}")
                checkpoint = LAB / train_run / "checkpoints/step_005000"
                if not checkpoint.is_dir():
                    raise RuntimeError(f"final checkpoint missing: {checkpoint}")
                eval_run = (f"runs/evaluation/rc1_pilot_{arm}_seed{seed}_{queue}"
                            f"_spatial_20260930_001")
                out.append({"id": f"{arm}_{seed}_{queue}", "arm": arm, "seed": seed,
                            "queue": queue, "train_run": train_run,
                            "checkpoint": str(checkpoint), "eval_run": eval_run})
    return out


def child_receipt(eval_run):
    """Read the child's own structured receipt; absence is never an implicit pass."""
    progress = LAB / eval_run / "progress.json"
    if not progress.is_file():
        return {"status": "NO_RECEIPT", "done": 0, "planned": CONDITIONS_PER_MODEL * SEEDS_PER_MODEL,
                "complete": False, "budget_compliant": None}
    record = json.loads(progress.read_text(encoding="utf-8-sig"))
    done = int(record.get("done", 0) or 0)
    planned = int(record.get("total", CONDITIONS_PER_MODEL * SEEDS_PER_MODEL)
                  or CONDITIONS_PER_MODEL * SEEDS_PER_MODEL)
    status = record.get("status")
    elapsed = record.get("elapsed_seconds", record.get("elapsed"))
    budget = record.get("budget_seconds", record.get("budget"))
    return {"status": status, "done": done, "planned": planned, "elapsed": elapsed,
            "budget_seconds": budget,
            "successes": record.get("successes"), "failures": record.get("failures"),
            "complete": status == "COMPLETE" and done >= planned,
            "budget_compliant": (elapsed is not None and budget is not None
                                 and float(elapsed) <= float(budget))
            if budget is not None else None}


def run_cli(args, *, allow_incomplete=True):
    import os

    env = {**os.environ, "PYTHONPATH": str(LAB / "src"), "PYTHONUTF8": "1"}
    for attempt in range(60):
        result = subprocess.run([PY, "-B", "-m", "manipulation_lab", *args],
                                cwd=str(LAB), env=env, capture_output=True, text=True)
        if result.returncode == 0:
            return result
        if any(marker in (result.stderr or "") for marker in TRANSIENT) and attempt < 59:
            print(f"[rc1eval] transient; retry {attempt + 1} in 30s", flush=True)
            time.sleep(30)
            continue
        if result.returncode == 3 and allow_incomplete:
            # Decoded below from the child's recorded status; never treated as completion and
            # never converted into fabricated episodes.
            return result
        raise RuntimeError(f"lab CLI exited {result.returncode}: {args} :: "
                           f"{(result.stderr or '')[-1200:]}")
    return result


def authorization_ok(path):
    """A new run needs an explicit, structured authorization; a stale marker is not one."""
    if not path:
        return False, "no --authorization argument"
    file = Path(path)
    if not file.is_absolute():
        file = PROJECT_ROOT / path
    if not file.is_file():
        return False, f"authorization file absent: {file}"
    try:
        record = json.loads(file.read_text(encoding="utf-8-sig"))
    except Exception as exc:  # noqa: BLE001
        return False, f"authorization unreadable: {type(exc).__name__}: {exc}"
    if not record.get("grant_spatial_evaluation"):
        return False, "authorization does not grant spatial evaluation"
    if not record.get("protocol_digest"):
        return False, "authorization carries no protocol digest"
    return True, str(record["protocol_digest"])


def log_event(log_path, payload):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(payload) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--start", action="store_true", help="run the evaluation queue")
    action.add_argument("--status", action="store_true", help="read receipts only")
    action.add_argument("--resume", action="store_true",
                        help="resume existing partial evaluation runs; still requires --authorization")
    parser.add_argument("--authorization", default=None,
                        help="path to a structured authorization granting this protocol")
    parser.add_argument("--max-seconds", type=int, default=600)
    args = parser.parse_args(argv)

    if not (args.start or args.status or args.resume):
        # No argument must never reach an experiment: help only, exit usage.
        parser.print_help()
        print("[rc1eval] no action given; nothing dispatched", flush=True)
        return EXIT_USAGE
    if args.status:
        for model in models():
            receipt = child_receipt(model["eval_run"])
            print(f"{model['id']:<40} {receipt['status']:<16} "
                  f"done={receipt['done']}/{receipt['planned']} "
                  f"successes={receipt.get('successes', '?')} complete={receipt['complete']}")
        return EXIT_OK
    if STOP.exists():
        print(f"[rc1eval] project-root STOP present at {STOP}; nothing dispatched", flush=True)
        return EXIT_PAUSED
    granted, detail = authorization_ok(args.authorization)
    if not granted:
        print(f"[rc1eval] blocked: {detail}", flush=True)
        return EXIT_BLOCKED
    log_path = LAB / "reports/rc1_collection_freeze/spatial_eval_log.jsonl"
    started = time.time()
    outcomes, models_all = [], models()
    for model in models_all:
        if STOP.exists():
            print("[rc1eval] STOP present; paused at a model boundary", flush=True)
            return EXIT_PAUSED
        if not args.resume and child_receipt(model["eval_run"])["complete"]:
            print(f"[rc1eval] already complete: {model['id']}", flush=True)
            outcomes.append({"model": model["id"], "status": "COMPLETE", "skipped": True})
            continue
        print(f"[rc1eval] evaluating {model['id']}", flush=True)
        manifest = LAB / model["eval_run"] / "manifest.json"
        if manifest.is_file():
            run_cli(["evaluate-resume", "--run", model["eval_run"], "--execute"])
        else:
            seeds = [str(SEED_BASE + i) for i in range(SEEDS_PER_MODEL)]
            run_cli(["evaluate", "--run", model["eval_run"], "--checkpoint",
                     model["checkpoint"], "--seeds", *seeds, "--spatial",
                     "--purpose", "research", "--execute", "--max-seconds", str(args.max_seconds)])
        receipt = child_receipt(model["eval_run"])
        # Only a verified complete receipt is logged as done; anything else records its real
        # status so the campaign can never be summarised from a loop that merely finished.
        log_event(log_path, {"event": "spatial_eval_complete" if receipt["complete"]
                             else "spatial_eval_incomplete",
                             "model": model["id"], "status": receipt["status"],
                             "done": receipt["done"], "planned": receipt["planned"],
                             "budget_compliant": receipt["budget_compliant"],
                             "authorization_digest": detail,
                             "at": time.strftime("%H:%M:%S")})
        outcomes.append({"model": model["id"], "status": receipt["status"],
                         "complete": receipt["complete"], "done": receipt["done"],
                         "planned": receipt["planned"]})
    complete = [o for o in outcomes if o.get("complete")]
    incomplete = [o for o in outcomes if not o.get("complete")]
    print(f"[rc1eval] pass finished in {time.time() - started:.0f} s wall; "
          f"{len(complete)}/{len(outcomes)} models carry a complete receipt", flush=True)
    if incomplete:
        for item in incomplete:
            print(f"[rc1eval] INCOMPLETE {item['model']}: status={item['status']} "
                  f"done={item['done']}/{item['planned']}", flush=True)
        if any(str(i["status"]) == "BUDGET_EXHAUSTED" for i in incomplete):
            return EXIT_BUDGET
        if any(str(i["status"]) == "PAUSED" for i in incomplete):
            return EXIT_PAUSED
        return EXIT_FAILED
    print("[rc1eval] campaign COMPLETE: every expected job has a valid terminal receipt", flush=True)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
