"""D1 deep-band confirmation arm, execution revision r2 (Stage04 C01b, Stage05 closure).

Scientific protocol is unchanged from the r1 driver and stays frozen in
plans/20260928_d1_deepline/D1_PREREGISTRATION.md: rule v3 screening at updates
751-1000, a second correlated window 1751-2000 of the SAME run for the 0.31-0.38
band, resume accepted seeds to 10000, then home resets 880300-880303 plus
train/validation diagnostics, with the per-pool primary gate on home successes.

Execution path repairs over r1:
- static preflight before a candidate attempt is reserved;
- the resource window is asked with a ~0.2 s probe instead of spawning a ~10 s worker
  reload only to be refused, waits are bounded, and a block reserves no attempt and
  does not advance to the next scientific candidate;
- waiting, measured compute and unknown durations are kept apart in the ledger;
- explicit return-code propagation, pool-scoped diagnostic write/read from one
  template, and identity-bound complete episode accounting;
- PID/create-time/run-bound lock recovery that refuses unsafe cases;
- the second window is recorded as correlated, never as an independent replicate.

Launch remains user-only. This file grants no authorization by existing.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from manipulation_lab import adjudication as adj          # noqa: E402
from manipulation_lab import d1_execution as d1x          # noqa: E402
from manipulation_lab.runtime import Blocked              # noqa: E402
from manipulation_lab.storage import atomic_write, file_hash, read_json  # noqa: E402

PY = ROOT / ".venv-train/Scripts/python.exe"
DATASET = "datasets/m1_research_20260925_001"
HOME_SEEDS = [880300, 880301, 880302, 880303]
STAGE_REL = "reports/d1_deepline_20260928"
REVISION = "r2"
RESOURCE_SCOPE = "shared_project"
POLL_SECONDS = 60
RELOAD_AVOIDED_SECONDS = 10.0          # measured verify_dataset cost per avoided worker spawn
POOLS = {"d1_pool1": [881001, 881011, 881021, 881031, 881041, 881051],
         "d1_pool2": [882001, 882011, 882021, 882031, 882041, 882051]}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def revision_id():
    """Execution identity: semantic bytes, so a line-ending-only checkout cannot orphan a log."""
    return d1x.source_digest(Path(__file__).resolve())["normalized_sha256"][:12]


def driver_digests():
    return d1x.source_digest(Path(__file__).resolve())


class Log:
    def __init__(self, path):
        self.path = Path(path)
        self.driver_sha256 = revision_id()

    def append(self, entry):
        entries = read_json(self.path) if self.path.exists() else []
        entries.append({"at": now(), "revision": REVISION, "driver_sha256": self.driver_sha256,
                        **entry})
        atomic_write(self.path, (json.dumps(entries, indent=2) + "\n").encode(), replace=True)
        print(json.dumps(entries[-1], default=str)[:400], flush=True)


def invoke(args, *, raw=False):
    import os
    import subprocess
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1"}
    command = [str(PY), "-B", *([] if raw else ["-m", "manipulation_lab"]), *args]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)


def run_stage(stage, command, *, log, pause_marker, budget_seconds, raw=False,
              artifacts_ok=lambda result: True, pause_is_final=False):
    """Wait for the resource window cheaply, then spawn at most once per call.

    Returns (result, disposition, elapsed). ``resource_blocked`` means no attempt was
    reserved, so the caller must stop the pool rather than move to another candidate.
    """
    def spawn():
        started = time.monotonic()
        result = invoke(command, raw=raw)
        result.stage_seconds = round(time.monotonic() - started, 3)
        return result

    waited = {"probes": 0}

    def on_event(event):
        waited["probes"] = event["probe"]
        log.append({"event": "resource_wait", "stage": stage, "probe": event["probe"],
                    "reason": event["reason"], "attempt_consumed": False})

    def blocked_probe():
        return d1x.resource_window(render=True, scope=RESOURCE_SCOPE)

    wait = d1x.bounded_resource_wait(probe=blocked_probe, spawn=spawn, budget_seconds=budget_seconds,
                                     poll_seconds=POLL_SECONDS, on_event=on_event,
                                     stop_requested=lambda: pause_marker.exists())
    probe_ms = wait.get("probe_ms", 0.0)
    if wait["outcome"] == "artifact_block":
        ownership = wait.get("ownership") or {}
        log.append({"event": "blocked_by_control_plane_artifact", "stage": stage,
                    "reason": wait["reason"], "probes": wait["probes"],
                    "keyword_artifacts": ownership.get("keyword_artifacts"),
                    "real_owners": ownership.get("real_owners"),
                    "attempt_consumed": False,
                    "note": "no process actually holds the GPU or the lab worker lock; the refusal "
                            "comes from the exclusive-render keyword scan matching an interpreter "
                            "path. The pool stops here instead of paying the wait budget for a "
                            "bookkeeping artifact. Resolve ownership with the runtime owner."})
        return None, "artifact_block", d1x.elapsed_categories(
            wait_seconds=wait["wait_seconds"], probe_ms=probe_ms)
    if wait["outcome"] == "probe_failed":
        log.append({"event": "resource_probe_failed", "stage": stage, "reason": wait["reason"],
                    "probes": wait["probes"], "attempt_consumed": False,
                    "note": "the platform could not answer the resource question; the pool stops "
                            "instead of spending the wait budget on guesses"})
        return None, "probe_failed", d1x.elapsed_categories(
            wait_seconds=wait["wait_seconds"], probe_ms=probe_ms)
    if wait["outcome"] == "stopped":
        log.append({"event": "operator_pause_honored", "stage": stage, "at": "resource_wait",
                    "probes": wait["probes"], "wait_seconds": wait["wait_seconds"],
                    "attempt_consumed": False})
        return None, "stopped", d1x.elapsed_categories(
            wait_seconds=wait["wait_seconds"], probe_ms=probe_ms,
            reload_avoided_seconds=wait["probes"] * RELOAD_AVOIDED_SECONDS)
    if wait["outcome"] == "exhausted":
        log.append({"event": "resource_budget_exhausted", "stage": stage,
                    "probes": wait["probes"], "wait_seconds": wait["wait_seconds"],
                    "reason": wait["reason"], "attempt_consumed": False})
        return None, d1x.RESOURCE_BLOCKED, d1x.elapsed_categories(
            wait_seconds=wait["wait_seconds"], probe_ms=probe_ms,
            reload_avoided_seconds=wait["probes"] * RELOAD_AVOIDED_SECONDS)
    result = wait["result"]
    if wait["outcome"] == "blocked_after_clear_probe":
        log.append({"event": "resource_block", "stage": stage, "reason": wait["reason"],
                    "probes": wait["probes"], "attempt_consumed": False})
        return result, d1x.RESOURCE_BLOCKED, d1x.elapsed_categories(
            wait_seconds=wait["wait_seconds"], probe_ms=probe_ms,
            reload_avoided_seconds=(wait["probes"] - 1) * RELOAD_AVOIDED_SECONDS)
    outcome = d1x.stage_outcome(stage, returncode=result.returncode, stderr=result.stderr,
                                artifacts_ok=bool(artifacts_ok(result)),
                                pause_is_final=pause_is_final)
    elapsed = d1x.elapsed_categories(wait_seconds=wait["wait_seconds"], probe_ms=probe_ms,
                                     reload_avoided_seconds=(wait["probes"] - 1) * RELOAD_AVOIDED_SECONDS,
                                     spawn_seconds=getattr(result, "stage_seconds", None))
    if outcome["status"] in (d1x.TECHNICAL_EXIT, d1x.PAUSED):
        log.append({"event": stage + "_" + outcome["status"], "stage": stage,
                    "returncode": outcome["returncode"], "reason": outcome["reason"],
                    "stderr_tail": (result.stderr or "")[-300:], **elapsed})
    return result, outcome["status"], elapsed


def report_losses(run_dir, step):
    """Read the recorded loss trace for one checkpoint without opening a CUDA session."""
    import torch
    state = torch.load(Path(run_dir) / "checkpoints" / f"step_{step:06d}" / "state.pt",
                       map_location="cpu", weights_only=False)
    return state["losses"]


def candidate_window(run_dir, step, *, start, end):
    rows = d1x.loss_window_rows(report_losses(run_dir, step), start=start, end=end)
    return adj.plateau_window_mean(rows)


def candidate_record(paths, *, log, pause_marker, resource_budget_seconds):
    seed = paths["seed"]
    record = {"seed": seed, "paths": {key: value for key, value in paths.items()
                                      if key.endswith("_rel")},
              "attempt_consumed": False, "elapsed": [], "disposition": d1x.DISPOSITION_NOT_STARTED}

    def note(elapsed):
        record["elapsed"].append(elapsed)
        record["attempt_consumed"] = record["attempt_consumed"] or True

    def stop_if_blocked(stage, status, result):
        if status == "stopped":
            record["disposition"] = d1x.DISPOSITION_OPERATOR_PAUSED
            record["attempt_consumed"] = False
            return "pause"
        if status not in (d1x.RESOURCE_BLOCKED, "probe_failed", "artifact_block"):
            return None
        record.update(disposition=d1x.DISPOSITION_RESOURCE_BLOCKED, attempt_consumed=False,
                      blocked_stage=stage, blocked_reason=status)
        return "resource"

    problems = d1x.preflight_candidate(ROOT, paths, dataset_rel=DATASET, home_seeds=HOME_SEEDS)
    if problems:
        record.update(disposition=d1x.DISPOSITION_TECHNICAL_EXIT, problems=list(problems),
                      attempt_consumed=False)
        log.append({"event": "preflight_refused", "seed": seed, "problems": list(problems)})
        return record, "preflight"
    run_rel, cfg = paths["train_rel"], paths["config_rel"]
    screen_checkpoint = ROOT / paths["screen_checkpoint_rel"]

    if not screen_checkpoint.exists():
        _result, status, elapsed = run_stage(
            "screen", ["train", "--config", cfg, "--dataset", DATASET, "--run", run_rel,
                       "--execute", "--pause-after", str(d1x.SCREEN_STEP)],
            log=log, pause_marker=pause_marker, budget_seconds=resource_budget_seconds,
            artifacts_ok=lambda _r: screen_checkpoint.exists())
        note(elapsed)
        halted = stop_if_blocked("screen", status, _result)
        if halted:
            return record, halted
        if status != d1x.COMPLETE:
            record.update(disposition=d1x.DISPOSITION_TECHNICAL_EXIT, attempt_consumed=True)
            log.append({"event": "screen_technical_exit", "seed": seed})
            return record, "technical"

    try:
        w1 = candidate_window(ROOT / run_rel, d1x.SCREEN_STEP,
                              start=adj.WINDOW_START, end=adj.WINDOW_END)
    except ValueError as exc:
        record.update(disposition=d1x.DISPOSITION_WINDOW_UNKNOWN, attempt_consumed=True,
                      reason=str(exc))
        log.append({"event": "window_unknown", "seed": seed, "stage": "screen", "reason": str(exc)})
        return record, "window"
    verdict = adj.rule_v3_verdict(w1)
    record.update(window_1=w1, verdict=verdict["verdict"], attempt_consumed=True)
    log.append({"event": "screened", "seed": seed, "w1": w1, "verdict": verdict["verdict"],
                "window_kind": "primary_window_of_this_trajectory"})
    if verdict["verdict"] == "discard":
        record["disposition"] = d1x.DISPOSITION_DISCARD
        log.append({"event": "discarded", "seed": seed, "w1": w1, "reason": "rule_v3_above_boundary"})
        return record, "scientific"

    if verdict["second_window_required"]:
        if pause_marker.exists():
            record["disposition"] = d1x.DISPOSITION_OPERATOR_PAUSED
            log.append({"event": "operator_pause_honored", "seed": seed, "at": "pre_second_window"})
            return record, "pause"
        second_checkpoint = ROOT / run_rel / "checkpoints" / f"step_{d1x.SECOND_WINDOW_STEP:06d}"
        _result, status, elapsed = run_stage(
            "correlated_second_window",
            ["train-resume", "--run", run_rel, "--execute", "--pause-after",
             str(d1x.SECOND_WINDOW_STEP)],
            log=log, pause_marker=pause_marker, budget_seconds=resource_budget_seconds,
            artifacts_ok=lambda _r: second_checkpoint.exists())
        note(elapsed)
        halted = stop_if_blocked("correlated_second_window", status, _result)
        if halted:
            return record, halted
        if status != d1x.COMPLETE:
            record.update(disposition=d1x.DISPOSITION_TECHNICAL_EXIT, attempt_consumed=True)
            return record, "technical"
        try:
            w2 = candidate_window(ROOT / run_rel, d1x.SECOND_WINDOW_STEP, start=1751, end=2000)
        except ValueError as exc:
            record.update(disposition=d1x.DISPOSITION_WINDOW_UNKNOWN, attempt_consumed=True,
                          reason=str(exc))
            log.append({"event": "window_unknown", "seed": seed,
                        "stage": "correlated_second_window", "reason": str(exc)})
            return record, "window"
        second = adj.rule_v3_second_window(w2)
        record.update(window_2=w2, second_verdict=second)
        log.append({"event": "correlated_second_window_verdict", "seed": seed, "w2": w2,
                    "verdict": second, "independent_replication": False,
                    "window_kind": "later_window_of_the_same_learning_trajectory"})
        if second == "discard":
            record["disposition"] = d1x.DISPOSITION_DISCARD
            log.append({"event": "discarded", "seed": seed, "w2": w2,
                        "reason": "correlated_second_window_above_accept"})
            return record, "scientific"

    if pause_marker.exists():
        record["disposition"] = d1x.DISPOSITION_OPERATOR_PAUSED
        log.append({"event": "operator_pause_honored", "seed": seed, "at": "pre_final_resume"})
        return record, "pause"
    report_path = ROOT / run_rel / "TRAINING_REPORT.json"
    _result, status, elapsed = run_stage(
        "final_resume", ["train-resume", "--run", run_rel, "--execute"], log=log,
        pause_marker=pause_marker, budget_seconds=resource_budget_seconds, pause_is_final=True,
        artifacts_ok=lambda _r: d1x.training_report_final(report_path)[0])
    final_ok, report = d1x.training_report_final(report_path)
    elapsed["measured_active_compute_seconds"] = report.get("active_total_seconds")
    elapsed["measured_wall_seconds"] = report.get("wall_seconds")
    note(elapsed)
    record["active_seconds"] = float(report.get("active_total_seconds") or 0.0)
    record["training_report"] = report
    halted = stop_if_blocked("final_resume", status, _result)
    if halted:
        return record, halted
    if not final_ok:
        record.update(disposition=d1x.DISPOSITION_TECHNICAL_EXIT, attempt_consumed=True,
                      training_status=report.get("status"), training_steps=report.get("steps"))
        log.append({"event": "final_resume_technical_exit", "seed": seed, "report": report,
                    "reason": "the report does not describe a completed training at step 10000"})
        return record, "technical"

    evaluate = ["evaluate", "--run", paths["eval_rel"], "--checkpoint", paths["checkpoint_rel"],
                "--seeds", *[str(value) for value in HOME_SEEDS], "--purpose", "research",
                "--execute"]
    diag = [str(ROOT / "scripts/diagnose_policy_20260923.py").replace("\\", "/"),
            "--checkpoint", paths["checkpoint_rel"], "--dataset", DATASET,
            "--teacher-partitions", "train,validation", "--out", paths["diag_dir_rel"]]
    home = dx = None
    for stage, command, raw in (("home_evaluation", evaluate, False), ("diagnostics", diag, True)):
        if stage == "home_evaluation":
            try:
                home = d1x.read_home_outcome(ROOT, paths, home_seeds=HOME_SEEDS)
                log.append({"event": "home_evaluation_reused", "seed": seed})
                continue
            except d1x.OutcomeIncomplete:
                home = None
        elif (ROOT / paths["diag_payload_rel"]).is_file():
            record["dx"] = dx = d1x.read_dx_gate(ROOT, paths)
            log.append({"event": "diagnostics_reused", "seed": seed, "gate": dx["gate"]})
            continue
        _result, status, elapsed = run_stage(stage, command, log=log, pause_marker=pause_marker,
                                             budget_seconds=resource_budget_seconds, raw=raw,
                                             pause_is_final=True)
        note(elapsed)
        halted = stop_if_blocked(stage, status, _result)
        if halted:
            return record, halted
        if status != d1x.COMPLETE:
            record.update(disposition=d1x.DISPOSITION_TECHNICAL_EXIT, attempt_consumed=True)
            return record, "technical"
    try:
        record["home_outcome"] = home or d1x.read_home_outcome(ROOT, paths, home_seeds=HOME_SEEDS)
    except d1x.OutcomeIncomplete as exc:
        record.update(disposition=d1x.DISPOSITION_TECHNICAL_EXIT, attempt_consumed=True,
                      reason=str(exc))
        log.append({"event": "home_incomplete", "seed": seed, "reason": str(exc)})
        return record, "technical"
    record["dx"] = dx if dx is not None else d1x.read_dx_gate(ROOT, paths)
    record.update(disposition=d1x.DISPOSITION_DELIVERED, attempt_consumed=True,
                  home_successes=record["home_outcome"]["successes"],
                  home_planned=record["home_outcome"]["planned"],
                  lifted=record["home_outcome"]["lifted"],
                  diag_status=record["dx"]["status"], dx_gate=record["dx"]["gate"])
    log.append({"event": "delivered", "seed": seed, "home": record["home_outcome"],
                "dx": record["dx"],
                "separation": "full_task_success_is_independent_of_the_dx_proxy"})
    return record, "scientific"


def merge_records(prior_entries, fresh):
    """Rebuild the full candidate account: this launch wins, earlier launches are not lost."""
    by_seed = {record["seed"]: record for record in d1x.ledger_from_log(prior_entries)}
    for record in fresh:
        by_seed[record["seed"]] = {**by_seed.get(record["seed"], {}),
                                   **{key: value for key, value in record.items()
                                      if key != "occurrences"}}
    return [by_seed[seed] for seed in sorted(by_seed)]


def aggregate_elapsed(records):
    """Sum the elapsed categories the ledger keeps apart, without mixing them."""
    keys = ("waiting_wall_seconds", "worker_reload_avoided_seconds", "resource_probe_ms")
    totals = {key: 0.0 for key in keys}
    measured = {"measured_spawn_seconds": [], "measured_active_compute_seconds": [],
                "measured_wall_seconds": []}
    unknown = set()
    for record in records:
        for elapsed in record.get("elapsed") or []:
            for key in keys:
                totals[key] += float(elapsed.get(key) or 0.0)
            for key in measured:
                if elapsed.get(key) is not None:
                    measured[key].append(float(elapsed[key]))
            unknown.update(elapsed.get("unknown_durations") or [])
    return {"infrastructure": {key: round(value, 3) for key, value in totals.items()},
            "measured": {key: (round(sum(values), 3) if values else None) for key, values in measured.items()},
            "unknown_durations": sorted(unknown),
            "active_clock_excludes_input_verification_and_resource_preflight": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", choices=sorted(POOLS))
    parser.add_argument("--resource-budget-seconds", type=int, default=6 * 3600)
    parser.add_argument("--resume", action="store_true",
                        help="append to an existing r2 log recorded by this same driver digest")
    args = parser.parse_args(argv)
    pool_dir = ROOT / f"{STAGE_REL}_{REVISION}" / args.pool
    pool_dir.mkdir(parents=True, exist_ok=True)
    log = Log(pool_dir / "DECISION_LOG.json")
    prior_entries = []
    if log.path.exists() and not args.resume:
        raise SystemExit(f"refusing to overwrite {log.path}; pass --resume after inspecting it")
    if args.resume:
        prior_entries = read_json(log.path)
        foreign = sorted({str(entry.get("driver_sha256")) for entry in prior_entries
                          if entry.get("driver_sha256") != log.driver_sha256})
        if foreign:
            raise SystemExit(f"log holds another driver identity {foreign}; start a new revision group")
    pause_marker = ROOT / ".runtime/d1/STOP"
    records = []
    stop_reason = None
    log.append({"event": "pool_start", "pool": args.pool, "seeds": POOLS[args.pool], "rule": "v3",
                "dataset": DATASET, "dataset_sha256": file_hash(ROOT / DATASET / "bundle.json"),
                "execution_identity_suffix": "20260928_002",
                "driver_digests": driver_digests(),
                "technical_replacement_of": f"{STAGE_REL}/{args.pool}",
                "resource_budget_seconds": args.resource_budget_seconds, "poll_seconds": POLL_SECONDS,
                "prereg_digests": d1x.source_digest(ROOT / "plans/20260928_d1_deepline/D1_PREREGISTRATION.md")})
    for seed in POOLS[args.pool]:
        if pause_marker.exists():
            log.append({"event": "operator_pause_honored", "seed": seed, "at": "seed_boundary"})
            stop_reason = "operator_pause"
            break
        paths = paths_for(args.pool, seed)
        try:
            d1x.reclaim_worker_lock(ROOT, paths["train_rel"])
        except Blocked as exc:
            log.append({"event": "resource_block", "seed": seed, "stage": "worker_lock",
                        "reason": str(exc), "attempt_consumed": False})
            stop_reason = "worker_lock"
            break
        record, stop = candidate_record(paths, log=log, pause_marker=pause_marker,
                                        resource_budget_seconds=args.resource_budget_seconds)
        records.append(record)
        if stop in ("preflight", "resource"):
            stop_reason = stop
            break
        if stop == "pause":
            stop_reason = "operator_pause"
            break
    accounted = merge_records(prior_entries, records)
    disposition = d1x.pool_disposition(args.pool, accounted, registered_seeds=POOLS[args.pool])
    disposition["stopped_before_pool_end"] = stop_reason
    disposition["elapsed_categories"] = aggregate_elapsed(records)
    disposition["authorization_note"] = "prepared, not authorized; launching requires a user instruction for this exact pool and revision"
    atomic_write(pool_dir / "POOL_DISPOSITION.json",
                 (json.dumps(disposition, indent=2) + "\n").encode(), replace=True)
    atomic_write(pool_dir / "COST_LEDGER.json",
                 (json.dumps({"pool": args.pool, "revision": REVISION, "candidates": accounted,
                              "elapsed_categories": disposition["elapsed_categories"],
                              "cost": disposition["cost"]}, indent=2) + "\n").encode(), replace=True)
    log.append({"event": "pool_verdict", **{key: value for key, value in disposition.items()
                                           if key != "cost"}})
    return 0 if disposition["verdict_valid"] else 1


def paths_for(pool_name, seed):
    return d1x.candidate_paths(pool_name, seed, stage_rel=f"{STAGE_REL}_{REVISION}")


if __name__ == "__main__":
    raise SystemExit(main())
