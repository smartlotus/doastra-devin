"""Serial dispatcher and analyzer for L1_RC0_COHORT_REPLICATION_V2 (S1).

One job at a time on one GPU. A campaign is COMPLETE only when every expected training receipt and
every expected evaluation gate exists and passes its own identity checks - never because a loop
finished. A PAUSED or budget-exhausted child stops the queue; a technical failure stops the
dependent nodes; neither is ever reported as a policy result, and nothing is deleted to make room.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import execution_control  # noqa: E402
from research.generalization import rc0_replication_v2 as protocol  # noqa: E402

TRAIN_ORDER = [(c, a, s) for c in protocol.COHORTS for a in protocol.ARMS
               for s in protocol.OPTIMIZER_SEEDS]
MIN_FREE_BYTES_AT_DISPATCH = protocol.MIN_FREE_DISK_BYTES
CHILD_TIMEOUT_SECONDS = 60 * 60


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def machine_gate():
    """Re-measure at dispatch time. A frozen estimate is never treated as current availability."""
    ownership = execution_control.gpu_ownership()
    free = shutil.disk_usage(str(ROOT)).free
    stop = (ROOT / "STOP").exists()
    reasons = []
    if stop:
        reasons.append("project-root STOP present")
    if ownership["busy"]:
        reasons.append(f"GPU not exclusive: {ownership['state']} "
                       f"{ownership.get('foreign_pids') or ownership.get('reason')}")
    if free < MIN_FREE_BYTES_AT_DISPATCH:
        reasons.append(f"free disk {free/1e9:.2f} GB below the {MIN_FREE_BYTES_AT_DISPATCH/1e9:.0f} "
                       "GB reservation floor; historical evidence is not deleted to make room")
    return {"dispatchable": not reasons, "reasons": reasons, "gpu": ownership,
            "free_bytes": free, "stop_present": stop, "measured_utc": now_utc()}


def campaign_root(cfg, digest):
    return ROOT / protocol.RUN_ROOT_TEMPLATE.format(digest12=digest[:12])


def train_receipt_ok(run, digest, cohort, arm, seed):
    path = Path(run) / "v2_receipt.json"
    if not path.is_file():
        return False, "no training receipt"
    try:
        record = read_json(path)
    except Exception as exc:  # noqa: BLE001
        return False, f"receipt unreadable: {exc}"
    problems = []
    if record.get("status") != "COMPLETE":
        problems.append(f"status {record.get('status')!r}")
    if record.get("protocol_digest") != digest:
        problems.append("receipt digest differs from the frozen protocol")
    if (record.get("cohort"), record.get("arm"), record.get("optimizer_seed")) \
            != (cohort, arm, seed):
        problems.append("receipt identity differs from the requested job")
    ckpt = Path(record.get("scientific_checkpoint") or "")
    if not ckpt.is_dir():
        problems.append("final checkpoint directory absent")
    else:
        try:
            from spatial.student_train import verify_checkpoint
            verify_checkpoint(ckpt)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"checkpoint verification failed: {exc}")
    return (not problems), "; ".join(problems)


def gate_ok(run, cell):
    path = Path(run) / "gate.json"
    if not path.is_file():
        return False, "no gate.json"
    try:
        gate = read_json(path)
    except Exception as exc:  # noqa: BLE001
        return False, f"gate unreadable: {exc}"
    problems = []
    if gate.get("verdict") != "PASS":
        problems.append(f"verdict {gate.get('verdict')!r}")
    if int(gate.get("valid") or 0) < protocol.MIN_VALID_PER_CELL:
        problems.append(f"valid {gate.get('valid')} below the completeness screen "
                        f"{protocol.MIN_VALID_PER_CELL}")
    if gate.get("expected") is not None and gate.get("observed") != gate.get("expected"):
        problems.append(f"observed {gate.get('observed')} != expected {gate.get('expected')}")
    if problems:
        return False, "; ".join(problems)
    return True, ""


def child(cmd, log_path):
    with open(log_path, "a", encoding="utf-8") as sink:
        sink.write(f"\n=== {now_utc()} {' '.join(cmd)} ===\n")
        sink.flush()
        return subprocess.run(cmd, cwd=str(ROOT), stdout=sink, stderr=subprocess.STDOUT,
                              timeout=CHILD_TIMEOUT_SECONDS).returncode


def dispatch(cfg, digest, *, do_training=True, do_evaluation=True, only=None):
    root = campaign_root(cfg, digest)
    log = root / "dispatch_log.txt"
    root.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    results = []

    def blocked(prefix, item):
        gate = machine_gate()
        if not gate["dispatchable"]:
            entry = {"phase": prefix, "job": item, "status": "BLOCKED",
                     "reasons": gate["reasons"], "recorded_utc": now_utc()}
            results.append(entry)
            with log.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(entry, sort_keys=True) + "\n")
            return entry
        return None

    if do_training:
        for cohort, arm, seed in TRAIN_ORDER:
            if only and (cohort, arm, seed) != only:
                continue
            run = root / f"train_{cohort}_{arm}_seed{seed}"
            ok, why = train_receipt_ok(run, digest, cohort, arm, seed)
            if ok:
                results.append({"phase": "training", "job": run.name, "status": "COMPLETE",
                                "skipped": "receipt already valid"})
                continue
            stall = blocked("training", run.name)
            if stall:
                return {"status": stall["status"], "reasons": stall["reasons"],
                        "results": results}
            code = child([py, "-B", str(ROOT / "scripts" / "l1_rc0_replication_v2_train.py"),
                          "--freeze", str(root / "FREEZE.json"), "--cohort", cohort,
                          "--arm", arm, "--seed", str(seed)], log)
            ok, why = train_receipt_ok(run, digest, cohort, arm, seed)
            entry = {"phase": "training", "job": run.name, "returncode": code,
                     "status": "COMPLETE" if ok else "INCOMPLETE_OR_FAILED",
                     "detail": why or None, "recorded_utc": now_utc()}
            results.append(entry)
            with log.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(entry, sort_keys=True) + "\n")
            if not ok:
                return {"status": "HALTED_TRAINING_INCOMPLETE", "halted_at": run.name,
                        "detail": why, "results": results}

    if do_evaluation:
        cells = protocol.evaluation_cells(cfg, digest[:12])
        for cell in cells:
            run = ROOT / cell["run"]
            ok, why = gate_ok(run, cell)
            if ok:
                results.append({"phase": "evaluation", "job": run.name, "status": "COMPLETE",
                                "skipped": "gate already valid"})
                continue
            if not (root / f"train_{cell['cohort']}_{cell['arm']}_seed{cell['optimizer_seed']}"
                    ).is_dir():
                results.append({"phase": "evaluation", "job": run.name,
                                "status": "BLOCKED", "detail": "its model has no training run"})
                continue
            stall = blocked("evaluation", run.name)
            if stall:
                return {"status": stall["status"], "reasons": stall["reasons"],
                        "results": results}
            code = child([py, "-B", str(ROOT / "scripts" / "l1_rc0_replication_v2_eval.py"),
                          "--freeze", str(root / "FREEZE.json"), "--cohort", cell["cohort"],
                          "--arm", cell["arm"], "--seed", str(cell["optimizer_seed"]),
                          "--condition", cell["condition"]], log)
            ok, why = gate_ok(run, cell)
            entry = {"phase": "evaluation", "job": run.name, "returncode": code,
                     "status": "COMPLETE" if ok else "INCOMPLETE_OR_FAILED",
                     "detail": why or None, "recorded_utc": now_utc()}
            results.append(entry)
            with log.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(entry, sort_keys=True) + "\n")
            if not ok and code != 0:
                return {"status": "HALTED_EVALUATION_INCOMPLETE", "halted_at": run.name,
                        "detail": why, "results": results}
    complete = evaluate_completeness(cfg, digest)
    return {"status": "CAMPAIGN_COMPLETE" if complete["complete"] else "CAMPAIGN_INCOMPLETE",
            "completeness": complete, "results": results}


def evaluate_completeness(cfg, digest):
    root = campaign_root(cfg, digest)
    missing_train = []
    for cohort, arm, seed in TRAIN_ORDER:
        name = f"train_{cohort}_{arm}_seed{seed}"
        ok, _why = train_receipt_ok(root / name, digest, cohort, arm, seed)
        if not ok:
            missing_train.append(name)
    missing_eval = []
    for cell in protocol.evaluation_cells(cfg, digest[:12]):
        name = Path(cell["run"]).name
        ok, _why = gate_ok(root / name, cell)
        if not ok:
            missing_eval.append(name)
    ledger = execution_control.campaign_hours(root, protocol.MIN_VALID_PER_CELL)
    return {"expected_training": len(TRAIN_ORDER),
            "expected_evaluation": protocol.CELL_COUNT,
            "missing_training": missing_train, "missing_evaluation": missing_eval,
            "complete": not missing_train and not missing_eval,
            "campaign_hours": round(ledger["total_hours"], 4),
            "cap_hours": cfg["budget"]["total_active_hours_cap"],
            "budget_compliant": ledger["total_hours"] < cfg["budget"]["total_active_hours_cap"],
            "note": "completeness of collection and budget compliance are two separate fields"}


def analyse(cfg, digest):
    """Per-cohort, per-seed equal-weight contrast, computed only from valid gates."""
    root = campaign_root(cfg, digest)
    rates = {}
    incomplete = []
    for cell in protocol.evaluation_cells(cfg, digest[:12]):
        run = ROOT / cell["run"]
        path = run / "gate.json"
        if not path.is_file():
            incomplete.append({"cell": cell["id"], "detail": "no gate.json"})
            continue
        gate = read_json(path)
        if gate.get("verdict") != "PASS":
            incomplete.append({"cell": cell["id"], "detail": f"verdict {gate.get('verdict')}"})
            continue
        rates[(cell["cohort"], cell["arm"], cell["optimizer_seed"], cell["condition"])] = {
            "valid": int(gate["valid"]), "successes": int(gate["successes"]),
            "rate": int(gate["successes"]) / int(gate["valid"]),
            "excluded_initial_successes": len(gate.get("excluded_reset_seeds") or [])}
    per_model = {}
    for cohort in protocol.COHORTS:
        for arm in protocol.ARMS:
            for seed in protocol.OPTIMIZER_SEEDS:
                shifted = [rates.get((cohort, arm, seed, c)) for c in protocol.SHIFTED_CONDITIONS]
                home = rates.get((cohort, arm, seed, "home"))
                if any(s is None for s in shifted) or home is None:
                    continue
                per_model[f"{cohort}_{arm}_{seed}"] = {
                    "G": sum(s["rate"] for s in shifted) / len(shifted),
                    "H": home["rate"],
                    "per_condition": {c: rates[(cohort, arm, seed, c)]["rate"]
                                      for c in protocol.CONDITIONS}}
    contrasts = {"cohorts": {}, "seeds": {}, "primary": {}}
    for cohort in protocol.COHORTS:
        ds, dh = [], []
        for seed in protocol.OPTIMIZER_SEEDS:
            key_t, key_c = f"{cohort}_EE_REL_{seed}", f"{cohort}_ABS_{seed}"
            if key_t in per_model and key_c in per_model:
                ds.append(100 * (per_model[key_t]["G"] - per_model[key_c]["G"]))
                dh.append(100 * (per_model[key_t]["H"] - per_model[key_c]["H"]))
        contrasts["cohorts"][cohort] = {
            "mean_dG_pp": sum(ds) / len(ds) if ds else None,
            "mean_dH_pp": sum(dh) / len(dh) if dh else None,
            "n_seed_pairs": len(ds), "per_seed_dG_pp": ds, "per_seed_dH_pp": dh}
    cohort_means = [v["mean_dG_pp"] for v in contrasts["cohorts"].values()
                    if v["mean_dG_pp"] is not None]
    cohort_homans = [v["mean_dH_pp"] for v in contrasts["cohorts"].values()
                     if v["mean_dH_pp"] is not None]
    primary_dg = sum(cohort_means) / len(cohort_means) if cohort_means else None
    primary_dh = sum(cohort_homans) / len(cohort_homans) if cohort_homans else None
    gate = cfg["gate"]
    per_cell_floor_ok = all(v["valid"] >= gate["min_common_valid_per_cell"] for v in rates.values())
    both_positive = (all(m["mean_dG_pp"] is not None and m["mean_dG_pp"] > 0
                         for m in contrasts["cohorts"].values()) if contrasts["cohorts"] else False)
    completeness = evaluate_completeness(cfg, digest)
    if not completeness["complete"]:
        verdict = "TECHNICALLY_INADMISSIBLE" if incomplete else "INCOMPLETE"
    elif (primary_dg is not None and primary_dg >= gate["mean_dG_min_pp"] and both_positive
            and primary_dh is not None and primary_dh >= gate["mean_dH_min_pp"]
            and per_cell_floor_ok):
        verdict = "POSITIVE_DEV_REPLICATION"
    elif primary_dg is not None and primary_dg > 0 and not per_cell_floor_ok:
        verdict = "TECHNICALLY_INADMISSIBLE"
    elif primary_dh is not None and primary_dh < 0:
        verdict = "OBSERVED_HOME_TRADEOFF"
    else:
        verdict = "CLOSE_REPLICATION_AT_THIS_VERSION"
    return {"schema": "l1-rc0-replication-analysis-v2", "protocol": protocol.PROTOCOL,
            "protocol_digest": digest, "computed_utc": now_utc(),
            "gate_definition": gate, "models_with_complete_condition_sets": sorted(per_model),
            "models_missing": sorted(set(
                f"{c}_{a}_{s}" for c in protocol.COHORTS for a in protocol.ARMS
                for s in protocol.OPTIMIZER_SEEDS) - set(per_model)),
            "cells_incomplete": incomplete, "rates": {
                "|".join(map(str, k)): v for k, v in sorted(rates.items())},
            "per_model": per_model, "contrasts": contrasts,
            "primary_mean_dG_pp": primary_dg, "primary_mean_dH_pp": primary_dh,
            "per_cell_common_valid_floor_met": per_cell_floor_ok,
            "cost": execution_control.campaign_hours(
                campaign_root(cfg, digest), protocol.MIN_VALID_PER_CELL),
            "completeness": completeness, "verdict": verdict,
            "interpretation_limits": [
                "two cohorts is the requested independent-data-queue structure; it is still a "
                "development replication, not a significance test",
                "a reduced eligible denominator in one condition keeps its own denominator",
                "missing or technically incomplete cells are never counted as failures"]}


def status(cfg=None, digest=None):
    out = {"measured_utc": now_utc(), "machine": machine_gate()}
    if cfg is not None:
        out["completeness"] = evaluate_completeness(cfg, digest)
        out["per_job"] = []
        root = campaign_root(cfg, digest)
        for cohort, arm, seed in TRAIN_ORDER:
            name = f"train_{cohort}_{arm}_seed{seed}"
            ok, why = train_receipt_ok(root / name, digest, cohort, arm, seed)
            out["per_job"].append({"job": name, "training_receipt_valid": ok, "detail": why or None})
        for cell in protocol.evaluation_cells(cfg, digest[:12]):
            name = Path(cell["run"]).name
            ok, why = gate_ok(root / name, cell)
            out["per_job"].append({"job": name, "gate_valid": ok, "detail": why or None})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--status", action="store_true")
    action.add_argument("--dispatch", action="store_true")
    action.add_argument("--train-only", action="store_true")
    action.add_argument("--evaluate-only", action="store_true")
    action.add_argument("--analyse", action="store_true")
    action.add_argument("--complete-only", action="store_true")
    # The detached child is re-invoked with the same action plus this marker, so it cannot be a
    # member of the mutually exclusive action group.
    parser.add_argument("--worker", action="store_true",
                        help="internal: this process is the detached worker")
    parser.add_argument("--freeze", default=None)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args(argv)
    if args.worker and args.detach:
        parser.error("--worker and --detach cannot combine")

    candidate = Path(args.freeze) if args.freeze else None
    if candidate is None:
        # The authorization marker names the protocol digest, so the marker - not a directory
        # listing order - decides which freeze a dispatch may load.
        wanted = None
        marker = ROOT / "reports" / "l1_model_master_20261001" \
            / "LAUNCH_AUTHORIZATION_RC0_REPLICATION_V2.json"
        if marker.is_file():
            wanted = read_json(marker).get("protocol_digest12")
        found = sorted((ROOT / "runs").glob("l1_rc0_replication_v2_*/FREEZE.json"))
        if wanted:
            found = [f for f in found if f.parent.name.endswith(wanted)]
        if not found:
            print(json.dumps({"status": "BLOCKED_NO_FREEZE", "wanted_digest12": wanted,
                              "detail": "no FREEZE.json matching the authorized protocol digest"}))
            return 2
        candidate = found[-1]
    cfg, digest = protocol.load_frozen(candidate)

    if args.detach and not args.worker:
        root = campaign_root(cfg, digest)
        root.mkdir(parents=True, exist_ok=True)
        log = root / "worker_out.txt"
        flags = 0x00000008 | 0x00000200 if os.name == "nt" else 0
        # Forward the very action that was requested; a detached worker must not quietly narrow
        # the job to training only.
        forwarded = ("--train-only" if args.train_only else
                     "--evaluate-only" if args.evaluate_only else "--dispatch")
        with open(log, "a", encoding="utf-8") as sink:
            proc = subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", forwarded,
                 "--freeze", str(candidate)],
                cwd=str(ROOT), stdout=sink, stderr=sink, creationflags=flags,
                close_fds=True)
        (root / "worker.json").write_text(json.dumps(
            {"pid": proc.pid, "started_utc": now_utc(), "protocol_digest": digest,
             "log": str(log)}, indent=2), encoding="utf-8")
        print(json.dumps({"status": "DISPATCHED_DETACHED", "pid": proc.pid, "log": str(log)}))
        return 0

    if args.status:
        print(json.dumps(status(cfg, digest), indent=2, sort_keys=True, default=str)[:6000])
        return 0
    if args.analyse:
        report = analyse(cfg, digest)
        out = campaign_root(cfg, digest) / "ANALYSIS.json"
        out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
                       encoding="utf-8")
        print(json.dumps({"verdict": report["verdict"],
                          "primary_mean_dG_pp": report["primary_mean_dG_pp"],
                          "primary_mean_dH_pp": report["primary_mean_dH_pp"],
                          "completeness": report["completeness"]["complete"],
                          "cells_incomplete": len(report["cells_incomplete"]),
                          "campaign_hours": report["cost"]["total_hours"]}, indent=2))
        return 0
    if args.complete_only:
        print(json.dumps(evaluate_completeness(cfg, digest), indent=2, default=str))
        return 0
    machine = machine_gate()
    if not machine["dispatchable"]:
        print(json.dumps({"status": "BLOCKED", "reasons": machine["reasons"]}, indent=2))
        return 6
    authorization = protocol.require_launch_authorization("full_pilot", cfg, digest)
    result = dispatch(cfg, digest,
                      do_training=not args.evaluate_only,
                      do_evaluation=not args.train_only)
    result["authorization"] = authorization
    result["machine_at_dispatch"] = machine
    campaign_root(cfg, digest).mkdir(parents=True, exist_ok=True)
    (campaign_root(cfg, digest) / "dispatch_result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "halted_at": result.get("halted_at"),
                      "reasons": result.get("reasons"),
                      "jobs_recorded": len(result.get("results", []))}, indent=2))
    return 0 if result["status"] == "CAMPAIGN_COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
