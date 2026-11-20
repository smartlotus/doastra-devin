"""Serial dispatcher and independent analyser for L1_CHUNK_VALIDITY_PILOT_V2 (S3 / M01).

One job at a time on one GPU.  A campaign is COMPLETE only when every expected training receipt and
every expected evaluation gate exists and passes its own identity checks - never because a loop
finished.  A PAUSED or budget-exhausted child stops the queue; a technical failure stops the dependent
nodes; neither is ever reported as a policy result; nothing is deleted to make room.

The analyser is independent of the trainer: it reads only the receipts and gates on disk, and it can
reach the honest terminal state ``METHOD_NOT_ADMITTED`` (insufficient pairing material, unexplainable
control state, uncertifiable budget) as well as ``CLOSE_METHOD_AT_THIS_VERSION``.  A negative or an
unadmitted state is a permitted outcome, not an error to engineer around.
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
from research.generalization import m01_method_pilot_v1 as protocol  # noqa: E402

TRAIN_ORDER = [(arm, seed) for arm in protocol.ARMS for seed in protocol.OPTIMIZER_SEEDS]
MIN_FREE_BYTES_AT_DISPATCH = protocol.MIN_FREE_DISK_BYTES
CHILD_TIMEOUT_SECONDS = 3 * 60 * 60


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def machine_gate():
    """Re-measure at dispatch time.  A frozen estimate is never treated as current availability."""
    ownership = execution_control.gpu_ownership()
    free = shutil.disk_usage(str(ROOT)).free
    stop = (ROOT / "STOP").exists()
    reasons = []
    if stop:
        reasons.append("project-root STOP present; the chain aborts before every child")
    if ownership["busy"]:
        reasons.append(f"GPU not exclusive: {ownership['state']} "
                       f"{ownership.get('foreign_pids') or ownership.get('reason')}")
    if free < MIN_FREE_BYTES_AT_DISPATCH:
        reasons.append(f"free disk {free / 1e9:.2f} GB below the "
                       f"{MIN_FREE_BYTES_AT_DISPATCH / 1e9:.0f} GB reservation floor; historical "
                       "evidence is not deleted to make room")
    return {"dispatchable": not reasons, "reasons": reasons, "gpu": ownership,
            "free_bytes": free, "stop_present": stop, "measured_utc": now_utc()}


def campaign_root(cfg, digest):
    return ROOT / protocol.RUN_ROOT_TEMPLATE.format(digest12=digest[:12])


def train_receipt_ok(run, digest, arm, seed):
    path = Path(run) / "m01_receipt.json"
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
    if (record.get("arm"), record.get("optimizer_seed")) != (arm, seed):
        problems.append("receipt identity differs from the requested job")
    identity = record.get("method_identity") or {}
    if identity.get("posterior_branch_used"):
        problems.append("the receipt records the posterior branch: this is the RC1 defect, and it "
                        "invalidates the deployment-branch claim")
    if not identity.get("installed_act_verified"):
        problems.append("the receipt does not record a verified installed ACT build")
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
    if gate.get("cell") != cell["id"]:
        problems.append("gate cell identity differs from the frozen cell")
    if gate.get("arm") != cell["arm"] or gate.get("optimizer_seed") != cell["optimizer_seed"]:
        problems.append("gate arm/seed identity differs from the frozen cell")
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


def dispatch(cfg, digest, authorization, *, do_training=True, do_evaluation=True):
    root = campaign_root(cfg, digest)
    log = root / "dispatch_log.txt"
    root.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    marker = str(ROOT / cfg["authorization_reference"]["marker"])
    results = []

    def stall(prefix, item):
        """Re-measure the machine before EVERY child; a STOP appearing mid-campaign stops it."""
        gate = machine_gate()
        if gate["dispatchable"]:
            return None
        entry = {"phase": prefix, "job": item, "status": "BLOCKED", "reasons": gate["reasons"],
                 "recorded_utc": now_utc()}
        results.append(entry)
        with log.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    if do_training:
        for arm, seed in TRAIN_ORDER:
            run = root / f"train_{arm}_seed{seed}"
            ok, why = train_receipt_ok(run, digest, arm, seed)
            if ok:
                results.append({"phase": "training", "job": run.name, "status": "COMPLETE",
                                "skipped": "receipt already valid"})
                continue
            blocked = stall("training", run.name)
            if blocked:
                return {"status": blocked["status"], "reasons": blocked["reasons"],
                        "results": results}
            code = child([py, "-B", str(ROOT / "scripts" / "l1_m01_method_pilot_v1_train.py"),
                          "--freeze", str(root / "FREEZE.json"), "--authorization", marker,
                          "--arm", arm, "--seed", str(seed)], log)
            ok, why = train_receipt_ok(run, digest, arm, seed)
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
        for cell in protocol.evaluation_cells(cfg, digest[:12]):
            run = ROOT / cell["run"]
            ok, why = gate_ok(run, cell)
            if ok:
                results.append({"phase": "evaluation", "job": run.name, "status": "COMPLETE",
                                "skipped": "gate already valid"})
                continue
            train_dir = root / f"train_{cell['arm']}_seed{cell['optimizer_seed']}"
            if not train_dir.is_dir():
                results.append({"phase": "evaluation", "job": run.name, "status": "BLOCKED",
                                "detail": "its model has no training run"})
                continue
            blocked = stall("evaluation", run.name)
            if blocked:
                return {"status": blocked["status"], "reasons": blocked["reasons"],
                        "results": results}
            code = child([py, "-B", str(ROOT / "scripts" / "l1_m01_method_pilot_v1_eval.py"),
                          "--freeze", str(root / "FREEZE.json"), "--authorization", marker,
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
            "completeness": complete, "results": results,
            "authorization": authorization["action"]}


def evaluate_completeness(cfg, digest):
    root = campaign_root(cfg, digest)
    missing_train = [f"train_{arm}_seed{seed}" for arm, seed in TRAIN_ORDER
                     if not train_receipt_ok(root / f"train_{arm}_seed{seed}", digest, arm, seed)[0]]
    missing_eval = [Path(cell["run"]).name for cell in protocol.evaluation_cells(cfg, digest[:12])
                    if not gate_ok(root / Path(cell["run"]).name, cell)[0]]
    ledger = execution_control.campaign_hours(root, protocol.MIN_VALID_PER_CELL)
    return {"expected_training": len(TRAIN_ORDER), "expected_evaluation": protocol.CELL_COUNT,
            "missing_training": missing_train, "missing_evaluation": missing_eval,
            "complete": not missing_train and not missing_eval,
            "campaign_hours": round(ledger["total_hours"], 4),
            "cap_hours": cfg["budget"]["total_active_hours_cap"],
            "budget_compliant": ledger["total_hours"] < cfg["budget"]["total_active_hours_cap"],
            "note": "completeness of collection and budget compliance are two separate fields, and "
                    "neither is a scientific result"}


def per_model_rates(cfg, digest):
    """Rate per (arm, seed, condition) from valid gates only, with the categories kept apart."""
    rates, incomplete = {}, []
    for cell in protocol.evaluation_cells(cfg, digest[:12]):
        path = ROOT / cell["run"] / "gate.json"
        if not path.is_file():
            incomplete.append({"cell": cell["id"], "category": "NOT_STARTED_OR_MISSING",
                               "detail": "no gate.json"})
            continue
        gate = read_json(path)
        if gate.get("verdict") != "PASS":
            incomplete.append({"cell": cell["id"], "category": "TECHNICAL_FAILURE_WITHOUT_VALID_"
                               "OUTCOME", "detail": f"verdict {gate.get('verdict')}"})
            continue
        valid = int(gate["valid"])
        if valid < cfg["gate"]["min_common_valid_per_cell"]:
            incomplete.append({"cell": cell["id"], "category": "INCOMPLETE_BUDGET_OR_PAUSE",
                               "detail": f"valid {valid} below the frozen floor "
                                         f"{cfg['gate']['min_common_valid_per_cell']}"})
            continue
        rates[(cell["arm"], cell["optimizer_seed"], cell["condition"])] = {
            "valid": valid, "successes": int(gate["successes"]),
            "rate": int(gate["successes"]) / valid,
            "excluded_initial_successes": len(gate.get("excluded_reset_seeds") or [])}
    return rates, incomplete


def analyse(cfg, digest):
    """Equal-weight paired contrast of the treatment against BOTH controls, from gates on disk."""
    rates, incomplete = per_model_rates(cfg, digest)
    per_model = {}
    for arm in protocol.ARMS:
        for seed in protocol.OPTIMIZER_SEEDS:
            shifted = [rates.get((arm, seed, c)) for c in protocol.SHIFTED_CONDITIONS]
            home = rates.get((arm, seed, "home"))
            if any(s is None for s in shifted) or home is None:
                continue
            per_model[f"{arm}_{seed}"] = {
                "G": sum(s["rate"] for s in shifted) / len(shifted), "H": home["rate"],
                "per_condition": {c: rates[(arm, seed, c)]["rate"] for c in protocol.CONDITIONS}}
    contrasts = {"vs_each_control": {}, "per_seed": {}}
    for control in cfg["gate"]["control_arms"]:
        per_seed = []
        for seed in protocol.OPTIMIZER_SEEDS:
            treat, ctrl = per_model.get(f"VALIDITY_WEIGHTED_{seed}"), per_model.get(f"{control}_{seed}")
            if treat is None or ctrl is None:
                continue
            per_seed.append({"seed": seed,
                             "dG_pp": 100 * (treat["G"] - ctrl["G"]),
                             "dH_pp": 100 * (treat["H"] - ctrl["H"])})
        contrasts["vs_each_control"][control] = {
            "per_seed": per_seed,
            "mean_dG_pp": (sum(p["dG_pp"] for p in per_seed) / len(per_seed)) if per_seed else None,
            "mean_dH_pp": (sum(p["dH_pp"] for p in per_seed) / len(per_seed)) if per_seed else None,
            "all_seed_dG_positive": bool(per_seed) and all(p["dG_pp"] > 0 for p in per_seed)}
    completeness = evaluate_completeness(cfg, digest)
    gate = cfg["gate"]
    floors_ok = all(v["valid"] >= gate["min_common_valid_per_cell"] for v in rates.values())
    checks = []
    for control, values in contrasts["vs_each_control"].items():
        checks.append({
            "control": control,
            "mean_dG_at_least_5pp": (values["mean_dG_pp"] is not None
                                     and values["mean_dG_pp"] >= gate
                                     ["mean_dG_min_pp_vs_each_control"]),
            "every_seed_dG_positive": values["all_seed_dG_positive"],
            "mean_dH_non_negative": (values["mean_dH_pp"] is not None
                                     and values["mean_dH_pp"] >= gate["mean_dH_min_pp_vs_each_control"])})
    all_pass = bool(checks) and all(c["mean_dG_at_least_5pp"] and c["every_seed_dG_positive"]
                                    and c["mean_dH_non_negative"] for c in checks)
    material = cfg.get("_bound_pair_material") or {}
    if material.get("verdict") != "SUFFICIENT":
        verdict = protocol.METHOD_NOT_ADMITTED
    elif not completeness["complete"]:
        verdict = "TECHNICALLY_INADMISSIBLE" if incomplete else "CAMPAIGN_INCOMPLETE"
    elif all_pass and floors_ok:
        verdict = "POSITIVE_DEV_SIGNAL"
    else:
        homes = [v["mean_dH_pp"] for v in contrasts["vs_each_control"].values()
                 if v["mean_dH_pp"] is not None]
        verdict = ("OBSERVED_HOME_TRADEOFF" if any(h < 0 for h in homes)
                   else "CLOSE_METHOD_AT_THIS_VERSION")
    return {"schema": "l1-m01-method-pilot-analysis-v1", "protocol": protocol.PROTOCOL,
            "protocol_digest": digest, "computed_utc": now_utc(), "gate_definition": gate,
            "pair_material": material,
            "models_with_complete_condition_sets": sorted(per_model),
            "models_missing": sorted({f"{a}_{s}" for a, s in TRAIN_ORDER} - set(per_model)),
            "cells_not_counted": incomplete,
            "rates": {"|".join(map(str, k)): v for k, v in sorted(rates.items())},
            "per_model": per_model, "contrasts": contrasts, "gate_checks": checks,
            "verdict": verdict,
            "cost": execution_control.campaign_hours(campaign_root(cfg, digest),
                                                     gate["min_common_valid_per_cell"]),
            "extra_forward_cost": extra_forward_cost(cfg, digest),
            "completeness": completeness,
            "interpretation_limits": [
                "one cohort is one independent data queue; two optimizer seeds are repeated fits, "
                "not replications, and 50 resets inside a cell are not independent units",
                "passing this gate licenses a development signal only, never a method confirmation; "
                "plan 03 section 14 keeps M02/M03 separate",
                "missing, technically failed and budget-partial cells stay in their own category and "
                "are never counted as policy failures",
                "PAIRED_BC is not the historical plain BC arm: it is the same paired cohort with "
                "lambda=0, and the historical BC numbers are a reference only",
                "the arms share a batch schedule but not FLOPs: the consistency arms run one extra "
                "differentiable forward per micro-batch, recorded above"]}


def extra_forward_cost(cfg, digest):
    """Measure the regulariser's extra cost from prefix receipts, or say UNKNOWN.

    Never asserted from a plan: the two prefixes at the same seed and the same 100-update schedule
    differ only by the regulariser, so their elapsed difference is the measured marginal cost.
    """
    root = campaign_root(cfg, digest)
    readings = {}
    for arm, seed in TRAIN_ORDER:
        path = root / f"train_{arm}_seed{seed}" / "m01_receipt.json"
        if not path.is_file():
            continue
        record = read_json(path)
        if not record.get("prefix_only"):
            continue
        elapsed = (record.get("trainer_result") or {}).get("elapsed")
        if isinstance(elapsed, (int, float)):
            readings[f"{arm}_{seed}"] = float(elapsed)
    deltas = []
    for seed in protocol.OPTIMIZER_SEEDS:
        base = readings.get(f"PAIRED_BC_{seed}")
        for arm in ("UNIFORM_CONSISTENCY", "VALIDITY_WEIGHTED"):
            got = readings.get(f"{arm}_{seed}")
            if base is not None and got is not None:
                deltas.append({"seed": seed, "arm": arm,
                               "seconds_per_100_updates": got - base})
    if not deltas:
        return {"status": "UNKNOWN",
                "reason": "no matched pair of charged 100-update prefix receipts exists yet, so the "
                          "extra deployment-branch forward has no measured cost; the cap stays "
                          "uncertified until one does",
                "readings": readings}
    return {"status": "MEASURED", "per_arm_per_seed": deltas,
            "unit": "wall seconds for 100 updates at the same seed, same schedule, same batch",
            "limit": "a 100-update prefix is not linearly extrapolable to 5000 updates; the full-job "
                     "receipt is the number to quote once the campaign has run"}


def report_markdown(analysis, cfg, digest):
    g = analysis["gate_definition"]
    lines = [f"# S3 M01 method-pilot analysis - {protocol.PROTOCOL}",
             f"digest `{digest[:12]}` | computed {analysis['computed_utc']}", "",
             f"**verdict: `{analysis['verdict']}`**", ""]
    if analysis["verdict"] == protocol.METHOD_NOT_ADMITTED:
        lines += [f"- paired-material verdict: `{(analysis['pair_material'] or {}).get('verdict')}`",
                  f"- failures: {json.dumps((analysis['pair_material'] or {}).get('failures'))}",
                  "", "The pilot did not test the mechanism, because the material to test it on was "
                      "never admissible.  This is a legal terminal state (chain contract, plan 03 "
                      "section 14), not a negative result about the regulariser.", ""]
    for control, values in sorted(analysis["contrasts"]["vs_each_control"].items()):
        lines.append(f"- VALIDITY_WEIGHTED vs {control}: mean dG "
                     f"{None if values['mean_dG_pp'] is None else round(values['mean_dG_pp'], 3)} pp "
                     f"(gate >= {g['mean_dG_min_pp_vs_each_control']}), mean dH "
                     f"{None if values['mean_dH_pp'] is None else round(values['mean_dH_pp'], 3)} pp "
                     f"(gate >= {g['mean_dH_min_pp_vs_each_control']}), every-seed dG positive "
                     f"{values['all_seed_dG_positive']}, per-seed "
                     f"{[round(p['dG_pp'], 2) for p in values['per_seed']]}")
    lines += ["", f"- models with complete condition sets: "
                  f"{len(analysis['models_with_complete_condition_sets'])} of "
                  f"{protocol.MODEL_COUNT}",
              f"- cells not counted: {len(analysis['cells_not_counted'])}",
              f"- campaign active hours: {round(analysis['cost']['total_hours'], 3)} of "
              f"{cfg['budget']['total_active_hours_cap']} cap",
              f"- extra-forward cost: {analysis['extra_forward_cost']['status']}", "", "## limits", ""]
    lines += [f"- {item}" for item in analysis["interpretation_limits"]]
    return "\n".join(lines) + "\n"


def status(cfg=None, digest=None):
    out = {"measured_utc": now_utc(), "machine": machine_gate(),
           "s1_campaign_roots": sorted(p.parent.name
                                       for p in (ROOT / "runs").glob(
                                           "l1_rc0_replication_v2_*/FREEZE.json"))}
    if cfg is not None and digest is not None:
        out["completeness"] = evaluate_completeness(cfg, digest)
        out["admission"] = {k: v for k, v in protocol.admission(cfg).items()
                            if k in ("verdict", "blockers")}
        root = campaign_root(cfg, digest)
        per_job = []
        for arm, seed in TRAIN_ORDER:
            ok, why = train_receipt_ok(root / f"train_{arm}_seed{seed}", digest, arm, seed)
            per_job.append({"job": f"train_{arm}_seed{seed}", "training_receipt_valid": ok,
                            "detail": why or None})
        for cell in protocol.evaluation_cells(cfg, digest[:12]):
            ok, why = gate_ok(root / Path(cell["run"]).name, cell)
            per_job.append({"job": Path(cell["run"]).name, "gate_valid": ok, "detail": why or None})
        out["per_job"] = per_job
    return out


def resolve_freeze(args):
    """The authorization marker names the digest; directory listing order never decides a freeze."""
    if args.freeze:
        return Path(args.freeze)
    wanted = None
    marker = ROOT / protocol.AUTH_MARKER
    if marker.is_file():
        wanted = read_json(marker).get("protocol_digest12")
    found = sorted((ROOT / "runs").glob("l1_m01_method_pilot_*/FREEZE.json"))
    if wanted:
        found = [f for f in found if f.parent.name.endswith(wanted)]
    if not found:
        return None
    return found[-1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--status", action="store_true")
    action.add_argument("--dispatch", action="store_true")
    action.add_argument("--train-only", action="store_true")
    action.add_argument("--evaluate-only", action="store_true")
    action.add_argument("--analyse", action="store_true")
    action.add_argument("--complete-only", action="store_true")
    action.add_argument("--admission", action="store_true",
                        help="print the admission verdict; dispatches nothing")
    action.add_argument("--m00-check", action="store_true",
                        help="write the M00 licensing record the chain gates paid collection on; "
                             "reads the difference review, dispatches nothing")
    action.add_argument("--bind", action="store_true",
                        help="turn a collected paired cohort into the bundle and pair table the "
                             "freeze requires; writes files, launches nothing")
    action.add_argument("--make-freeze", action="store_true",
                        help="freeze the protocol from bound material; refuses while material or the "
                             "difference review is short")
    parser.add_argument("--cohort-root", default=None,
                        help="collected cohort run root for --bind / --make-freeze")
    # The detached child is re-invoked with the same action plus this marker, so it cannot live in
    # the mutually exclusive group.
    parser.add_argument("--worker", action="store_true", help="internal: this process is the worker")
    parser.add_argument("--freeze", default=None)
    parser.add_argument("--authorization", default=None,
                        help="path to THIS protocol's launch marker; required for any dispatch")
    parser.add_argument("--detach", action="store_true")
    if argv is None and len(sys.argv) == 1:
        parser.print_help()
        return 2
    args = parser.parse_args(argv)
    if args.worker and args.detach:
        parser.error("--worker and --detach cannot combine")

    dispatch_requested = (args.dispatch or args.train_only or args.evaluate_only
                          or args.detach)
    if dispatch_requested and not args.authorization:
        print(json.dumps({"status": "BLOCKED_NO_AUTHORIZATION",
                          "detail": "every dispatch needs --authorization bound to this protocol's "
                                    "marker; a plan, config or manifest is never an instruction"}))
        return 6

    if args.admission:
        report = protocol.admission()
        # The chain's campaign step gates on the written record, so this entry point has to persist
        # what it prints.  Only the protocol module's own main used to write it, which meant that
        # after bind and freeze the file could still carry the pre-material METHOD_NOT_ADMITTED and
        # silently cancel a pilot the new evidence justified.
        out = ROOT / protocol.ADMISSION_DIR
        out.mkdir(parents=True, exist_ok=True)
        (out / "M01_ADMISSION.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        print(json.dumps({"verdict": report["verdict"], "blockers": report["blockers"],
                          "written": str((out / "M01_ADMISSION.json").relative_to(ROOT))
                                                 .replace("\\", "/"),
                          "difference_review": report["difference_review"]["verdict"],
                          "pair_material": report["pair_material"]["verdict"]}, indent=2,
                         default=str))
        return 0

    if args.m00_check:
        # Paid collection is gated on M00's licensing question alone, not on the full admission:
        # admission also demands a pair table, and a pair table cannot exist before the collection
        # it would gate.  A review that classifies the candidate as baseline ends it here, before
        # any GPU hour is spent, rather than after.
        review = protocol.difference_review_state()
        addendum = ROOT / "reports/l1_m00_admission_20261001/CONDITION1_READING_ADDENDUM.md"
        licensed = bool(review.get("distinct"))
        record = {"schema": "l1-m00-licensing-v1", "written_utc": now_utc(),
                  "protocol": protocol.PROTOCOL, "difference_review": review,
                  "condition1_addendum_present": addendum.is_file(),
                  "condition1_addendum": str(addendum.relative_to(ROOT)).replace("\\", "/"),
                  "licenses_paired_collection": licensed,
                  "rule": "plan 03 section 14 M00: a difference review that classifies the candidate "
                          "as baseline or replication ends the candidate; that check is the only one "
                          "answerable before material exists, so it is the only one gating collection",
                  "consequence": review.get("consequence") or (
                      "collection is licensed; the remaining admission inputs (pair material, "
                      "certified budget, S2 terminal) are still checked before the campaign")}
        out = ROOT / "reports/l1_m00_admission_20261001/M00_LICENSING.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n",
                       encoding="utf-8")
        print(json.dumps({"licenses_paired_collection": licensed,
                          "review_verdict": review.get("verdict"),
                          "review_present": review.get("present"),
                          "written": str(out.relative_to(ROOT)).replace("\\", "/")}, indent=2,
                         default=str))
        return 0

    if args.bind or args.make_freeze:
        from research.generalization import m01_paired_bind_v1 as binder
        bound = binder.bind(run_root=args.cohort_root)
        if bound["status"] not in ("BOUND", "DRY_RUN"):
            print(json.dumps({"status": "BLOCKED_MATERIAL", "cohort_status": bound["status"],
                              "problems": bound["problems"], "support": bound.get("support")},
                             indent=2, default=str))
            return 3
        if args.make_freeze:
            frozen_cfg = binder.bind_into_config(protocol.build_config(), bound)
            try:
                payload = protocol.freeze(cfg=frozen_cfg)
            except ValueError as exc:
                print(json.dumps({"status": "FREEZE_REFUSED", "detail": str(exc),
                                  "pair_material_verdict": bound.get("material_verdict")},
                                 indent=2, default=str))
                return 6
            pointer = ROOT / "reports/l1_m00_admission_20261001/FREEZE_POINTER.json"
            pointer.parent.mkdir(parents=True, exist_ok=True)
            pointer.write_text(json.dumps({
                "schema": "l1-m01-freeze-pointer-v1", "frozen_utc": now_utc(),
                "protocol": protocol.PROTOCOL, "protocol_digest": payload["protocol_digest"],
                "digest12": payload["digest12"],
                "run_root": str(protocol.canonical_run_root(payload["protocol_digest"])),
                "marker_required": frozen_cfg["authorization_reference"]["marker"],
                "pair_material_verdict": bound.get("material_verdict"),
                "note": "the ticket for S3 can only be minted from this digest: build_config() "
                        "carries created_at_utc, so any pre-freeze digest is unrepeatable"},
                indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(json.dumps({"status": "FROZEN", "digest12": payload["digest12"],
                              "run_root": str(protocol.canonical_run_root(
                                  payload["protocol_digest"]).relative_to(ROOT)),
                              "marker_required": frozen_cfg["authorization_reference"]["marker"],
                              "pointer": str(pointer.relative_to(ROOT)),
                              "checks": sorted(payload["checks"])}, indent=2, default=str))
            return 0
        print(json.dumps({key: value for key, value in bound.items() if key != "train_ids"},
                         indent=2, default=str))
        return 0

    candidate = resolve_freeze(args)
    if candidate is None:
        print(json.dumps({"status": "BLOCKED_NO_FREEZE",
                          "detail": "no FREEZE.json for this protocol; the pilot is not admissible, "
                                    "run --admission and read the blockers"}))
        return 6
    try:
        cfg, digest = protocol.load_frozen(candidate)
    except ValueError as exc:
        print(json.dumps({"status": "BLOCKED_IDENTITY", "detail": str(exc)}))
        return 6
    root = campaign_root(cfg, digest)

    if args.status:
        print(json.dumps(status(cfg, digest), indent=2, sort_keys=True, default=str)[:8000])
        return 0
    if args.analyse:
        report = analyse(cfg, digest)
        root.mkdir(parents=True, exist_ok=True)
        (root / "ANALYSIS.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        (root / "ANALYSIS_REPORT.md").write_text(report_markdown(report, cfg, digest),
                                                 encoding="utf-8")
        # the campaign root is named by a digest the chain cannot predict, so mirror the verdict to
        # a stable path the chain step table can gate on
        stable = ROOT / "reports/l1_m00_admission_20261001/S3_DECISION.json"
        stable.parent.mkdir(parents=True, exist_ok=True)
        stable.write_text(json.dumps({"schema": "l1-m01-s3-decision-mirror-v1",
                                      "written_utc": now_utc(), "protocol": protocol.PROTOCOL,
                                      "protocol_digest": digest, "digest12": digest[:12],
                                      "run_root": str(root.relative_to(ROOT)),
                                      "verdict": report["verdict"],
                                      "gate_checks": report["gate_checks"],
                                      "pair_material": report.get("pair_material"),
                                      "cost": report["cost"]},
                                     indent=2, sort_keys=True, default=str) + "\n",
                          encoding="utf-8")
        print(json.dumps({"verdict": report["verdict"],
                          "gate_checks": report["gate_checks"],
                          "completeness": report["completeness"]["complete"],
                          "cells_not_counted": len(report["cells_not_counted"]),
                          "campaign_hours": round(report["cost"]["total_hours"], 3),
                          "extra_forward_cost": report["extra_forward_cost"]["status"]},
                         indent=2, default=str))
        return 0
    if args.complete_only:
        print(json.dumps(evaluate_completeness(cfg, digest), indent=2, default=str))
        return 0

    marker = Path(args.authorization).resolve()
    bound = (ROOT / cfg["authorization_reference"]["marker"]).resolve()
    if marker != bound:
        print(json.dumps({"status": "BLOCKED_AUTHORIZATION",
                          "detail": f"{marker} is not this protocol's bound marker {bound}"}))
        return 6
    machine = machine_gate()
    if not machine["dispatchable"]:
        print(json.dumps({"status": "BLOCKED", "reasons": machine["reasons"]}, indent=2))
        return 6
    authorization = protocol.require_launch_authorization("full_pilot", cfg, digest)

    if args.detach and not args.worker:
        root.mkdir(parents=True, exist_ok=True)
        log = root / "worker_out.txt"
        flags = 0x00000008 | 0x00000200 if os.name == "nt" else 0
        forwarded = ("--train-only" if args.train_only else
                     "--evaluate-only" if args.evaluate_only else "--dispatch")
        with open(log, "a", encoding="utf-8") as sink:
            proc = subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", forwarded,
                 "--freeze", str(candidate), "--authorization", str(marker)],
                cwd=str(ROOT), stdout=sink, stderr=sink, creationflags=flags, close_fds=True)
        (root / "worker.json").write_text(json.dumps(
            {"pid": proc.pid, "started_utc": now_utc(), "protocol_digest": digest,
             "log": str(log)}, indent=2), encoding="utf-8")
        print(json.dumps({"status": "DISPATCHED_DETACHED", "pid": proc.pid, "log": str(log)}))
        return 0

    result = dispatch(cfg, digest, authorization,
                      do_training=not args.evaluate_only, do_evaluation=not args.train_only)
    result["authorization"] = authorization
    result["machine_at_dispatch"] = machine
    root.mkdir(parents=True, exist_ok=True)
    (root / "dispatch_result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "halted_at": result.get("halted_at"),
                      "reasons": result.get("reasons"),
                      "jobs_recorded": len(result.get("results", []))}, indent=2))
    return 0 if result["status"] == "CAMPAIGN_COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
