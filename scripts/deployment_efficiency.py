"""Deployment-efficiency control CLI (G02).

Read-only commands (never dispatch anything):
    inspect-models     verify a model catalog's internal hash/identity consistency
    validate-protocol  validate a protocol document and print its digest
    status             report a run directory's receipts, budget and STOP state
    analyse            aggregate a run directory into an analysis document

Dispatch commands (require a structured authorization bound to the protocol
digest, a clean source closure, a positive budget cap, and no STOP file):
    benchmark-latency     batch=1 full-chunk latency benchmark
    evaluate-fixed-models fixed-model closed-loop quality plan

With no arguments this prints help. Mock/CPU paths exist for offline rehearsal
only and are permanently marked as such in their receipts; they can never be
presented as real GPU measurements.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import analysis, execution  # noqa: E402
from research.deployment_efficiency import (  # noqa: E402
    fixed_policy_eval,
    latency_benchmark,
    protocol as protocol_mod,
)

READ_ONLY_ACTIONS = ("inspect-models", "validate-protocol", "status", "analyse")
DISPATCH_ACTIONS = ("benchmark-latency", "evaluate-fixed-models")


def load_catalog(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if doc.get("schema") not in ("deployment-model-catalog-v1",
                                 "deployment-model-catalog-v2"):
        raise SystemExit(f"unexpected catalog schema {doc.get('schema')!r}")
    return doc


def catalog_entry_for(catalog, model_id):
    for entry in catalog["entries"]:
        if entry["model_id"] == model_id:
            return entry
    return None


def merged_model_record(protocol_model, catalog):
    """Merge the protocol's model contract with the catalog's path/byte facts."""
    entry = catalog_entry_for(catalog, protocol_model["model_id"]) if catalog else None
    record = dict(protocol_model)
    if entry:
        record["weights_path"] = entry["weights_path"]
        record["inference_weights_bytes"] = entry.get("inference_weights_bytes")
        if entry.get("weights_sha256") and record.get("weights_sha256") and \
                entry["weights_sha256"] != record["weights_sha256"]:
            raise SystemExit(
                f"model {protocol_model['model_id']}: protocol binds weights_sha256 "
                f"{record['weights_sha256'][:12]} but the catalog recorded "
                f"{entry['weights_sha256'][:12]} - refusing to run against drifted identity")
    return record


def check_dispatch_preconditions(protocol_doc, authorization_path, action, run_root):
    digest = protocol_mod.protocol_digest(protocol_doc)
    if not Path(authorization_path).is_file():
        raise PermissionError(f"authorization file missing: {authorization_path}")
    auth = execution.read_json(authorization_path)
    cap_seconds = execution.check_authorization(auth, action=action,
                                                protocol_digest=digest,
                                                run_root=run_root)
    drifted = protocol_mod.check_source_closure(protocol_doc["source_closure"])
    if drifted:
        raise SystemExit(f"source closure drift; refusing to dispatch: {drifted}")
    return cap_seconds


# ---------------------------------------------------------------- read-only

def cmd_inspect_models(args):
    catalog = load_catalog(args.catalog)
    problems = []
    for entry in catalog["entries"]:
        if not entry.get("exists"):
            problems.append(f"{entry['model_id']}: weights path missing")
        if entry.get("drift") is not None and not entry.get("drift_free", True):
            problems.append(f"{entry['model_id']}: drift: {entry['drift']}")
        if entry.get("weights_sha256") is None:
            problems.append(f"{entry['model_id']}: no weights_sha256 recorded")
        if entry.get("loadable") is False and not entry.get("blocked_reason"):
            problems.append(f"{entry['model_id']}: not loadable but no blocked_reason")
    comparable = [e["model_id"] for e in catalog["entries"] if e.get("comparable")]
    print(json.dumps({
        "catalog": str(args.catalog),
        "status": catalog.get("status", "unversioned"),
        "entries": len(catalog["entries"]),
        "comparable": comparable,
        "problems": problems,
    }, indent=2, ensure_ascii=False))
    return 1 if problems or catalog.get("status") == "ASSET_DRIFTED" else 0


def cmd_validate_protocol(args):
    doc = protocol_mod.load_protocol(args.protocol)
    print(json.dumps({
        "protocol": str(args.protocol),
        "protocol_id": doc["protocol_id"],
        "protocol_version": doc["protocol_version"],
        "digest": protocol_mod.protocol_digest(doc),
        "models": [m["model_id"] for m in doc["models"]],
        "episodes_total": doc["quality_plan"]["episodes_total"],
        "prefix_licensed": doc["budget"]["prefix_licensed"],
    }, indent=2, ensure_ascii=False))
    return 0


def cmd_status(args):
    run = Path(args.run)
    receipts_dir = run / "receipts"
    valid, corrupted = analysis.collect_receipts(run)
    info = {
        "run": str(run),
        "exists": run.is_dir(),
        "receipts_valid": len(valid),
        "receipts_corrupted": corrupted,
        "budget_spent_seconds": analysis.read_budget_spent(run),
        "stop_present": (run / "STOP").exists(),
    }
    if args.protocol:
        doc = protocol_mod.load_protocol(args.protocol)
        units = fixed_policy_eval.build_quality_plan(doc, None)
        info["run_status"] = execution.run_status(run, [u["unit_id"] for u in units])
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def cmd_analyse(args):
    doc = protocol_mod.load_protocol(args.protocol)
    units = fixed_policy_eval.build_quality_plan(doc, None)
    report = analysis.build_analysis(args.run, doc,
                                     expected_unit_ids=[u["unit_id"] for u in units])
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.write:
        target = Path(args.run) / "ANALYSIS.json"
        target.write_text(rendered + "\n", encoding="utf-8")
        print(f"written: {target}")
    print(rendered)
    return 0


# ----------------------------------------------------------------- dispatch

def cmd_benchmark_latency(args):
    doc = protocol_mod.load_protocol(args.protocol)
    cap_seconds = check_dispatch_preconditions(doc, args.authorization,
                                               "benchmark-latency", args.run)
    catalog = load_catalog(args.catalog) if args.catalog else None
    clock = (latency_benchmark.FakeClock(step=0.0)
             if args.device == "mock" else time.perf_counter)
    device = (latency_benchmark.MockDevice(clock=clock)
              if args.device == "mock" else latency_benchmark.TorchCudaDevice(clock))
    budget = execution.Budget(args.run, cap_seconds)
    latency_plan = doc["latency_plan"]
    observation_ids = [f"registered_obs_{i:04d}"
                       for i in range(latency_plan["measurements_per_round"])]
    committed = []
    for model in doc["models"]:
        if budget.exhausted():
            break
        record = merged_model_record(model, catalog)
        real_start = time.perf_counter()
        summary = latency_benchmark.run_latency_benchmark(
            record, device, clock,
            rounds=latency_plan["rounds"],
            warmups_per_round=latency_plan["warmups_per_round"],
            measurements_per_round=latency_plan["measurements_per_round"],
            observation_ids=observation_ids)
        summary["device"] = args.device
        summary["clock"] = "fake" if args.device == "mock" else "perf_counter"
        execution.commit_receipt(
            args.run, execution.unit_id(doc["protocol_id"], "latency",
                                        model["model_id"]),
            {"kind": "latency", "model_id": model["model_id"],
             "protocol_id": doc["protocol_id"], "summary": summary})
        budget.charge(f"latency:{model['model_id']}", time.perf_counter() - real_start)
        committed.append(model["model_id"])
    print(json.dumps({"action": "benchmark-latency", "device": args.device,
                      "committed": committed,
                      "budget_spent_seconds": analysis.read_budget_spent(args.run),
                      "note": "mock receipts are rehearsal-only; real measurements "
                              "require --device cuda inside a licensed prefix"},
                     indent=2))
    return 0


def cmd_evaluate_fixed_models(args):
    doc = protocol_mod.load_protocol(args.protocol)
    cap_seconds = check_dispatch_preconditions(doc, args.authorization,
                                               "evaluate-fixed-models", args.run)
    catalog = load_catalog(args.catalog) if args.catalog else None
    if args.executor != "mock":
        raise SystemExit(
            "no real rollout executor is installed in this repo; real MuJoCo "
            "rollouts require the licensed G03 wrapper to supply the executor")
    executor = fixed_policy_eval.MockExecutor(outcomes={})
    units = fixed_policy_eval.build_quality_plan(doc, catalog)
    budget = execution.Budget(args.run, cap_seconds)
    status = fixed_policy_eval.execute_quality_plan(
        doc, units, executor, args.run, budget,
        stop_check=lambda: (Path(args.run) / "STOP").exists())
    print(json.dumps({"action": "evaluate-fixed-models", "executor": "mock",
                      "run_status": status,
                      "note": "mock rehearsal; receipts are marked executor=mock"},
                     indent=2))
    return 0 if status["status"] == "COMPLETE" else 3


# --------------------------------------------------------------------- main

def build_parser():
    parser = argparse.ArgumentParser(
        prog="deployment_efficiency", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("inspect-models", help="verify a model catalog (read-only)")
    p.add_argument("--catalog", required=True)
    p.set_defaults(func=cmd_inspect_models)

    p = sub.add_parser("validate-protocol", help="validate a protocol document (read-only)")
    p.add_argument("--protocol", required=True)
    p.set_defaults(func=cmd_validate_protocol)

    p = sub.add_parser("status", help="report a run directory (read-only)")
    p.add_argument("--run", required=True)
    p.add_argument("--protocol", default=None)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("analyse", help="aggregate a run directory (read-only)")
    p.add_argument("--run", required=True)
    p.add_argument("--protocol", required=True)
    p.add_argument("--write", action="store_true",
                   help="write ANALYSIS.json into the run directory")
    p.set_defaults(func=cmd_analyse)

    p = sub.add_parser("benchmark-latency",
                       help="batch=1 full-chunk latency benchmark (dispatch)")
    p.add_argument("--protocol", required=True)
    p.add_argument("--authorization", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--catalog", default=None)
    p.add_argument("--device", choices=("cuda", "mock"), required=True)
    p.set_defaults(func=cmd_benchmark_latency)

    p = sub.add_parser("evaluate-fixed-models",
                       help="fixed-model closed-loop quality plan (dispatch)")
    p.add_argument("--protocol", required=True)
    p.add_argument("--authorization", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--catalog", default=None)
    p.add_argument("--executor", choices=("mock",), default="mock",
                   help="only the mock rehearsal executor exists in this repo")
    p.set_defaults(func=cmd_evaluate_fixed_models)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
