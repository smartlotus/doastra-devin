"""S1 cohort collection driver for L1_RC0_COHORT_REPLICATION_V2.

Generates one demonstration cohort at a time through the frozen PushT simulation expert, then
builds the two bundles the students actually consume:

  raw expert receipts -> student-data-v1 bundle (src/spatial/student_data.prepare_bundle)
                      -> v3-scoped statistics bundle (research/generalization/scoped_stats)
                      -> EE_REL twin (research/generalization/ee_reference_rc0.build_ee_relative_bundle)

Design rules this driver enforces rather than assumes:
* the attempt plan comes from the bound protocol, not from an ad-hoc list;
* family = cohort + base reset seed, and the qualification floor counts DISTINCT families;
* train/validation selection is a pre-registered hash order, so no episode can be chosen because
  it looks easy;
* a shortfall stops with DATA_INSUFFICIENT and never silently adds attempts or easier cells;
* `src/spatial` is imported, never edited.

GPU and rendering are used only by `collect`, which the project already gates behind an idle-GPU
check and the project-root STOP marker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from research.generalization import rc0_replication_v2 as protocol  # noqa: E402


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def free_disk_bytes():
    usage = shutil.disk_usage(str(ROOT))
    return usage.free


def gpu_idle():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=30).stdout.strip()
        used, util = [int(float(part)) for part in out.split(",")[:2]]
        return used <= 300 and util <= 5, {"memory_used_mib": used, "utilization_percent": util}
    except Exception as exc:  # noqa: BLE001
        return False, {"error": f"{type(exc).__name__}: {exc}"}


def build_jobs(cohort, cfg):
    """Deterministic attempt plan from the bound protocol. No runtime randomness."""
    spec = next(e for e in cfg["data"]["cohorts_to_be_collected"] if e["cohort"] == cohort)
    lo, hi = spec["seed_window"]
    lookup = {c["id"]: c for c in _conditions()}
    jobs, cursor = [], lo
    for cell, count in spec["train_cell_counts"].items():
        for _ in range(count):
            jobs.append({"condition": lookup[cell], "seed": cursor, "split": "train"})
            cursor += 1
    for cell, count in spec["validation_cell_counts"].items():
        for _ in range(count):
            jobs.append({"condition": lookup[cell], "seed": cursor, "split": "validation"})
            cursor += 1
    spare = spec["spare_attempts"]
    # Spare attempts stay in the cells that need coverage most (the single-demo shift cells first),
    # which is declared here rather than decided after seeing which attempts fail.
    for cell in ("target_y_m020", "target_y_p020", "target_x_m020", "target_x_p020"):
        if spare <= 0:
            break
        jobs.append({"condition": lookup[cell], "seed": cursor, "split": "train"})
        cursor += 1
        spare -= 1
    if cursor - lo > spec["attempt_ceiling"]:
        raise ValueError(f"{cohort}: planned {cursor - lo} attempts exceed the "
                         f"{spec['attempt_ceiling']} ceiling")
    return jobs, {"seed_span": [lo, cursor - 1], "attempts_planned": cursor - lo,
                  "attempt_ceiling": spec["attempt_ceiling"],
                  "train_planned": sum(spec["train_cell_counts"].values()) + (
                      sum(1 for j in jobs if j["split"] == "train")
                      - sum(spec["train_cell_counts"].values()))}


def _conditions():
    from spatial.core import conditions
    return conditions()


def collect_cohort(cohort, cfg, *, dry_run=False):
    run_root = ROOT / protocol.COLLECTION_ROOT_TEMPLATE.format(cohort=cohort)
    jobs, plan = build_jobs(cohort, cfg)
    if dry_run:
        return {"cohort": cohort, "run_root": str(run_root.relative_to(ROOT)),
                "jobs": jobs, "plan": plan, "status": "DRY_RUN_NOT_DISPATCHED"}
    idle, gpu = gpu_idle()
    if not idle:
        return {"cohort": cohort, "status": "BLOCKED_GPU_BUSY", "gpu": gpu}
    if (ROOT / "STOP").exists():
        return {"cohort": cohort, "status": "PAUSED_STOP_PRESENT"}
    free = free_disk_bytes()
    if free < protocol.MIN_FREE_DISK_BYTES:
        return {"cohort": cohort, "status": "BLOCKED_DISK", "free_bytes": free}
    from spatial.expert_data import collect
    from spatial.runtime import ProjectLock, require_idle
    spec = read_json(ROOT / "configs" / "expert_collection.json")
    if not (ROOT / "configs" / "expert_collection.json").is_file():
        from spatial.expert_data import collection_config
        spec = collection_config()
        (ROOT / "configs").mkdir(exist_ok=True)
        (ROOT / "configs" / "expert_collection.json").write_text(
            json.dumps(spec, indent=2, sort_keys=True), encoding="utf-8")
    started = time.time()
    with ProjectLock(run=run_root):
        require_idle("cuda", 30)
        result = collect(run_root, jobs, spec["expert"],
                         hours=protocol.CAP_HOURS,
                         minimum_train_per_cell=1)
    result["elapsed_wall_seconds"] = round(time.time() - started, 3)
    result["plan"] = plan
    return result


def admit_cohort(cohort, cfg):
    """Family-level admission plus the pre-registered selection; writes the two bundles."""
    from spatial.student_data import prepare_bundle
    from research.generalization.scoped_stats import build_scoped_bundle, verify_scoped_bundle
    from research.generalization.ee_reference_rc0 import build_ee_relative_bundle, _spatial_core

    run_root = ROOT / protocol.COLLECTION_ROOT_TEMPLATE.format(cohort=cohort)
    dataset_path = run_root / "dataset.json"
    if not dataset_path.is_file():
        return {"cohort": cohort, "status": "NO_DATASET", "detail": f"{dataset_path}"}
    gate = read_json(run_root / "gate.json")
    if gate.get("verdict") != "PASS":
        return {"cohort": cohort, "status": "TECHNICALLY_INADMISSIBLE", "gate": gate}
    dataset = read_json(dataset_path)
    episodes = dataset["episodes"]
    families = {}
    for row in episodes:
        families.setdefault(f"{cohort}|{row['seed']}", []).append(row["id"])
    qualified_families = len(families)
    if qualified_families < protocol.MIN_QUALIFIED_PER_COHORT:
        return {"cohort": cohort, "status": protocol.TERMINAL_ON_INSUFFICIENT_DATA,
                "qualified_families": qualified_families,
                "floor": protocol.MIN_QUALIFIED_PER_COHORT,
                "note": "the cohort version ends here; attempts are not extended and cells are "
                        "not swapped for easier ones"}
    order_key = lambda row: hashlib.sha256(str(row["id"]).encode()).hexdigest()
    train_pool = sorted([r for r in episodes if r["split"] == "train"], key=order_key)
    validation_pool = sorted([r for r in episodes if r["split"] == "validation"], key=order_key)
    # Pre-registered selection, performed inside each partition so the frozen statistics gate
    # (train-only fitting scope) cannot be crossed by an ordering accident. Extras stay collected
    # but unused and are reported, never folded into train.
    chosen_train = train_pool[:protocol.TRAIN_PER_COHORT]
    chosen_validation = validation_pool[:protocol.VALIDATION_PER_COHORT]
    train_ids = [r["id"] for r in chosen_train]
    validation_ids = [r["id"] for r in chosen_validation]
    if len(train_ids) < protocol.TRAIN_PER_COHORT or len(validation_ids) < protocol.VALIDATION_PER_COHORT:
        return {"cohort": cohort, "status": protocol.TERMINAL_ON_INSUFFICIENT_DATA,
                "train_pool": len(train_pool), "validation_pool": len(validation_pool),
                "required": [protocol.TRAIN_PER_COHORT, protocol.VALIDATION_PER_COHORT],
                "note": "the partition cannot supply the declared scope; attempts are not "
                        "extended and no easier cell is substituted"}
    if len({r["seed"] for r in chosen_train + chosen_validation}) != \
            len(chosen_train) + len(chosen_validation):
        return {"cohort": cohort, "status": "TECHNICALLY_INADMISSIBLE",
                "detail": "two selected episodes share one family"}
    if {r["seed"] for r in chosen_train} & {r["seed"] for r in chosen_validation}:
        return {"cohort": cohort, "status": "TECHNICALLY_INADMISSIBLE",
                "detail": "family shared between train and validation"}
    covered = {r["cell"] for r in chosen_train} | {r["cell"] for r in chosen_validation}
    if covered != set(protocol.COHORT_CELLS):
        return {"cohort": cohort, "status": "TECHNICALLY_INADMISSIBLE",
                "cells_covered": sorted(covered), "cells_required": sorted(protocol.COHORT_CELLS),
                "detail": "the pre-registered hash order dropped a registered cell; this is a "
                          "structural failure of the cohort, not something to fix by picking "
                          "different episodes after the fact"}
    out_dir = run_root / "bundles"
    out_dir.mkdir(exist_ok=True)
    v1 = prepare_bundle(out_dir / "v1", dataset_path)
    v1_path = Path(v1) if isinstance(v1, (str, Path)) else out_dir / "v1" / "bundle.json"
    scoped_path = out_dir / "bundle_cohort.json"
    made = build_scoped_bundle(v1_path, train_ids, scoped_path, overwrite=True)
    scoped_path = Path(made) if isinstance(made, (str, Path)) and made else scoped_path
    verify_scoped_bundle(scoped_path)
    twin_path = out_dir / "bundle_cohort_ee_rel.json"
    # The twin is a pure function of the scoped bundle plus the robot XML (CPU forward kinematics
    # only), which is exactly how the RC0 twin was produced: EeFK over source_files()['xml'].
    from research.generalization.ee_reference_rc0 import EeFK
    from spatial.core import source_files
    fk = EeFK(source_files()["xml"])
    build_ee_relative_bundle(scoped_path, twin_path, fk)
    return {"cohort": cohort, "status": "ADMITTED",
            "qualified_families": qualified_families,
            "attempts": dataset["all_attempts"], "accepted": len(episodes),
            "train_ids": len(train_ids), "validation_ids": len(validation_ids),
            "train_pool": len(train_pool), "validation_pool": len(validation_pool),
            "cells_covered": sorted(covered),
            "bundle_abs": str(scoped_path.relative_to(ROOT)).replace("\\", "/"),
            "bundle_abs_sha256": sha256(scoped_path),
            "bundle_ee_rel": str(twin_path.relative_to(ROOT)).replace("\\", "/"),
            "bundle_ee_rel_sha256": sha256(twin_path),
            "selection_rule": protocol.SELECTION_RULE,
            "selection_partition": "hash order applied inside the v1 bundle's own train and "
                                   "validation partitions",
            "unused_collected": (len(train_pool) - len(train_ids))
                                + (len(validation_pool) - len(validation_ids))}


def bind(cfg, admissions):
    """Bind both cohort bundles into a config; a single cohort keeps the run unbound."""
    per_cohort = {a["cohort"]: a for a in admissions if a.get("status") == "ADMITTED"}
    if set(per_cohort) != set(protocol.COHORTS):
        cfg["data"]["binding_status"] = "INCOMPLETE_COHORTS"
        cfg["data"]["bound_cohorts"] = sorted(per_cohort)
        return cfg
    cfg["data"]["cohorts_bound"] = [
        {"cohort": c, "bundle_abs": per_cohort[c]["bundle_abs"],
         "bundle_abs_sha256": per_cohort[c]["bundle_abs_sha256"],
         "bundle_ee_rel": per_cohort[c]["bundle_ee_rel"],
         "bundle_ee_rel_sha256": per_cohort[c]["bundle_ee_rel_sha256"],
         "qualified_families": per_cohort[c]["qualified_families"],
         "unused_collected": per_cohort[c]["unused_collected"]} for c in protocol.COHORTS]
    cfg["data"]["bundle_abs"] = [c["bundle_abs"] for c in cfg["data"]["cohorts_bound"]]
    cfg["data"]["bundle_ee_rel"] = [c["bundle_ee_rel"] for c in cfg["data"]["cohorts_bound"]]
    cfg["data"]["bundle_abs_sha256"] = [c["bundle_abs_sha256"] for c in cfg["data"]["cohorts_bound"]]
    cfg["data"]["bundle_ee_rel_sha256"] = [
        c["bundle_ee_rel_sha256"] for c in cfg["data"]["cohorts_bound"]]
    cfg["data"]["binding_status"] = "BOUND"
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-cohort", choices=list(protocol.COHORTS),
                        help="print the deterministic attempt plan without dispatching")
    parser.add_argument("--collect", choices=list(protocol.COHORTS))
    parser.add_argument("--admit", choices=list(protocol.COHORTS))
    parser.add_argument("--status-only", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "runs" / "l1_rc0_replication_v2_admission.json"))
    args = parser.parse_args(argv)

    cfg = protocol.build_config()
    if args.status_only:
        idle, gpu = gpu_idle()
        print(json.dumps({"gpu_idle": idle, "gpu": gpu, "free_disk_bytes": free_disk_bytes(),
                          "stop_present": (ROOT / "STOP").exists(),
                          "minimum_free_disk_bytes": protocol.MIN_FREE_DISK_BYTES}, indent=2))
        return 0
    if args.plan_cohort:
        out = collect_cohort(args.plan_cohort, cfg, dry_run=True)
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    results = []
    if args.collect:
        results.append(collect_cohort(args.collect, cfg))
    if args.admit:
        results.append(admit_cohort(args.admit, cfg))
    if not results:
        parser.error("choose --plan-cohort, --collect or --admit")
    path = Path(args.out)
    payload = {"protocol": protocol.PROTOCOL, "recorded_utc": now_utc(), "results": results}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")
    print(json.dumps(results, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
