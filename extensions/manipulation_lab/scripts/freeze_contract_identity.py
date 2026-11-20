"""Write a frozen contract-identity file for a plan (code, configs, launcher, data, gate)."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from manipulation_lab.storage import file_hash, inside, read_json  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", required=True)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--launcher", required=True)
    parser.add_argument("--estimator-gate", required=True)
    parser.add_argument("--stages", required=True, help="comma separated stage list")
    parser.add_argument("--changed-desc",
                        default="observation.task_reference (goal_position_v1) "
                                "concatenated onto observation.state")
    parser.add_argument("--frozen-at", default=None, help="local date stamp; defaults to today")
    args = parser.parse_args()
    if args.frozen_at is None:
        import time
        args.frozen_at = time.strftime("%Y-%m-%d")
    from manipulation_lab.operator import load_plan
    freeze = ROOT / args.freeze
    if freeze.exists():
        raise FileExistsError(freeze)
    plan = load_plan(args.plan)
    raw = read_json(args.plan)
    collection = read_json(plan["collection_config"].split("/")[-1] and plan["collection_config"])
    dataset = plan["dataset"]
    gate = read_json(inside(dataset) / "C3_COVERAGE_GATE.json")
    if gate["status"] != "PASS":
        raise ValueError("The frozen coverage gate must pass before an identity can be frozen")
    estimator = read_json(inside(args.estimator_gate))
    pinned = [args.plan, plan["collection_config"], plan["training_config"], args.launcher,
              "configs/r1_estimator_calibration_20260924.json", args.estimator_gate,
              "scripts/run.ps1", "scripts/worker.ps1", "scripts/calibrate_r1_estimator.py",
              "scripts/freeze_contract_identity.py", "pyproject.toml", "requirements.lock",
              *sorted(str(path.relative_to(ROOT).as_posix()) for path in (ROOT / "src").rglob("*.py"))]
    record = {"schema_version": args.schema, "frozen_at_local": args.frozen_at,
              "status": "PREPARED_NOT_LAUNCHED", "plan": args.plan,
              "expected_stages": args.stages.split(","), "spatial_permitted": False,
              "n9_state_checked": False, "purpose": plan["purpose"],
              "single_factor_contract": {"changed": args.changed_desc,
                                         "access": "simulator_geometry",
                                         "unchanged": "data, split, model, optimiser, seeds, home resets"},
              "dataset": dataset,
              "dataset_bundle_sha256": read_json(inside(dataset) / "bundle.json")["sha256"],
              "dataset_bundle_file_sha256": file_hash(inside(dataset) / "bundle.json"),
              "coverage_gate": {"status": gate["status"],
                                "train_dx_moving_fraction": gate["train_dx_moving_fraction"]},
              "estimator_gate": {"path": args.estimator_gate, "status": estimator["status"],
                                 "meaning": "documented FAIL that keeps the camera-estimated arm closed"},
              "seed_audit": {"training_seed": plan["training"]["seed"],
                             "sampler_seed": plan["training"]["sampler_seed"],
                             "home_seeds": plan["evaluation"]["seeds"],
                             "data_seeds_reused_from": "c3_x_offset_20260924_001 (875120-875139)",
                             "new_seed_count": 0,
                             "note": "seeds are deliberately reused for a single-factor contrast; "
                                     "not an independent confirmation"},
              "gpu": {"device": plan["training"]["device"],
                      "guard": "require_dedicated_gpu fails closed unless torch resolves the NVIDIA dGPU"},
              "sha256": {relative: file_hash(inside(relative)) for relative in pinned}}
    freeze.parent.mkdir(parents=True, exist_ok=True)
    freeze.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": record["status"], "pinned_files": len(record["sha256"]),
                      "dataset_bundle_file_sha256": record["dataset_bundle_file_sha256"],
                      "freeze": str(freeze)}, indent=2))


if __name__ == "__main__":
    main()
