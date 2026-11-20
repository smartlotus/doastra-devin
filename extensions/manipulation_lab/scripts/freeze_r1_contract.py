"""Write the frozen R1 contract identity (configs, source, scripts, data and protocol reports)."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from manipulation_lab.operator import CORE  # noqa: E402
from manipulation_lab.storage import file_hash, inside, read_json  # noqa: E402

PLAN = "configs/c3_r1_plan_20260925_001.json"
FREEZE = ROOT / "configs/c3_r1_freeze_20260925_001.json"
DATASET = "datasets/c3_x_offset_20260924_001"
STAGES = ["train", "baseline", "evaluate", "compare"]
PINNED = [
    "configs/c3_r1_plan_20260925_001.json", "configs/c3_r1_train_20260925_001.json",
    "configs/c3_r1_collect_20260925_001.json", "Start_C3_R1_Contract.bat",
    "configs/c3_home_collect_20260924_001.json",
    "configs/c3_home_train_20260924_001.json", "configs/c3_home_pilot_20260924_001.json",
    "configs/c3_home_freeze_20260924_001.json",
    "configs/r1_estimator_calibration_20260924.json",
    "reports/r1_contract_20260924/estimator_001/ESTIMATOR_GATE.json",
    "scripts/run.ps1", "scripts/worker.ps1", "scripts/calibrate_r1_estimator.py",
    "scripts/freeze_r1_contract.py", "pyproject.toml", "requirements.lock",
    *sorted(str(path.relative_to(ROOT).as_posix()) for path in (ROOT / "src").rglob("*.py")),
]
# NOTE: documentation is deliberately NOT pinned by hash. Plans, design notes and report
# records are inputs to a human decision, not to a run; pinning them would break the frozen
# identity on every wording change. The run's actual inputs (code, configs, launcher, frozen
# dataset, frozen estimator gate) are pinned above.


def main():
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    from manipulation_lab.operator import load_plan
    plan = load_plan(PLAN)
    bundle = read_json(inside(DATASET) / "bundle.json")
    bundle_file = file_hash(inside(DATASET) / "bundle.json")
    gate = read_json(inside(DATASET) / "C3_COVERAGE_GATE.json")
    if gate["status"] != "PASS":
        raise ValueError("R1 requires the frozen coverage gate to pass")
    freezed = {"schema_version": "c3-r1-contract-freeze-v1", "frozen_at_local": "2026-09-24",
               "status": "PREPARED_NOT_LAUNCHED", "plan": PLAN,
               "expected_stages": STAGES, "spatial_permitted": False,
               "n9_state_checked": False, "purpose": plan["purpose"],
               "single_factor_contract": {"changed": "observation.task_reference (goal_position_v1)",
                                          "access": "simulator_geometry",
                                          "unchanged": "data, split, model, optimiser, seeds, home resets"},
               "dataset": DATASET, "dataset_bundle_sha256": bundle["sha256"],
               "dataset_bundle_file_sha256": bundle_file,
               "coverage_gate": {"status": gate["status"], "train_dx_moving_fraction": gate["train_dx_moving_fraction"]},
               "seed_audit": {"training_seed": plan["training"]["seed"],
                              "sampler_seed": plan["training"]["sampler_seed"],
                              "home_seeds": plan["evaluation"]["seeds"],
                              "data_seeds_reused_from": "c3_x_offset_20260924_001 (875120-875139)",
                              "new_seed_count": 0,
                              "note": "seeds are deliberately reused for a single-factor contrast; "
                                      "not an independent confirmation"},
               "gpu": {"device": plan["training"]["device"],
                       "guard": "require_dedicated_gpu fails closed unless torch resolves the NVIDIA dGPU"},
               "sha256": {relative: file_hash(inside(relative)) for relative in PINNED}}
    FREEZE.write_text(json.dumps(freezed, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": freezed["status"], "pinned_files": len(freezed["sha256"]),
                      "dataset_bundle_sha256": freezed["dataset_bundle_sha256"],
                      "freeze": str(FREEZE)}, indent=2))


if __name__ == "__main__":
    main()
