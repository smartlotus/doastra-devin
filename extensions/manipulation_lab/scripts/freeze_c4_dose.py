"""Write the frozen C4 dose-ladder identity (recipe, manifests, runner, code, launcher, data)."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from manipulation_lab.storage import file_hash, inside, read_json  # noqa: E402

DATASET = "datasets/c3_x_offset_20260924_001"
FREEZE = ROOT / "configs/c4_dose_freeze_20260925_003.json"
LEVELS = [4, 8, 12]
SEEDS = [875300, 875301, 875302, 875303]
PINNED = [
    "configs/c4_dose_train_20260925_001.json", "Start_C4_Dose_Matrix.bat",
    "configs/r1_estimator_calibration_20260924.json",
    "reports/r1_contract_20260924/estimator_001/ESTIMATOR_GATE.json",
    "reports/c4_dose_20260925/experiment_003/METHODS.md",
    *sorted(str(p.relative_to(ROOT).as_posix())
            for p in (ROOT / "configs/c4_dose_manifests_20260925_001").glob("*.json")),
    "scripts/run.ps1", "scripts/worker.ps1", "scripts/build_dose_manifest.py",
    "scripts/run_dose_matrix.py", "scripts/freeze_c4_dose.py",
    "pyproject.toml", "requirements.lock",
    *sorted(str(path.relative_to(ROOT).as_posix()) for path in (ROOT / "src").rglob("*.py")),
]


def main():
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    recipe = read_json("configs/c4_dose_train_20260925_001.json")
    gate = read_json(inside(DATASET) / "C3_COVERAGE_GATE.json")
    if gate["status"] != "PASS":
        raise ValueError("The frozen coverage gate must pass before an identity can be frozen")
    estimator = read_json("reports/r1_contract_20260924/estimator_001/ESTIMATOR_GATE.json")
    pinned = {relative: file_hash(inside(relative)) for relative in PINNED}
    record = {"schema_version": "c4-dose-freeze-v1", "frozen_at_local": "2026-09-25",
              "status": "PREPARED_NOT_LAUNCHED",
              "repair_of": "configs/c4_dose_freeze_20260925_002.json",
              "repair_note": "002 inherited the 001 reporting fixes but its ladder was killed "
                             "externally at 01:00 with no STOP after 100/1000 dose-4 updates; "
                             "see experiment_003/METHODS.md appendix B",
              "single_factor_change": "train_episode_manifest only (nested dose 4/8/12)",
              "expected_levels": LEVELS, "spatial_permitted": False, "n9_state_checked": False,
              "purpose": recipe["purpose"],
              "recipe": {k: recipe[k] for k in sorted(recipe)},
              "dataset": DATASET,
              "dataset_bundle_sha256": read_json(inside(DATASET) / "bundle.json")["sha256"],
              "dataset_bundle_file_sha256": file_hash(inside(DATASET) / "bundle.json"),
              "coverage_gate": {"status": gate["status"],
                                "train_dx_moving_fraction": gate["train_dx_moving_fraction"]},
              "home_seeds": SEEDS,
              "estimator_gate": {"path": "reports/r1_contract_20260924/estimator_001/ESTIMATOR_GATE.json",
                                 "status": estimator["status"]},
              "dose_manifests": {str(level): pinned[f"configs/c4_dose_manifests_20260925_001/dose_{level:03d}.json"]
                                 for level in LEVELS},
              "seed_audit": {"training_seed": recipe["seed"], "sampler_seed": recipe["sampler_seed"],
                             "home_seeds": SEEDS, "new_seed_count": 0,
                             "note": "seeds deliberately reused so the ladder differs from the R2 arm "
                                     "only in dose; not an independent confirmation"},
              "gpu": {"device": recipe["device"],
                      "guard": "require_dedicated_gpu fails closed unless torch resolves the NVIDIA dGPU"},
              "sha256": pinned}
    FREEZE.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": record["status"], "pinned_files": len(pinned),
                      "dataset_bundle_file_sha256": record["dataset_bundle_file_sha256"],
                      "freeze": str(FREEZE)}, indent=2))


if __name__ == "__main__":
    main()
