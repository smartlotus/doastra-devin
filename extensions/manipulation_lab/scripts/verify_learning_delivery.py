"""Read-only reconstruction of the actual local learning development evidence."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from manipulation_lab.dataset import verify_dataset
from manipulation_lab.evaluation import compare, eval_report
from manipulation_lab.learning import load_checkpoint, tensor_digest, model, TrainSpec
from manipulation_lab.storage import PROJECT, file_hash, read_json


def verify():
    dataset = ROOT / "datasets/learning_dev16_v1"
    bundle = verify_dataset(dataset)
    run = ROOT / ".runtime/training/act_dev300"
    report = read_json(run / "TRAINING_REPORT.json")
    initial = load_checkpoint(run / "checkpoints/step_000000")
    final = load_checkpoint(run / "checkpoints/step_000300")
    if final["step"] != 300 or len(final["losses"]) != 300 or initial["identity"] != final["identity"]:
        raise ValueError("Training receipt does not reconcile")
    if not any(not initial["model"][k].equal(final["model"][k]) for k in final["model"]):
        raise ValueError("Parameters did not update")
    comparison = compare(ROOT / ".runtime/evaluation/act_untrained_dev4", ROOT / ".runtime/evaluation/act_trained_dev4")
    before = read_json(ROOT / "reports/training_development_20260922/mainline_before.json")
    after = {p.relative_to(PROJECT).as_posix(): file_hash(p)
             for directory in ("src", "scripts", "configs") for p in (PROJECT / directory).rglob("*") if p.is_file()}
    changes = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    return {"integrity": "PASS", "purpose": "development_only", "attempts": len(bundle["attempts"]),
            "accepted": len(bundle["episodes"]), "splits": {k: len(v) for k, v in bundle["splits"].items()},
            "actual_updates": final["step"], "parameter_update_verified": True,
            "initial_validation_l1": report["initial_validation_l1"], "final_validation_l1": report["final_validation_l1"],
            "closed_loop": comparison["contrasts"], "student_learning_demonstrated": False,
            "mainline_files_checked": len(before), "mainline_changes_since_start": changes,
            "scope": "data/training/evaluation engineering; no formal experiment or generalization result"}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
