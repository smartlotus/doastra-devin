"""Summarize the two completed C3 teacher-frame diagnostics without new inference."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from manipulation_lab.storage import file_hash, inside, read_json, write_json


def summarize(root, out):
    root, out = inside(root), inside(out)
    if out.exists():
        raise FileExistsError(out)
    arms = {}
    dataset_hash = None
    for name in ("uniform", "motion_balanced"):
        directory = root / name
        teacher_path, contract_path = directory / "TEACHER_DIAGNOSTICS.json", directory / "CONTRACT_AUDIT.json"
        teacher, contract = read_json(teacher_path), read_json(contract_path)
        if teacher.get("status") != "complete" or contract.get("status") != "complete":
            raise ValueError(f"{name} diagnostic did not complete")
        if teacher["sampling"]["test_partition_used_for_inference_or_metrics"] or teacher["dataset_integrity"]["test_samples_opened"]:
            raise ValueError("C3 diagnostic accessed test samples")
        identity = teacher["identity"]
        if dataset_hash is None:
            dataset_hash = identity["dataset_bundle_sha256"]
        if identity["dataset_bundle_sha256"] != dataset_hash or identity["checkpoint_step"] != 500:
            raise ValueError("C3 arms use different datasets or non-500 checkpoints")
        checkpoint = inside(identity["checkpoint"])
        if file_hash(checkpoint / "state.pt") != identity["checkpoint_state_sha256"]:
            raise ValueError("C3 checkpoint bytes changed")
        if file_hash(teacher_path) == file_hash(contract_path):
            raise ValueError("Unexpected diagnostic artifact alias")
        partitions = {}
        for part in ("train", "validation"):
            if set(teacher["partitions"]) != {"train", "validation"}:
                raise ValueError("C3 diagnostic partition drift")
            policy = teacher["baselines_and_offset0"][part]["policy_raw"]
            axes = {axis: next(row for row in policy if row["axis"] == axis)
                    for axis in ("dx", "dy")}
            partitions[part] = {
                "episodes": teacher["partitions"][part]["episodes"],
                "frames": teacher["partitions"][part]["frames"],
                "horizontal": {axis: {key: axes[axis][key] for key in
                    ("moving_n", "moving_mae", "moving_amplitude_ratio", "moving_sign_accuracy", "moving_target_abs_mean", "moving_prediction_abs_mean")}
                    for axis in ("dx", "dy")},
                "modality_sensitivity": teacher["inference_modality_sensitivity"][part],
                "command_target_vs_actual_ee": contract["checks"]["command_target_vs_actual_ee"]["by_partition"][part],
            }
        arms[name] = {"checkpoint": identity["checkpoint"], "checkpoint_state_sha256": identity["checkpoint_state_sha256"],
                      "teacher_sha256": file_hash(teacher_path), "contract_sha256": file_hash(contract_path),
                      "partitions": partitions}
    balanced = arms["motion_balanced"]["partitions"]
    pattern = all(balanced[part]["horizontal"]["dx"]["moving_amplitude_ratio"] < .1
                  and balanced[part]["horizontal"]["dy"]["moving_amplitude_ratio"] > .3
                  for part in ("train", "validation"))
    choice = "independent_x_displacement_demonstration_pilot" if pattern else "no_intervention_selected"
    result = {"schema_version": "c3-offline-decision-v1", "status": "complete", "dataset_bundle_sha256": dataset_hash,
              "arms": arms, "selected_next_development_intervention": choice,
              "decision_basis": "Post-result engineering triage: dx amplitude below 10% and dy above 30% in both train and validation; not a preregistered efficacy gate.",
              "interpretation": "A new independent x-displacement demonstration queue probes coverage. Hidden command target remains a competing explanation. Different queue/dose cannot establish causal superiority over the old model.",
              "test_partition_used_for_inference": False, "closed_loop_reset_count": 0,
              "source_script_sha256": file_hash(Path(__file__))}
    write_json(out, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = summarize(args.root, args.out)
    print(json.dumps({"status": result["status"], "selected": result["selected_next_development_intervention"], "out": args.out}, indent=2))


if __name__ == "__main__":
    main()
