"""Compare explicitly named, complete uniform and motion-balanced ACT runs."""
import argparse
import csv
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "src"))

from manipulation_lab.dataset import ChunkDataset, verify_sampling_subset_manifest
from manipulation_lab.budget import budget_contract
from manipulation_lab.learning import TrainSpec, load_checkpoint, model
from manipulation_lab.storage import ROOT, digest, file_hash, inside, read_json, write_json

AXES = ("dx", "dy", "dz", "gripper")
PRIMARY_OFFSETS = (0, 1, 2, 3)


def validate_training_specs(uniform, balanced):
    """Require sampling_mode to be the only TrainSpec difference."""
    if uniform.get("sampling_mode") != "uniform" or balanced.get("sampling_mode") != "motion_balanced":
        raise ValueError("Arm TrainSpecs do not name the expected sampling modes")
    left, right = dict(uniform), dict(balanced)
    left.pop("sampling_mode")
    right.pop("sampling_mode")
    if left != right:
        raise ValueError("TrainSpec drift beyond sampling_mode")


def validate_sampling_contracts(uniform, balanced):
    """Require the sampler contract difference to be exactly mode and algorithm."""
    if uniform.get("mode") != "uniform" or balanced.get("mode") != "motion_balanced":
        raise ValueError("Sampler contract modes do not match arms")
    left, right = deepcopy(uniform), deepcopy(balanced)
    left["mode"] = right["mode"] = "<sampling-mode>"
    left["algorithm"] = right["algorithm"] = "<sampling-algorithm>"
    if left != right:
        raise ValueError("Sampler contract drift beyond mode/algorithm")


def validate_arm_identities(uniform, balanced):
    left, right = deepcopy(uniform), deepcopy(balanced)
    try:
        validate_training_specs(left["training"], right["training"])
        validate_sampling_contracts(left["sampling"], right["sampling"])
    except (KeyError, TypeError) as exc:
        raise ValueError("Run identity is missing its training/sampling contract") from exc
    left["training"]["sampling_mode"] = right["training"]["sampling_mode"] = "<sampling-mode>"
    for identity in (left, right):
        identity["sampling"]["mode"] = "<sampling-mode>"
        identity["sampling"]["algorithm"] = "<sampling-algorithm>"
    if left != right:
        raise ValueError("Run identity drift beyond the planned sampling intervention")


def validate_complete_checkpoint(report, state, expected_updates, expected_identity, *, require_checkpoint_budget=False):
    if report.get("complete") is not True or report.get("steps") != expected_updates or report.get("planned") != expected_updates:
        raise ValueError("Training report is incomplete or has the wrong update count")
    if state.get("step") != expected_updates or state.get("identity") != expected_identity:
        raise ValueError("Final checkpoint identity/update count mismatch")
    train_spec = state.get("train_spec", {})
    if train_spec.get("updates") != expected_updates:
        raise ValueError("Checkpoint TrainSpec update count mismatch")
    version = train_spec.get("budget_contract_version")
    seconds = report.get("seconds")
    cap = train_spec.get("max_seconds")
    if (type(cap) is not int or cap < 1 or isinstance(seconds, bool)
            or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0):
        raise ValueError("Training report is missing a valid legacy budget cap/elapsed value")
    if version is None:
        # Frozen v1 runs predate the explicit budget contract. Their original
        # fields remain usable only when every legacy check is present.
        if any(key in train_spec for key in ("initialization_reserve_seconds", "step_admission_reserve_seconds", "finalization_reserve_seconds")):
            raise ValueError("Legacy budget identity contains an incomplete v2 contract")
        if seconds > cap:
            raise ValueError("Legacy training report exceeded its frozen active-time budget")
        validation = report.get("final_validation_l1")
        if (isinstance(validation, bool) or not isinstance(validation, (int, float))
                or not math.isfinite(validation) or validation < 0):
            raise ValueError("Legacy training report is missing final validation")
        if report.get("budget_compliant") is False:
            raise ValueError("Legacy training report is explicitly budget-incompliant")
        return
    if type(version) is not int or version != 2:
        raise ValueError("Unknown training budget contract version")
    expected_contract = budget_contract(train_spec)
    if report.get("budget_contract_version") != 2 or report.get("budget_contract") != expected_contract:
        raise ValueError("Training report budget contract is missing or drifted")
    active = report.get("active_total_seconds")
    wall = report.get("wall_seconds")
    overrun = report.get("overrun_seconds")
    if (isinstance(active, bool) or not isinstance(active, (int, float)) or not math.isfinite(active)
            or isinstance(wall, bool) or not isinstance(wall, (int, float)) or not math.isfinite(wall) or wall < 0
            or isinstance(overrun, bool) or not isinstance(overrun, (int, float)) or not math.isfinite(overrun)):
        raise ValueError("Training report has invalid active-time/overrun values")
    accounted = report.get("accounted_active_stage_seconds")
    unattributed = report.get("unattributed_active_seconds")
    if (any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
            for value in (accounted, unattributed))
            or not math.isclose(accounted + unattributed, active, rel_tol=0, abs_tol=1e-6)):
        raise ValueError("Training report stage ledger does not reconcile with active time")
    if (report.get("status") != "COMPLETE" or report.get("budget_status") != "COMPLETE"
            or report.get("updates_complete") is not True or report.get("checkpoint_committed") is not True
            or report.get("budget_compliant") is not True or report.get("validation_complete") is not True
            or overrun != 0 or active > cap or not math.isclose(float(seconds), float(active), rel_tol=0, abs_tol=1e-9)):
        raise ValueError("Training run is incomplete or budget-incompliant under v2")
    validation = report.get("final_validation_l1")
    if (isinstance(validation, bool) or not isinstance(validation, (int, float))
            or not math.isfinite(validation) or validation < 0):
        raise ValueError("Training report is missing final validation")
    if require_checkpoint_budget or "budget_contract" in state or "budget_snapshot" in state:
        if state.get("budget_contract_version") != 2 or state.get("budget_contract") != expected_contract:
            raise ValueError("Final checkpoint budget contract is missing or drifted")
        snapshot = state.get("budget_snapshot")
        if (not isinstance(snapshot, dict) or snapshot.get("schema_version") != "training-budget-ledger-v2"
                or snapshot.get("budget_contract") != expected_contract):
            raise ValueError("Final checkpoint has no valid v2 budget snapshot")
        checkpoint_active = snapshot.get("active_total_seconds")
        if (isinstance(checkpoint_active, bool) or not isinstance(checkpoint_active, (int, float))
                or not math.isfinite(checkpoint_active) or checkpoint_active > cap):
            raise ValueError("Final checkpoint budget snapshot is invalid or over budget")
        timed = snapshot.get("accounted_active_stage_seconds")
        gap = snapshot.get("unattributed_active_seconds")
        if (any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
                for value in (timed, gap))
                or not math.isclose(timed + gap, checkpoint_active, rel_tol=0, abs_tol=1e-6)):
            raise ValueError("Final checkpoint stage ledger does not reconcile with active time")


def validate_comparator_identity(spec):
    expected = spec.get("comparison_script_sha256")
    if expected and file_hash(Path(__file__)) != expected:
        raise ValueError("Offline comparator source differs from frozen spec")


def validate_frozen_spec(spec):
    if spec.get("schema_version") not in ("sampling-experiment-spec-v1", "sampling-experiment-spec-v2") or not spec.get("frozen"):
        raise ValueError("Comparison requires a frozen sampling experiment spec")
    budget, training = spec.get("budget"), spec.get("common_train_spec")
    if not isinstance(budget, dict) or not isinstance(training, dict):
        raise ValueError("Frozen experiment is missing its pair and arm budgets")
    for name in ("active_seconds_per_arm_max", "total_active_seconds_max", "updates_per_arm_max", "total_updates_max"):
        if type(budget.get(name)) is not int or budget[name] < 1:
            raise ValueError(f"Frozen experiment has no valid {name}")
    if (budget["active_seconds_per_arm_max"] != training.get("max_seconds")
            or budget["updates_per_arm_max"] != training.get("updates")
            or budget["total_updates_max"] < 2 * training["updates"]):
        raise ValueError("Frozen pair/arm budgets do not match the planned two-arm updates")
    validate_comparator_identity(spec)


def validate_pair_budget(spec, arm_reports):
    """Check the shared cap before dataset loading or student inference."""
    validate_frozen_spec(spec)
    if set(arm_reports) != {"uniform", "motion_balanced"}:
        raise ValueError("Pair budget requires exactly two arm reports")
    total_active = 0.0
    total_updates = 0
    for mode in ("uniform", "motion_balanced"):
        report = arm_reports[mode]
        seconds = report.get("active_total_seconds", report.get("seconds"))
        if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds) or seconds < 0):
            raise ValueError(f"{mode} has no valid active-time total")
        if type(report.get("steps")) is not int or report["steps"] < 0:
            raise ValueError(f"{mode} has no valid committed update total")
        total_active += seconds
        total_updates += report["steps"]
    if total_active > spec["budget"]["total_active_seconds_max"]:
        raise ValueError("Paired runs exceeded the frozen total active-time budget")
    if total_updates > spec["budget"]["total_updates_max"]:
        raise ValueError("Paired runs exceeded the frozen total update budget")
    return {"total_active_seconds": total_active, "total_updates": total_updates}


def require_final_checkpoint(run, report, expected_updates):
    checkpoint = inside(run / "checkpoints" / f"step_{expected_updates:06d}")
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Required final checkpoint is missing: {checkpoint}")
    reported = report.get("checkpoint")
    if not reported or inside(reported) != checkpoint:
        raise ValueError("Training report does not identify the required final checkpoint")
    return checkpoint


def prediction_rows(target_actions, predictions_raw, valid_mask, phases=None):
    """Flatten chunk predictions without including repeated tail-padding targets."""
    target_actions = np.asarray(target_actions, dtype=np.float64)
    predictions_raw = np.asarray(predictions_raw, dtype=np.float64)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if target_actions.ndim != 2 or target_actions.shape[1] != 4:
        raise ValueError("target_actions must have shape (T, 4)")
    if predictions_raw.ndim != 3 or predictions_raw.shape[0] != len(target_actions) or predictions_raw.shape[2] != 4:
        raise ValueError("predictions_raw must have shape (T, chunk, 4)")
    if valid_mask.shape != predictions_raw.shape[:2]:
        raise ValueError("valid_mask shape mismatch")
    if phases is None:
        phases = ["unknown"] * len(target_actions)
    if len(phases) != len(target_actions):
        raise ValueError("phase count must match target action frames")
    rows = []
    for start in range(len(target_actions)):
        for offset in range(predictions_raw.shape[1]):
            target_frame = start + offset
            if not valid_mask[start, offset] or target_frame >= len(target_actions):
                continue
            row = {
                "start_frame": start,
                "offset": offset,
                "target_frame": target_frame,
                "phase_before_action": str(phases[target_frame]),
                "primary_0_3": offset in PRIMARY_OFFSETS,
                "is_pad": False,
            }
            for axis_index, axis in enumerate(AXES):
                target = float(target_actions[target_frame, axis_index])
                prediction = float(predictions_raw[start, offset, axis_index])
                row[f"target_{axis}"] = target
                row[f"prediction_raw_{axis}"] = prediction
                row[f"prediction_clipped_{axis}"] = float(np.clip(prediction, -1., 1.))
            rows.append(row)
    return rows


def summarize_rows(rows, *, threshold=.2):
    if not rows:
        return {"primary_n": 0, "axes": {axis: {"moving_n": 0, "normalized_error": None,
                "prediction_spread_p95_p05": None} for axis in AXES}, "H": None}
    primary = [row for row in rows if row["primary_0_3"] and not row["is_pad"]]
    axes = {}
    for axis in AXES:
        target = np.asarray([row[f"target_{axis}"] for row in primary], dtype=np.float64)
        pred_raw = np.asarray([row[f"prediction_raw_{axis}"] for row in primary], dtype=np.float64)
        pred_clipped = np.asarray([row[f"prediction_clipped_{axis}"] for row in primary], dtype=np.float64)
        moving = np.abs(target) > threshold
        moving_n = int(moving.sum())
        denominator = float(np.abs(target[moving]).mean()) if moving_n else None
        error = float(np.abs(pred_raw[moving] - target[moving]).mean()) if moving_n else None
        clipped_error = float(np.abs(pred_clipped[moving] - target[moving]).mean()) if moving_n else None
        normalized = error / denominator if moving_n and denominator is not None and denominator > 1e-8 else None
        spread = float(np.percentile(pred_raw, 95) - np.percentile(pred_raw, 5)) if len(pred_raw) else None
        static = ~moving
        axes[axis] = {
            "primary_n": len(primary), "moving_n": moving_n,
            "static_n": int(static.sum()), "moving_target_abs_mean": denominator,
            "moving_mae_raw": error, "moving_mae_clipped": clipped_error,
            "normalized_error": normalized,
            "static_mae_raw": float(np.abs(pred_raw[static] - target[static]).mean()) if static.any() else None,
            "prediction_spread_p95_p05": spread,
        }
    horizontal = [axes[axis]["normalized_error"] for axis in ("dx", "dy")]
    h = float(sum(horizontal) / 2.) if all(value is not None for value in horizontal) else None
    return {"primary_n": len(primary), "axes": axes, "H": h}


def evaluate_gates(uniform_metrics, balanced_metrics):
    balanced_axes = balanced_metrics["axes"]
    fit_pass = all(
        balanced_axes[axis]["normalized_error"] is not None
        and balanced_axes[axis]["normalized_error"] <= .5
        and balanced_axes[axis]["prediction_spread_p95_p05"] is not None
        and balanced_axes[axis]["prediction_spread_p95_p05"] > .05
        for axis in ("dx", "dy")
    )
    h_uniform, h_balanced = uniform_metrics["H"], balanced_metrics["H"]
    if h_uniform is None or h_balanced is None:
        gain = "NOT_EVALUABLE"
    elif h_uniform <= 1e-8:
        gain = "UNDETERMINED_NEAR_ZERO_UNIFORM_BASELINE"
    else:
        axis_tolerances = all(
            uniform_metrics["axes"][axis]["normalized_error"] is not None
            and balanced_metrics["axes"][axis]["normalized_error"] is not None
            and balanced_metrics["axes"][axis]["normalized_error"]
                - uniform_metrics["axes"][axis]["normalized_error"] <= .05
            for axis in ("dx", "dy")
        )
        gain = bool(h_balanced <= .8 * h_uniform and axis_tolerances)
    return {"fit_signal_pass": bool(fit_pass), "intervention_gain": gain}


def sampling_probability_summary(mode, counts, candidate_count, frame_count, branch_probability):
    if mode not in ("uniform", "motion_balanced"):
        raise ValueError("Unknown sampling mode")
    if not 0 <= candidate_count <= frame_count or frame_count <= 0:
        raise ValueError("Invalid candidate/frame counts")
    total = counts.get("total", 0)
    expected_member = candidate_count / frame_count
    if mode == "motion_balanced":
        expected_member = branch_probability + (1. - branch_probability) * expected_member
    return {
        "expected_M_member_probability": expected_member,
        "observed_M_member_probability": counts["sampled_from_M"] / total if total else None,
        "motion_branch_probability": branch_probability if mode == "motion_balanced" else 0.,
        "observed_motion_branch_probability": counts["motion"] / total if total else None,
        "sample_count": total,
        "interpretation": "Observed frequencies are diagnostics; they are not forced to equal expectation."
    }


def frozen_episode_frames(dataset_spec):
    frames = dataset_spec.get("episode_frames", dataset_spec.get("frames"))
    if type(frames) is not int or frames < 1:
        raise ValueError("Frozen spec is missing the selected episode frame count")
    return frames


def validate_run_artifacts(spec, arm, run_path):
    run = inside(run_path)
    expected_run = inside(arm["run_path"])
    if run != expected_run:
        raise ValueError(f"Explicit run path differs from frozen spec: {run}")
    manifest_path = run / "manifest.json"
    report_path = run / "TRAINING_REPORT.json"
    if not manifest_path.is_file() or not report_path.is_file():
        raise FileNotFoundError(f"Missing explicit run manifest/report under {run}")
    manifest, report = read_json(manifest_path), read_json(report_path)
    identity = manifest.get("identity", {})
    mode = arm["sampling_mode"]
    expected_training = {**spec["common_train_spec"], "sampling_mode": mode}
    if identity.get("training") != expected_training:
        raise ValueError(f"{mode} run TrainSpec differs from frozen spec")
    if digest(identity) != manifest.get("identity_hash"):
        raise ValueError(f"{mode} manifest identity hash mismatch")
    if identity.get("code") != spec.get("code_identity") or identity.get("runtime") != spec.get("runtime_identity"):
        raise ValueError(f"{mode} run source/runtime identity differs from frozen spec")
    if identity.get("dataset_sha256") != spec["dataset"]["bundle_sha256"]:
        raise ValueError(f"{mode} run dataset bundle differs from frozen spec")
    if identity.get("dataset") != str(inside(spec["dataset"]["path"])):
        raise ValueError(f"{mode} run dataset path differs from frozen spec")
    if identity.get("training_subset_manifest_sha256") != spec["dataset"]["subset_manifest_sha256"]:
        raise ValueError(f"{mode} run subset manifest differs from frozen spec")
    if identity.get("sampling", {}).get("mode") != mode:
        raise ValueError(f"{mode} run sampling contract has the wrong mode")
    if digest(identity["sampling"]) != arm["sampling_contract_sha256"]:
        raise ValueError(f"{mode} run sampling contract differs from frozen spec")
    if manifest.get("identity_hash") != arm["training_identity_sha256"]:
        raise ValueError(f"{mode} run identity hash differs from frozen spec")
    expected_updates = int(spec["common_train_spec"]["updates"])
    validate_complete_checkpoint(report, {"step": report.get("steps"), "identity": manifest["identity_hash"],
        "train_spec": identity["training"]}, expected_updates, manifest["identity_hash"])
    checkpoint = require_final_checkpoint(run, report, expected_updates)
    state = load_checkpoint(checkpoint)
    validate_complete_checkpoint(report, state, expected_updates, manifest["identity_hash"],
                                 require_checkpoint_budget=True)
    if state.get("train_spec") != expected_training:
        raise ValueError(f"{mode} checkpoint TrainSpec differs from frozen spec")
    if state.get("stats") != read_json(inside(spec["dataset"]["path"]) / "bundle.json")["payload"]["stats"]:
        raise ValueError(f"{mode} checkpoint normalization stats drift")
    if state.get("initial_digest") != arm["initial_parameter_sha256"]:
        raise ValueError(f"{mode} initial model parameter hash differs from frozen spec")
    trace_path = run / "SAMPLING_TRACE.json"
    if report.get("sampling_trace_sha256") != file_hash(trace_path):
        raise ValueError(f"{mode} sampling trace checksum mismatch")
    trace = read_json(trace_path)
    if (trace.get("status") != "complete" or trace.get("training_identity") != manifest["identity_hash"]
            or trace.get("sampling_contract") != identity["sampling"]
            or trace.get("updates_recorded") != expected_updates
            or len(trace.get("updates", [])) != expected_updates):
        raise ValueError(f"{mode} sampling trace is incomplete or belongs to another run")
    expected_ids = set(spec["dataset"]["episode_ids"])
    candidates = set(spec["dataset"]["candidate_starts"])
    frame_count = frozen_episode_frames(spec["dataset"])
    counts = {"uniform": 0, "motion": 0, "sampled_from_M": 0, "total": 0}
    for expected_update, update in enumerate(trace["updates"], 1):
        if update.get("update") != expected_update or len(update.get("samples", [])) != expected_training["batch_size"]:
            raise ValueError(f"{mode} sampling trace update sequence/batch size mismatch")
        for sample in update["samples"]:
            branch, start = sample.get("branch"), sample.get("start_frame")
            if sample.get("episode_id") not in expected_ids or type(start) is not int or not 0 <= start < frame_count:
                raise ValueError(f"{mode} sampler emitted an out-of-subset/out-of-range sample")
            if branch not in ("uniform", "motion"):
                raise ValueError(f"{mode} trace contains an unknown branch")
            if mode == "uniform" and branch != "uniform":
                raise ValueError("Uniform arm used a motion branch")
            if mode == "motion_balanced" and branch == "motion" and start not in candidates:
                raise ValueError("Motion branch selected a start outside M")
            counts[branch] += 1
            if start in candidates:
                counts["sampled_from_M"] += 1
            counts["total"] += 1
    return {"run": run, "manifest": manifest, "report": report, "checkpoint": checkpoint,
            "state": state, "trace": trace, "sample_counts": counts}


def _phase_labels(bundle, episode_id):
    row = next(item for item in bundle["episodes"] if item["id"] == episode_id)
    trace_path = inside(Path(row["source_run"]) / "episodes" / f"{row['source_index']:03d}" / "trace.npz")
    with np.load(trace_path, allow_pickle=False) as source:
        if "phase" not in source:
            return ["unknown"] * row["frames"]
        phase_after = [value.decode() if isinstance(value, bytes) else str(value) for value in source["phase"]]
    if len(phase_after) != row["frames"]:
        raise ValueError("Phase trace length differs from the frozen train episode")
    return ["approach", *phase_after[:-1]]


def predict_arm(checkpoint, train_spec, dataset_path, bundle, subset):
    import torch
    inference_spec = TrainSpec(**{**train_spec, "device": "cpu"})
    data = ChunkDataset(dataset_path, "train", inference_spec.chunk_size, bundle=bundle,
                        episode_ids=subset["episode_ids"])
    state = checkpoint["state"]
    policy = model(inference_spec, bundle["task_contract"]["spec"]["image_size"])
    policy.load_state_dict(state["model"])
    policy.eval()
    starts = [(0, frame) for frame in range(subset["episodes"][subset["episode_ids"][0]]["frames"])]
    batch = data.batch(starts, "cpu")
    observations = {key: batch[key] for key in (
        "observation.state", "observation.images.cam_top", "observation.images.cam_side")}
    if set(observations) != {"observation.state", "observation.images.cam_top", "observation.images.cam_side"}:
        raise ValueError("Student inference inputs differ from the fixed observation contract")
    with torch.inference_mode():
        normalized_prediction = policy.predict_action_chunk(observations).detach().cpu().numpy()
    mean = np.asarray(bundle["stats"]["action"]["mean"], dtype=np.float64)
    std = np.asarray(bundle["stats"]["action"]["std"], dtype=np.float64)
    predictions_raw = normalized_prediction.astype(np.float64) * std + mean
    valid = (~batch["action_is_pad"].cpu().numpy().astype(bool))
    episode_id = subset["episode_ids"][0]
    target_actions = np.asarray(data.arrays[0]["action"], dtype=np.float64)
    phases = _phase_labels(bundle, episode_id)
    return prediction_rows(target_actions, predictions_raw, valid, phases=phases)


def phase_summaries(rows, threshold=.2):
    result = []
    phases = sorted({row["phase_before_action"] for row in rows if row["primary_0_3"]})
    for phase in phases:
        subset = [row for row in rows if row["primary_0_3"] and row["phase_before_action"] == phase]
        for axis in AXES:
            target = np.asarray([row[f"target_{axis}"] for row in subset], dtype=np.float64)
            raw = np.asarray([row[f"prediction_raw_{axis}"] for row in subset], dtype=np.float64)
            clip = np.asarray([row[f"prediction_clipped_{axis}"] for row in subset], dtype=np.float64)
            moving = np.abs(target) > threshold
            result.append({"phase_before": phase, "axis": axis, "n": len(subset),
                "moving_n": int(moving.sum()),
                "moving_mae_raw": float(np.abs(raw[moving] - target[moving]).mean()) if moving.any() else None,
                "moving_mae_clipped": float(np.abs(clip[moving] - target[moving]).mean()) if moving.any() else None})
    return result


def compare_sampling_arms(uniform_run, balanced_run, spec_path, out):
    spec_path, out = inside(spec_path), inside(out)
    spec = read_json(spec_path)
    validate_frozen_spec(spec)
    by_name = {arm["name"]: arm for arm in spec["arms"]}
    if set(by_name) != {"uniform", "motion_balanced"}:
        raise ValueError("Frozen spec must contain exactly the two sampling arms")
    arms = {
        "uniform": validate_run_artifacts(spec, by_name["uniform"], uniform_run),
        "motion_balanced": validate_run_artifacts(spec, by_name["motion_balanced"], balanced_run),
    }
    validate_training_specs(arms["uniform"]["manifest"]["identity"]["training"],
                            arms["motion_balanced"]["manifest"]["identity"]["training"])
    validate_arm_identities(arms["uniform"]["manifest"]["identity"],
                            arms["motion_balanced"]["manifest"]["identity"])
    validate_pair_budget(spec, {mode: arm["report"] for mode, arm in arms.items()})
    if arms["uniform"]["state"]["initial_digest"] != arms["motion_balanced"]["state"]["initial_digest"]:
        raise ValueError("Arm initial parameter hashes differ")
    dataset_path = inside(spec["dataset"]["path"])
    bundle_receipt = read_json(dataset_path / "bundle.json")
    bundle = bundle_receipt["payload"]
    if digest(bundle) != bundle_receipt["sha256"] or file_hash(dataset_path / "bundle.json") != spec["dataset"]["bundle_sha256"]:
        raise ValueError("Dataset bundle identity mismatch")
    if bundle.get("stats_from") != bundle.get("splits", {}).get("train") or len(bundle["stats_from"]) != 40:
        raise ValueError("Normalization statistics are not bound to the original 40 train members")
    if digest(bundle["stats"]) != spec["dataset"]["stats_sha256"]:
        raise ValueError("Train normalization statistics differ from frozen spec")
    subset_path = inside(spec["dataset"]["subset_manifest_path"])
    subset, subset_hash = verify_sampling_subset_manifest(
        subset_path, dataset_path, bundle,
        movement_threshold=spec["common_train_spec"]["movement_threshold"],
        movement_window=spec["common_train_spec"]["movement_window"])
    if subset_hash != spec["dataset"]["subset_manifest_sha256"]:
        raise ValueError("Subset manifest identity differs from frozen spec")
    arm_rows = {
        mode: predict_arm(arm, arm["manifest"]["identity"]["training"], dataset_path, bundle, subset)
        for mode, arm in arms.items()
    }
    metrics = {mode: summarize_rows(rows, threshold=spec["common_train_spec"]["movement_threshold"])
               for mode, rows in arm_rows.items()}
    gates = evaluate_gates(metrics["uniform"], metrics["motion_balanced"])
    candidate_count = len(subset["candidate_starts"][subset["episode_ids"][0]])
    frame_count = frozen_episode_frames(spec["dataset"])
    probability = float(spec["common_train_spec"]["motion_branch_probability"])
    sampling_probability_audit = {
        mode: sampling_probability_summary(mode, arm["sample_counts"], candidate_count,
                                           frame_count, probability)
        for mode, arm in arms.items()
    }
    teacher_ref = ROOT / "reports/learning_repair_20260923/diag_002/TEACHER_DIAGNOSTICS.json"
    baseline_ref = ROOT / "reports/sampling_validation_20260923/analysis_001/BASELINE.json"
    reconciliation_ref = ROOT / "reports/sampling_validation_20260923/analysis_001/EVIDENCE_RECONCILIATION.md"
    phase_aggregate = ROOT / "reports/sampling_validation_20260923/analysis_001/PHASE_AXIS_AGGREGATE.csv"
    result = {
        "schema_version": "sampling-comparison-v1", "status": "complete",
        "experiment_id": spec["experiment_id"], "spec_sha256": file_hash(spec_path),
        "dataset_bundle_sha256": file_hash(dataset_path / "bundle.json"),
        "subset_manifest_sha256": subset_hash,
        "candidate_starts_sha256": subset["candidate_starts_sha256"],
        "test_partition_used": False,
        "evaluation": {mode: metrics[mode] for mode in ("uniform", "motion_balanced")},
        "gates": gates,
        "sampled_start_counts": {mode: arm["sample_counts"] for mode, arm in arms.items()},
        "sampling_probability_audit": sampling_probability_audit,
        "comparison_script_sha256": file_hash(Path(__file__)),
        "teacher_frame_reference": {
            "baseline_path": baseline_ref.relative_to(ROOT).as_posix(),
            "baseline_sha256": file_hash(baseline_ref),
            "evidence_reconciliation_path": reconciliation_ref.relative_to(ROOT).as_posix(),
            "evidence_reconciliation_sha256": file_hash(reconciliation_ref),
            "diag_002_path": str(teacher_ref.relative_to(ROOT).as_posix()),
            "diag_002_sha256": file_hash(teacher_ref),
            "phase_aggregate_path": str(phase_aggregate.relative_to(ROOT).as_posix()),
            "phase_aggregate_sha256": file_hash(phase_aggregate),
        },
        "interpretation": "Development-only fixed-subset result; not student learning, closed-loop success, or generalization evidence.",
    }
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=False)
    try:
        prediction_fields = ["arm", "episode_id", "start_frame", "offset", "target_frame",
            "phase_before_action", "primary_0_3", "is_pad", *[f"target_{axis}" for axis in AXES],
            *[f"prediction_raw_{axis}" for axis in AXES], *[f"prediction_clipped_{axis}" for axis in AXES]]
        with (out / "PREDICTIONS.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=prediction_fields)
            writer.writeheader()
            episode_id = subset["episode_ids"][0]
            for mode, rows in arm_rows.items():
                for row in rows:
                    writer.writerow({"arm": mode, "episode_id": episode_id, **row})
        phase_rows = [{"arm": mode, **item} for mode, rows in arm_rows.items()
                      for item in phase_summaries(rows, threshold=spec["common_train_spec"]["movement_threshold"])]
        with (out / "PHASE_AXIS.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["arm", "phase_before", "axis", "n", "moving_n", "moving_mae_raw", "moving_mae_clipped"])
            writer.writeheader(); writer.writerows(phase_rows)
        write_json(out / "SAMPLING_COMPARISON.json", result)
    except Exception as exc:
        write_json(out / "FAILURE.json", {"type": type(exc).__name__, "message": str(exc)})
        raise
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uniform-run", required=True)
    parser.add_argument("--balanced-run", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    result = compare_sampling_arms(args.uniform_run, args.balanced_run, args.spec, args.out)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
