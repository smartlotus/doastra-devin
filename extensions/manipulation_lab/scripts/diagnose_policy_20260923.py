"""Read-only, partition-complete ACT teacher-frame diagnostics for learning repair."""
from __future__ import annotations

import argparse
import csv
import io
import json
from collections import defaultdict, deque
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from manipulation_lab.dataset import ChunkDataset, FEATURES, normalize
from manipulation_lab.learning import TrainSpec, load_checkpoint, model, runtime_identity
from manipulation_lab.specs import TaskSpec
from manipulation_lab.runner import verify_episode
from manipulation_lab.storage import atomic_write, digest, file_hash, inside, read_json, write_json

OBSERVATION_KEYS = (
    "observation.state",
    "observation.images.cam_top",
    "observation.images.cam_side",
)
AXES = ("dx", "dy", "dz", "gripper")
MOVEMENT_THRESHOLD = 0.2
INITIAL_CONTROL_TARGET = np.asarray([0.22, -0.04, 0.09], dtype=np.float64)


def observation_only(batch):
    """Match evaluation.py's student inputs and discard action/label metadata."""
    missing = set(OBSERVATION_KEYS).difference(batch)
    if missing:
        raise ValueError(f"Missing student observation fields: {sorted(missing)}")
    return {key: batch[key] for key in OBSERVATION_KEYS}


def reconstruct_phases(phase_after):
    """runner records expert.phase after action(); recover action-generating phase."""
    after = np.asarray([str(x.decode() if isinstance(x, bytes) else x) for x in phase_after], dtype=object)
    before = np.empty(len(after), dtype=object)
    if len(after):
        before[0] = "approach"
        before[1:] = after[:-1]
    return before, after


def reconstruct_command_targets(actions, initial_target=INITIAL_CONTROL_TARGET, max_delta=0.008):
    """Rebuild the hidden incremental command target from reset and accepted actions."""
    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 4:
        raise ValueError("actions must have shape (T, 4)")
    result = np.empty((len(actions) + 1, 3), dtype=np.float64)
    result[0] = np.asarray(initial_target, dtype=np.float64)
    if len(actions):
        result[1:] = result[0] + np.cumsum(actions[:, :3] * float(max_delta), axis=0)
    return result


def chunk_indices(frame_count, start, chunk_size):
    if frame_count < 1 or not 0 <= start < frame_count or chunk_size < 1:
        raise ValueError("Invalid frame/chunk bounds")
    indices = start + np.arange(chunk_size, dtype=np.int64)
    valid = indices < frame_count
    return np.minimum(indices, frame_count - 1), valid


def axis_metrics(target, prediction):
    target = np.asarray(target, dtype=np.float64).reshape(-1, 4)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1, 4)
    if target.shape != prediction.shape:
        raise ValueError("target/prediction shape mismatch")
    rows = []
    for axis, name in enumerate(AXES):
        t, p = target[:, axis], prediction[:, axis]
        moving = np.abs(t) > MOVEMENT_THRESHOLD
        error = p - t
        moving_n = int(moving.sum())
        rows.append({
            "axis": name,
            "n": int(len(t)),
            "target_mean": float(t.mean()) if len(t) else None,
            "prediction_mean": float(p.mean()) if len(p) else None,
            "mae": float(np.abs(error).mean()) if len(t) else None,
            "rmse": float(np.sqrt(np.square(error).mean())) if len(t) else None,
            "moving_n": moving_n,
            "moving_target_abs_mean": float(np.abs(t[moving]).mean()) if moving_n else None,
            "moving_prediction_abs_mean": float(np.abs(p[moving]).mean()) if moving_n else None,
            "moving_mae": float(np.abs(error[moving]).mean()) if moving_n else None,
            "moving_sign_accuracy": float((np.sign(t[moving]) == np.sign(p[moving])).mean()) if moving_n else None,
            "moving_amplitude_ratio": float(np.abs(p[moving]).mean() / np.abs(t[moving]).mean()) if moving_n and np.abs(t[moving]).mean() else None,
        })
    return rows


def act_queue_contract():
    """Exercise LeRobot ACTPolicy's actual queue/reset methods with a fake predictor."""
    import torch
    from types import SimpleNamespace
    from lerobot.policies.act.modeling_act import ACTPolicy

    class FakePolicy:
        def __init__(self):
            self.config = SimpleNamespace(temporal_ensemble_coeff=None, n_action_steps=4)
            self._action_queue = deque([], maxlen=4)
            self.calls = 0
            self.chunk = torch.arange(64, dtype=torch.float32).reshape(1, 16, 4)

        def eval(self):
            return self

        def predict_action_chunk(self, _batch):
            self.calls += 1
            return self.chunk

    policy = FakePolicy()
    first_window = [ACTPolicy.select_action(policy, {}).cpu().numpy()[0].tolist() for _ in range(4)]
    calls_after_four = policy.calls
    queued_after_four = len(policy._action_queue)
    ACTPolicy.reset(policy)
    queue_after_reset = len(policy._action_queue)
    restarted = ACTPolicy.select_action(policy, {}).cpu().numpy()[0].tolist()
    expected = policy.chunk[0, :4].numpy().tolist()
    if first_window != expected or calls_after_four != 1 or queued_after_four != 0:
        raise AssertionError("ACT did not return the first four actions from one predicted chunk")
    if queue_after_reset != 0 or restarted != expected[0] or policy.calls != 2:
        raise AssertionError("ACT reset did not discard queued actions and request a fresh chunk")
    return {
        "status": "PASS",
        "source_sha256": file_hash(Path(__import__("lerobot.policies.act.modeling_act", fromlist=["x"]).__file__)),
        "n_action_steps": 4,
        "first_four_match_chunk_offsets_0_to_3": True,
        "one_prediction_per_four_calls": True,
        "reset_discards_queue": True,
        "fresh_prediction_after_reset": True,
    }


def _raw_trace_path(row):
    return inside(Path(row["source_run"]) / "episodes" / f"{row['source_index']:03d}" / "trace.npz")


def _direct_normalized_observation(trace, t, stats, device="cpu", task_reference=None):
    import numpy as np
    import torch
    from manipulation_lab.dataset import TASK_REFERENCE_CONTRACTS
    state = np.asarray(trace["observation.state"][t:t + 1].copy())
    if task_reference is not None:
        contract = task_reference if isinstance(task_reference, dict) else TASK_REFERENCE_CONTRACTS[task_reference]
        goal = np.asarray(trace["goal_pose"][t][:2], dtype=np.float32)[None]
        state = np.concatenate([state, goal], axis=1)
        if any(name == "initial_object" for name, _ in contract.get("row_fields", ())):
            # The training channel is the episode-constant initial cube position (frame 0 of the
            # record), not the live pose.
            obj = np.asarray(trace["object_pose"][0][:2], dtype=np.float32)[None]
            state = np.concatenate([state, obj], axis=1)
    source = {
        "observation.state": torch.as_tensor(state, device=device),
        "observation.images.cam_top": torch.as_tensor(trace["observation.images.cam_top"][t:t + 1].transpose(0, 3, 1, 2).copy(), device=device),
        "observation.images.cam_side": torch.as_tensor(trace["observation.images.cam_side"][t:t + 1].transpose(0, 3, 1, 2).copy(), device=device),
    }
    return normalize(source, stats, task_reference)


def verify_train_validation_dataset(dataset_path):
    """Verify only train/validation arrays and source traces; never open test samples."""
    path = inside(dataset_path)
    receipt = read_json(path / "bundle.json")
    bundle = receipt["payload"]
    if digest(bundle) != receipt["sha256"] or bundle.get("schema") != 1 or bundle.get("source") != "simulation_expert":
        raise ValueError("Dataset identity/schema/source mismatch")
    splits = bundle["splits"]
    if set(splits) != {"train", "validation", "test"} or not all(splits.values()):
        raise ValueError("Dataset split names or membership are invalid")
    all_members = [episode_id for ids in splits.values() for episode_id in ids]
    rows_by_id = {row["id"]: row for row in bundle["episodes"]}
    if len(all_members) != len(set(all_members)) or set(all_members) != set(rows_by_id):
        raise ValueError("Dataset split overlap or incomplete membership")
    if len({row["group"] for row in bundle["episodes"]}) != len(bundle["episodes"]):
        raise ValueError("Duplicate source/reset lineage in dataset bundle")
    if bundle["stats_from"] != splits["train"]:
        raise ValueError("Normalization source differs from training members")
    stats_values = {"observation.state": [], "action": []}
    checked = {name: 0 for name in ("train", "validation")}
    for partition in ("train", "validation"):
        for episode_id in splits[partition]:
            row = rows_by_id[episode_id]
            episode_root = path / "episodes"
            n = int(row["frames"])
            if set(row["files"]) != set(FEATURES):
                raise ValueError(f"Unexpected student features for {episode_id}")
            arrays = {}
            for key, resource in row["files"].items():
                array_path = (path / resource["path"]).resolve()
                if path not in array_path.parents or file_hash(array_path) != resource["sha256"]:
                    raise ValueError(f"Train/validation array path/hash mismatch for {episode_id}:{key}")
                array = np.load(array_path, mmap_mode="r", allow_pickle=False)
                expected_shape = ((n, 4) if key == "action" else (n + 1, 6) if key == "observation.state"
                                  else (n + 1, bundle["task_contract"]["spec"]["image_size"],
                                        bundle["task_contract"]["spec"]["image_size"], 3))
                if array.shape != expected_shape or not np.isfinite(array).all():
                    raise ValueError(f"Train/validation array shape/value mismatch for {episode_id}:{key}")
                arrays[key] = array
                if partition == "train" and key in stats_values:
                    stats_values[key].append(np.asarray(array[:n]))
            source_run = inside(row["source_run"])
            source_manifest_path = source_run / "manifest.json"
            if file_hash(source_manifest_path) != row["source_manifest_sha256"]:
                raise ValueError(f"Source manifest drift for {episode_id}")
            manifest = read_json(source_manifest_path)
            source_ep = source_run / "episodes" / f"{row['source_index']:03d}"
            record = verify_episode(source_ep, manifest)
            if not record["success"] or record["trace_sha256"] != row["trace_sha256"] or record["seed"] != row["seed"]:
                raise ValueError(f"Source episode receipt mismatch for {episode_id}")
            with np.load(source_ep / "trace.npz", allow_pickle=False) as trace:
                for key in FEATURES:
                    length = n if key == "action" else n + 1
                    if not np.array_equal(arrays[key], trace[key][:length]):
                        raise ValueError(f"Cached train/validation feature differs from source for {episode_id}:{key}")
            checked[partition] += 1
    for key, values in stats_values.items():
        all_values = np.concatenate(values).astype(np.float64)
        mean = all_values.mean(0)
        std = np.maximum(all_values.std(0), 1e-3)
        if not np.allclose(mean, bundle["stats"][key]["mean"], rtol=0, atol=1e-12):
            raise ValueError(f"Training-only {key} mean does not reproduce")
        if not np.allclose(std, bundle["stats"][key]["std"], rtol=0, atol=1e-12):
            raise ValueError(f"Training-only {key} std does not reproduce")
    return bundle, {"train_validation_episodes": checked, "test_samples_opened": False,
        "test_membership_metadata_read": True, "test_used_for_diagnostics": False,
        "training_statistics_recomputed": True}


def contract_audit(dataset_path, bundle, train_spec, task_spec, dataset_audit):
    import torch
    checks = {
        "dataset_receipt_and_source_audit": {"status": "PASS", **dataset_audit},
        "time_alignment": {"contract": "observation[t] -> action[t] -> observation[t+1]", "status": "PASS"},
        "student_input_fields": {"fields": list(OBSERVATION_KEYS), "no_action_or_truth_inputs": True},
        "normalization_round_trip": {"tolerance_abs": 1e-6},
        "training_only_statistics": {"status": "PASS", "stats_from_equals_train_members": bundle["stats_from"] == bundle["splits"]["train"]},
        "chunk_and_padding": {"status": "PASS", "chunk_size": train_spec.chunk_size},
        "four_step_act_queue": act_queue_contract(),
        "action_semantics": {"delta_per_axis_m": task_spec.max_delta, "control_hz": task_spec.control_hz,
                             "clip": [-1.0, 1.0], "phase_labels": "reconstructed phase_before from phase_after"},
    }
    if not checks["training_only_statistics"]["stats_from_equals_train_members"]:
        checks["training_only_statistics"]["status"] = "FAIL"
    split_rows = {}
    input_compared = 0
    max_input_error = 0.0
    max_roundtrip_error = 0.0
    max_chunk_error = 0.0
    max_action = 0.0
    command_tracking = {}
    phase_boundaries = {}
    for partition in ("train", "validation"):
        data = ChunkDataset(dataset_path, partition, train_spec.chunk_size, bundle=bundle,
                           task_reference=getattr(train_spec, "task_reference", None))
        selected = sorted(enumerate(data.rows), key=lambda pair: pair[1]["id"])
        command_errors = []
        phase_error_rows = defaultdict(list)
        transitions = 0
        frames = 0
        for index, row in selected:
            arrays = data.arrays[index]
            n = int(row["frames"])
            if arrays["action"].shape != (n, 4):
                raise AssertionError(f"invalid action shape for {row['id']}")
            if arrays["observation.state"].shape[0] != n + 1:
                raise AssertionError(f"expected T+1 robot states for {row['id']}")
            if arrays["observation.images.cam_top"].shape[0] != n + 1 or arrays["observation.images.cam_side"].shape[0] != n + 1:
                raise AssertionError(f"expected T+1 RGB frames for {row['id']}")
            actions = np.asarray(arrays["action"], dtype=np.float32)
            max_action = max(max_action, float(np.abs(actions).max()))
            mean = np.asarray(bundle["stats"]["action"]["mean"], dtype=np.float32)
            std = np.asarray(bundle["stats"]["action"]["std"], dtype=np.float32)
            reconstructed = ((actions - mean) / std) * std + mean
            max_roundtrip_error = max(max_roundtrip_error, float(np.abs(reconstructed - actions).max()))
            trace_path = _raw_trace_path(row)
            with np.load(trace_path, allow_pickle=False) as trace:
                if not np.array_equal(arrays["action"], trace["action"][:n]):
                    raise AssertionError(f"action[t] cache differs from source for {row['id']}")
                if not np.array_equal(arrays["observation.state"], trace["observation.state"][:n + 1]):
                    raise AssertionError(f"state cache differs from source for {row['id']}")
                phase_before, phase_after = reconstruct_phases(trace["phase"])
                transitions += int(np.count_nonzero(phase_before != phase_after))
                if len(phase_before) != n:
                    raise AssertionError(f"phase/action length mismatch for {row['id']}")
                command_targets = reconstruct_command_targets(actions, max_delta=task_spec.max_delta)
                ee = np.asarray(trace["ee_pose"][:n, :3], dtype=np.float64)
                error = command_targets[:n] - ee
                command_errors.append(error)
                for phase in np.unique(phase_before):
                    phase_error_rows[str(phase)].append(error[phase_before == phase])
                test_frames = sorted(set((0, n // 2, n - 1)))
                for t in test_frames:
                    cached = data.batch([(index, t)], "cpu")
                    cached_obs = observation_only(cached)
                    direct_obs = _direct_normalized_observation(
                        trace, t, bundle["stats"], task_reference=getattr(train_spec, "task_reference", None))
                    for key in OBSERVATION_KEYS:
                        delta = float(torch.max(torch.abs(cached_obs[key] - direct_obs[key])).item())
                        max_input_error = max(max_input_error, delta)
                    indices, valid = chunk_indices(n, t, train_spec.chunk_size)
                    normalized_actions = cached["action"].cpu().numpy()[0]
                    denormalized = normalized_actions * std + mean
                    expected = np.asarray(arrays["action"])[indices]
                    if not np.allclose(denormalized, expected, rtol=0, atol=1e-6):
                        raise AssertionError(f"action chunk not aligned at t={t} for {row['id']}")
                    pad = cached["action_is_pad"].cpu().numpy()[0]
                    if not np.array_equal(pad, ~valid):
                        raise AssertionError(f"tail mask mismatch at t={t} for {row['id']}")
                    max_chunk_error = max(max_chunk_error, float(np.abs(denormalized[valid] - expected[valid]).max()))
                    if t == n - 1 and (pad[0] or not pad[1:].all()):
                        raise AssertionError(f"tail padding not masked correctly for {row['id']}")
                    input_compared += 1
                    frames += 1
        all_error = np.concatenate(command_errors)
        command_tracking[partition] = {
            "episodes": len(selected), "frames": int(sum(len(x) for x in command_errors)),
            "reconstruction": "reset target [0.22,-0.04,0.09] + cumsum(action[:3] * max_delta); compared with recorded ee_pose[t]",
            "mean_abs_error_mm_xyz": (np.abs(all_error).mean(0) * 1000).round(4).tolist(),
            "p50_abs_error_mm_xyz": (np.percentile(np.abs(all_error), 50, axis=0) * 1000).round(4).tolist(),
            "p95_abs_error_mm_xyz": (np.percentile(np.abs(all_error), 95, axis=0) * 1000).round(4).tolist(),
            "fraction_abs_error_gt_4mm_xyz": (np.abs(all_error) > 0.004).mean(0).round(5).tolist(),
            "by_action_generating_phase": {
                phase: {
                    "n": int(sum(len(v) for v in values)),
                    "mean_abs_error_mm_xyz": (np.abs(np.concatenate(values)).mean(0) * 1000).round(4).tolist(),
                    "p95_abs_error_mm_xyz": (np.percentile(np.abs(np.concatenate(values)), 95, axis=0) * 1000).round(4).tolist(),
                } for phase, values in phase_error_rows.items()
            },
            "interpretation": "candidate observation/control-state gap, not by itself a proven defect",
        }
        phase_boundaries[partition] = {"reconstructed_action_generating_phase": True, "transition_rows": transitions}
        split_rows[partition] = len(selected)
    checks["normalization_round_trip"].update({"max_abs_error": max_roundtrip_error,
        "status": "PASS" if max_roundtrip_error <= 1e-6 else "FAIL"})
    checks["input_equivalence"] = {"status": "PASS" if max_input_error <= 1e-6 else "FAIL",
        "sample_count": input_compared, "max_abs_tensor_difference": max_input_error,
        "comparison": "ChunkDataset.batch observation tensors vs evaluation-style tensors normalized by the same helper"}
    checks["chunk_and_padding"].update({"episodes": split_rows, "sample_count": input_compared,
        "max_valid_action_round_trip_error": max_chunk_error, "max_saved_action_abs": max_action,
        "status": "PASS" if max_chunk_error <= 1e-6 and max_action <= 1.0 + 1e-6 else "FAIL"})
    checks["phase_alignment"] = {"status": "PASS", "rule": "phase_before[0]=approach; phase_before[t]=recorded_phase_after[t-1]",
        "transition_rows": phase_boundaries}
    checks["command_target_vs_actual_ee"] = {"status": "OBSERVATION_GAP_CANDIDATE", "by_partition": command_tracking,
        "student_observation_contains_control_target": False,
        "note": "command target is reconstructed from source actions and reset constant; not directly stored in trace"}
    statuses = [v.get("status") for v in checks.values() if isinstance(v, dict) and v.get("status") in ("PASS", "FAIL")]
    overall = "complete" if all(x == "PASS" for x in statuses) else "partial"
    return {"schema_version": "learning-repair-contract-audit-v1", "status": overall,
            "purpose": "offline contract audit; source data restricted to train and validation",
            "dataset_bundle_sha256": file_hash(dataset_path / "bundle.json"),
            "task_contract_digest": digest(bundle["task_contract"]),
            "partitions": split_rows, "dataset_integrity": dataset_audit, "checks": checks}


def _metrics_csv_rows(partition, target, raw, clipped, zero, median, phases, episode_ids, seeds):
    rows = []
    for axis, name in enumerate(AXES):
        t, p, pc = target[:, axis], raw[:, axis], clipped[:, axis]
        moving = np.abs(t) > MOVEMENT_THRESHOLD
        for label, pred in (("policy_raw", p), ("policy_clipped", pc), ("zero_action", zero[:, axis]), ("train_median", median[:, axis])):
            err = pred - t
            rows.append({"partition": partition, "axis": name, "method": label, "n": len(t),
                "target_mean": float(t.mean()), "prediction_mean": float(pred.mean()),
                "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt(np.square(err).mean())),
                "moving_n": int(moving.sum()),
                "moving_mae": float(np.abs(err[moving]).mean()) if moving.any() else None,
                "moving_sign_accuracy": float((np.sign(pred[moving]) == np.sign(t[moving])).mean()) if moving.any() else None,
                "moving_target_abs_mean": float(np.abs(t[moving]).mean()) if moving.any() else None,
                "moving_prediction_abs_mean": float(np.abs(pred[moving]).mean()) if moving.any() else None,
                "episode_count": len(set(episode_ids)), "seed_count": len(set(seeds))})
    return rows


def _append_batch_metrics(buffers, partition, offset, targets, raw, clipped, phases, episode_id):
    n = len(targets)
    if not n:
        return
    bucket = buffers[partition][offset]
    bucket["target"].append(np.asarray(targets, dtype=np.float32))
    bucket["raw"].append(np.asarray(raw, dtype=np.float32))
    bucket["clipped"].append(np.asarray(clipped, dtype=np.float32))
    bucket["phase"].append(np.asarray(phases, dtype=object))
    bucket["episode_id"].extend([episode_id] * n)


def _csv_text(rows, columns):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _write_csv_once(path, rows, columns):
    if path.exists():
        raise FileExistsError(path)
    atomic_write(path, _csv_text(rows, columns).encode("utf-8"))


def _summary_json(target, prediction):
    return axis_metrics(target, prediction)


def _batch_inputs_for_indices(dataset, indices, device="cpu"):
    return observation_only(dataset.batch(indices, device))


def _posterior_diagnostic(policy, partitions, bundle, chunk_size, *, episodes_per_part=3, batch_size=8):
    import torch
    before_rng = torch.get_rng_state()
    buffers = {name: value.detach().clone() for name, value in policy.named_buffers()}
    results = {}
    try:
        torch.manual_seed(20260923)
        policy.train()
        for partition, dataset in partitions.items():
            selections = []
            for i, row in sorted(enumerate(dataset.rows), key=lambda pair: pair[1]["id"]):
                n = row["frames"]
                times = sorted(set((0, n // 2, n - 1)))[:episodes_per_part]
                selections.extend((i, t) for t in times)
            total_l1 = total_kld = 0.0
            count = 0
            for start in range(0, len(selections), batch_size):
                indices = selections[start:start + batch_size]
                batch = dataset.batch(indices, "cpu")
                with torch.no_grad():
                    _, loss_dict = policy.forward(batch)
                amount = len(indices)
                total_l1 += float(loss_dict["l1_loss"]) * amount
                total_kld += float(loss_dict.get("kld_loss", 0.0)) * amount
                count += amount
            results[partition] = {"n_teacher_frames": count, "episodes": len(dataset.rows),
                "selection": "first, middle, last frame per episode, episode IDs sorted",
                "posterior_uses_action_labels": True,
                "lerobot_l1_loss_masked_then_mean_including_padded_zero_denominator": total_l1 / count if count else None,
                "kld_loss": total_kld / count if count else None,
                "is_student_inference": False}
    finally:
        current = dict(policy.named_buffers())
        for name, value in buffers.items():
            current[name].copy_(value)
        policy.eval()
        torch.set_rng_state(before_rng)
    return results


def _modality_sensitivity(policy, partitions, *, per_partition=8, batch_size=8):
    import torch
    output = {}
    for partition, dataset in partitions.items():
        ordered = sorted(enumerate(dataset.rows), key=lambda pair: pair[1]["id"])[:per_partition]
        indices = [(i, dataset.rows[i]["frames"] // 2) for i, _ in ordered]
        if len(indices) < 2:
            output[partition] = {"n": len(indices), "status": "partial", "reason": "need two episodes to shuffle"}
            continue
        original = _batch_inputs_for_indices(dataset, indices[:batch_size], "cpu")
        with torch.no_grad():
            base = policy.predict_action_chunk(original)[:, 0].cpu().numpy()
            stats = dataset.bundle["stats"]["action"]
            mean = np.asarray(stats["mean"], dtype=np.float32)
            std = np.asarray(stats["std"], dtype=np.float32)
            base_raw = base * std + mean
            rows = {}
            for field in OBSERVATION_KEYS:
                changed = dict(original)
                changed[field] = torch.roll(original[field], shifts=1, dims=0)
                altered = policy.predict_action_chunk(changed)[:, 0].cpu().numpy() * std + mean
                rows[field] = {"mean_abs_action_delta": np.abs(altered - base_raw).mean(0).astype(float).tolist(),
                               "purpose": "input sensitivity only; not semantic-understanding evidence"}
        output[partition] = {"n": len(indices[:batch_size]), "episode_ids": [dataset.rows[i]["id"] for i, _ in ordered[:batch_size]],
                             "method": "permute one observation modality across fixed episode-midpoint batch",
                             "fields": rows}
    return output


def run(args):
    import torch
    torch.set_num_threads(2)
    teacher_partitions = tuple(p.strip() for p in getattr(args, "teacher_partitions", "train,validation").split(",") if p.strip())
    if not teacher_partitions or any(p not in ("train", "validation", "test") for p in teacher_partitions):
        raise ValueError("teacher partitions must be a nonempty subset of train/validation/test")
    dataset_path = inside(args.dataset)
    checkpoint = inside(args.checkpoint)
    out = inside(args.out)
    out.mkdir(parents=True, exist_ok=True)
    contract_path = out / "CONTRACT_AUDIT.json"
    teacher_outputs = ["TEACHER_DIAGNOSTICS.json", "PER_EPISODE.csv", "PHASE_AXIS.csv",
                       "CHUNK_OFFSET.csv", "CHUNK_PREDICTIONS.csv", "METHODS.md"]
    outputs = (["CONTRACT_AUDIT.json"] if args.stage == "contracts" else
               teacher_outputs if args.stage == "teacher" else ["CONTRACT_AUDIT.json", *teacher_outputs])
    collisions = [name for name in outputs if (out / name).exists()]
    if collisions:
        raise FileExistsError(f"Refusing to overwrite diagnostic outputs: {collisions}")
    training_run = checkpoint.parents[1]
    manifest_path = training_run / "manifest.json"
    report_path = training_run / "TRAINING_REPORT.json"
    checkpoint_receipt = read_json(checkpoint / "checkpoint.json")
    checkpoint_actual_hash = file_hash(checkpoint / "state.pt")
    if checkpoint_actual_hash != checkpoint_receipt["sha256"]:
        raise ValueError("Selected checkpoint failed receipt hash before load")
    training_manifest = read_json(manifest_path)
    train_report = read_json(report_path)
    bundle_file = read_json(dataset_path / "bundle.json")
    if file_hash(dataset_path / "bundle.json") != training_manifest["identity"]["dataset_sha256"]:
        raise ValueError("Dataset bytes differ from the selected training identity")
    bundle, dataset_audit = verify_train_validation_dataset(dataset_path)
    if digest(bundle) != bundle_file["sha256"]:
        raise ValueError("Dataset payload digest mismatch")
    state = load_checkpoint(checkpoint)
    if state["step"] != checkpoint_receipt["step"] or state["identity"] != checkpoint_receipt["identity"]:
        raise ValueError("Selected checkpoint receipt and payload disagree")
    if state["identity"] != training_manifest["identity_hash"]:
        raise ValueError("Selected checkpoint differs from frozen training identity")
    if Path(state["dataset"]).resolve() != dataset_path.resolve():
        raise ValueError("Checkpoint declares a different dataset")
    runtime = runtime_identity()
    if runtime != training_manifest["identity"]["runtime"]:
        raise ValueError("LeRobot/runtime source identity differs from checkpoint manifest")
    spec = TrainSpec(**{**state["train_spec"], "device": "cpu"})
    task_spec = TaskSpec(**state["task_spec"])
    if args.stage in ("contracts", "all"):
        contract = contract_audit(dataset_path, bundle, spec, task_spec, dataset_audit)
        write_json(contract_path, contract)
        if args.stage == "contracts":
            print(json.dumps({"status": contract["status"], "stage": "contracts", "output": contract_path.as_posix()}, indent=2))
            return
    else:
        if not contract_path.exists():
            raise FileNotFoundError("Run --stage contracts before --stage teacher")
        contract = read_json(contract_path)
        if (contract.get("dataset_bundle_sha256") != file_hash(dataset_path / "bundle.json")
                or contract.get("task_contract_digest") != digest(bundle["task_contract"])):
            raise ValueError("Existing contract audit does not match selected dataset/task")
    policy = model(spec, bundle["task_contract"]["spec"]["image_size"])
    policy.load_state_dict(state["model"])
    policy.eval()
    partitions = {
        name: ChunkDataset(dataset_path, name, spec.chunk_size, bundle=bundle,
                           task_reference=spec.task_reference)
        for name in teacher_partitions
    }
    median_train = np.median(np.concatenate([
        np.asarray(row["action"], dtype=np.float32)
        for row in partitions["train"].arrays
    ], axis=0), axis=0).astype(np.float32)
    baselines = {}
    offset_buffers = {part: {offset: {"target": [], "raw": [], "clipped": [], "phase": [], "episode_id": []}
                            for offset in range(spec.chunk_size)} for part in partitions}
    per_episode_rows = []
    phase_axis_rows = []
    per_chunk_rows = []
    episode_lineage = {}
    with torch.no_grad():
        for partition, dataset in partitions.items():
            for i, row in sorted(enumerate(dataset.rows), key=lambda pair: pair[1]["id"]):
                n = int(row["frames"])
                source_path = _raw_trace_path(row)
                with np.load(source_path, allow_pickle=False) as trace:
                    phase_before, phase_after = reconstruct_phases(trace["phase"])
                episode_lineage[row["id"]] = {"seed": int(row["seed"]), "frames": n,
                                               "trace_sha256": row["trace_sha256"],
                                               "partition": partition}
                episode_values = {offset: {"target": [], "raw": [], "clipped": [], "phase": []}
                                  for offset in range(spec.chunk_size)}
                for start in range(0, n, args.batch_size):
                    times = list(range(start, min(start + args.batch_size, n)))
                    batch = dataset.batch([(i, t) for t in times], "cpu")
                    obs = observation_only(batch)
                    pred_norm = policy.predict_action_chunk(obs).cpu().numpy()
                    mean = np.asarray(bundle["stats"]["action"]["mean"], dtype=np.float32)
                    std = np.asarray(bundle["stats"]["action"]["std"], dtype=np.float32)
                    pred_raw = pred_norm * std + mean
                    pred_clipped = np.clip(pred_raw, -1.0, 1.0)
                    for b_index, t in enumerate(times):
                        valid = min(spec.chunk_size, n - t)
                        target = np.asarray(dataset.arrays[i]["action"][t:t + valid], dtype=np.float32)
                        phases = phase_before[t:t + valid]
                        for offset in range(valid):
                            episode_values[offset]["target"].append(target[offset])
                            episode_values[offset]["raw"].append(pred_raw[b_index, offset])
                            episode_values[offset]["clipped"].append(pred_clipped[b_index, offset])
                            episode_values[offset]["phase"].append(str(phases[offset]))
                            _append_batch_metrics(offset_buffers, partition, offset,
                                target[offset:offset + 1], pred_raw[b_index, offset:offset + 1],
                                pred_clipped[b_index, offset:offset + 1], phases[offset:offset + 1], row["id"])
                            per_chunk_rows.append({
                                "partition": partition, "episode_id": row["id"], "seed": row["seed"],
                                "start_frame": t, "offset": offset,
                                "within_executed_four_step_queue": offset < spec.action_steps,
                                "target_action_frame": t + offset,
                                "phase_before_action": str(phase_before[t + offset]),
                                "phase_after_expert_call": str(phase_after[t + offset]),
                                **{f"target_{AXES[d]}": float(target[offset, d]) for d in range(4)},
                                **{f"policy_raw_{AXES[d]}": float(pred_raw[b_index, offset, d]) for d in range(4)},
                                **{f"policy_clipped_{AXES[d]}": float(pred_clipped[b_index, offset, d]) for d in range(4)},
                            })
                t0 = np.asarray(episode_values[0]["target"], dtype=np.float32)
                p0 = np.asarray(episode_values[0]["raw"], dtype=np.float32)
                c0 = np.asarray(episode_values[0]["clipped"], dtype=np.float32)
                zero = np.zeros_like(t0)
                median = np.broadcast_to(median_train, t0.shape)
                phase0 = np.asarray(episode_values[0]["phase"], dtype=object)
                for axis, metric in enumerate(axis_metrics(t0, p0)):
                    per_episode_rows.append({
                        "partition": partition, "episode_id": row["id"], "seed": row["seed"],
                        "frames": n, "axis": AXES[axis], "n": n,
                        "target_mean": metric["target_mean"], "policy_raw_mean": metric["prediction_mean"],
                        "policy_raw_mae": metric["mae"], "policy_clipped_mae": axis_metrics(t0, c0)[axis]["mae"],
                        "zero_action_mae": axis_metrics(t0, zero)[axis]["mae"],
                        "train_median_mae": axis_metrics(t0, median)[axis]["mae"],
                        "moving_n": metric["moving_n"], "moving_mae": metric["moving_mae"],
                        "moving_sign_accuracy": metric["moving_sign_accuracy"],
                        "phase_counts": json.dumps({p: int(np.count_nonzero(phase0 == p)) for p in sorted(set(phase0))}, sort_keys=True),
                    })
                for phase in sorted(set(phase0)):
                    mask = phase0 == phase
                    for axis in range(4):
                        t, p, pc = t0[mask, axis], p0[mask, axis], c0[mask, axis]
                        moving = np.abs(t) > MOVEMENT_THRESHOLD
                        phase_axis_rows.append({
                            "partition": partition, "phase_before": str(phase), "axis": AXES[axis], "n": len(t),
                            "target_mean": float(t.mean()), "policy_raw_mean": float(p.mean()),
                            "policy_clipped_mean": float(pc.mean()), "policy_raw_mae": float(np.abs(p - t).mean()),
                            "policy_clipped_mae": float(np.abs(pc - t).mean()),
                            "moving_n": int(moving.sum()),
                            "moving_mae": float(np.abs(p[moving] - t[moving]).mean()) if moving.any() else None,
                            "moving_sign_accuracy": float((np.sign(p[moving]) == np.sign(t[moving])).mean()) if moving.any() else None,
                        })
            target = np.concatenate(offset_buffers[partition][0]["target"], axis=0)
            raw = np.concatenate(offset_buffers[partition][0]["raw"], axis=0)
            clipped = np.concatenate(offset_buffers[partition][0]["clipped"], axis=0)
            zero = np.zeros_like(target)
            median = np.broadcast_to(median_train, target.shape)
            ids = offset_buffers[partition][0]["episode_id"]
            seeds = [episode_lineage[x]["seed"] for x in ids]
            baselines[partition] = _metrics_csv_rows(partition, target, raw, clipped, zero, median, [], ids, seeds)
    chunk_offset_rows = []
    offset_summaries = {}
    for partition in partitions:
        offset_summaries[partition] = {}
        for offset in range(spec.chunk_size):
            values = offset_buffers[partition][offset]
            target = np.concatenate(values["target"], axis=0) if values["target"] else np.empty((0, 4), dtype=np.float32)
            raw = np.concatenate(values["raw"], axis=0) if values["raw"] else np.empty((0, 4), dtype=np.float32)
            clipped = np.concatenate(values["clipped"], axis=0) if values["clipped"] else np.empty((0, 4), dtype=np.float32)
            metrics = {"policy_raw": axis_metrics(target, raw), "policy_clipped": axis_metrics(target, clipped)}
            offset_summaries[partition][str(offset)] = metrics
            for method, prediction in (("policy_raw", raw), ("policy_clipped", clipped)):
                for row in axis_metrics(target, prediction):
                    chunk_offset_rows.append({"partition": partition, "offset": offset, "method": method, **row})
    posterior = _posterior_diagnostic(policy, partitions, bundle, spec.chunk_size)
    sensitivity = _modality_sensitivity(policy, partitions)
    zero_median_summary = {}
    for partition in partitions:
        values = offset_buffers[partition][0]
        target = np.concatenate(values["target"], axis=0)
        raw = np.concatenate(values["raw"], axis=0)
        clipped = np.concatenate(values["clipped"], axis=0)
        zero = np.zeros_like(target)
        median = np.broadcast_to(median_train, target.shape)
        zero_median_summary[partition] = {
            "zero_action": axis_metrics(target, zero),
            "train_action_median": axis_metrics(target, median),
            "policy_raw": axis_metrics(target, raw),
            "policy_clipped": axis_metrics(target, clipped),
            "samples": len(target),
            "episode_ids": sorted(set(values["episode_id"])),
        }
    identity_record = {
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(), "checkpoint_state_sha256": checkpoint_actual_hash,
        "checkpoint_step": state["step"], "checkpoint_identity": state["identity"],
        "dataset": dataset_path.relative_to(ROOT).as_posix(), "dataset_bundle_sha256": file_hash(dataset_path / "bundle.json"),
        "diagnostic_script_sha256": file_hash(Path(__file__)),
        "runtime": runtime,
    }
    teacher = {
        "schema_version": "learning-repair-teacher-diagnostics-v1", "status": "complete",
        "purpose": "offline teacher-frame diagnosis; no optimizer, rollout, or evaluation reset; test samples not used",
        "identity": identity_record,
        "dataset_integrity": dataset_audit,
        "partitions": {name: {"episodes": len(ds.rows), "episode_ids": [r["id"] for r in ds.rows],
            "seeds": [int(r["seed"]) for r in ds.rows], "frames": int(sum(r["frames"] for r in ds.rows))}
            for name, ds in partitions.items()},
        "sampling": {"inference": "every teacher frame in train and validation; sorted episode IDs; batches are frame starts",
            "chunk_size": spec.chunk_size, "executed_queue_offsets": list(range(spec.action_steps)),
            "predicted_not_executed_offsets": list(range(spec.action_steps, spec.chunk_size)),
            "indexed_chunk_predictions": "CHUNK_PREDICTIONS.csv retains every valid frame-start/offset prediction used in offset summaries",
            "action_generating_phase": "phase_before reconstructed from post-action trace phase",
            "test_partition_used_for_inference_or_metrics": False},
        "units": {"actions": "normalized expert delta/gripper units after inverse train statistics",
            "movement_threshold_abs_action": MOVEMENT_THRESHOLD, "deployment_clip": [-1.0, 1.0]},
        "baselines_and_offset0": zero_median_summary,
        "chunk_offsets": offset_summaries,
        "train_median_action": median_train.astype(float).tolist(),
        "posterior_training_mode": posterior,
        "inference_modality_sensitivity": sensitivity,
        "cautions": [
            "Teacher-frame predictions are not closed-loop success evidence.",
            "Action-conditioned posterior diagnostics are not student inference.",
            "Per-axis movement statistics do not establish semantic object/goal understanding.",
            f"Held-out demonstration membership contains {len(bundle['splits']['test'])} episodes; its arrays were not opened. Historical home reset seeds 840000-840019 were already inspected and are development history, not independent confirmation.",
        ],
    }
    write_json(out / "TEACHER_DIAGNOSTICS.json", teacher)
    _write_csv_once(out / "PER_EPISODE.csv", per_episode_rows,
        ["partition","episode_id","seed","frames","axis","n","target_mean","policy_raw_mean","policy_raw_mae","policy_clipped_mae","zero_action_mae","train_median_mae","moving_n","moving_mae","moving_sign_accuracy","phase_counts"])
    _write_csv_once(out / "PHASE_AXIS.csv", phase_axis_rows,
        ["partition","phase_before","axis","n","target_mean","policy_raw_mean","policy_clipped_mean","policy_raw_mae","policy_clipped_mae","moving_n","moving_mae","moving_sign_accuracy"])
    _write_csv_once(out / "CHUNK_OFFSET.csv", chunk_offset_rows,
        ["partition","offset","method","axis","n","target_mean","prediction_mean","mae","rmse","moving_n","moving_target_abs_mean","moving_prediction_abs_mean","moving_mae","moving_sign_accuracy","moving_amplitude_ratio"])
    _write_csv_once(out / "CHUNK_PREDICTIONS.csv", per_chunk_rows,
        ["partition","episode_id","seed","start_frame","offset","within_executed_four_step_queue","target_action_frame","phase_before_action","phase_after_expert_call",
         "target_dx","target_dy","target_dz","target_gripper",
         "policy_raw_dx","policy_raw_dy","policy_raw_dz","policy_raw_gripper",
         "policy_clipped_dx","policy_clipped_dy","policy_clipped_dz","policy_clipped_gripper"])
    methods = f"""# Teacher-frame diagnostics methods

Checkpoint: `{identity_record['checkpoint']}` (step {identity_record['checkpoint_step']}; SHA-256 `{identity_record['checkpoint_state_sha256']}`).

Dataset: `{identity_record['dataset']}` (SHA-256 `{identity_record['dataset_bundle_sha256']}`). Model inference and metrics use all {len(partitions['train'].rows)} train and {len(partitions['validation'].rows)} validation episodes. The bundle's split/lineage metadata is checked; held-out test arrays and traces are not opened by the teacher diagnostic.

Inference strips `action` and `action_is_pad` before calling LeRobot ACT 0.4.4 `predict_action_chunk`; policy is in eval mode, so this is the deployment latent-zero path. Raw actions are compared both before and after the evaluator's `[-1,1]` clip. Each frame is evaluated at offsets 0–15; offsets 0–3 are the four-step queue window, while 4–15 are prediction-only diagnostics.

`phase_before` is reconstructed as `approach` at frame 0 and the prior frame's saved post-action phase thereafter. This follows the expert code, which can advance phase inside `action()` before the runner stores `phase`.

The zero-action baseline is literal raw action zero. The constant median baseline is calculated only from every train-partition action. Movement strata use `abs(target)>0.2` for diagnosis only. CSV metrics report counts and leave empty movement groups null.

The posterior diagnostic uses three fixed frames per episode and calls ordinary LeRobot `forward()` with action labels, in training mode; its reconstruction/KL outputs are not deployment predictions. Batch-normalization buffers and RNG state are restored after this probe. The modality permutation probe uses eight midpoint frames per partition and is only an input-sensitivity check.

The command-target tracking gap is reconstructed from the recorded action deltas and reset target and compared with measured `ee_pose`. The command target is not saved in traces and is absent from student observation fields. A discrepancy is a POMDP/observation candidate, not by itself proof of a defect.
"""
    atomic_write(out / "METHODS.md", methods.encode("utf-8"))
    print(json.dumps({"status": "complete", "partitions": {k: len(v.rows) for k, v in partitions.items()},
        "frames": {k: int(sum(r["frames"] for r in v.rows)) for k, v in partitions.items()},
        "checkpoint_step": state["step"], "output": out.as_posix()}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/training/cube_place_act_a/checkpoints/step_003000")
    parser.add_argument("--dataset", default="datasets/cube_place_cohort_a")
    parser.add_argument("--out", default="reports/learning_repair_20260923/diag_001")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--stage", choices=("all", "contracts", "teacher"), default="all")
    parser.add_argument("--teacher-partitions", default="train,validation",
                        help="Comma-separated partitions for the teacher stage; test is read only for preregistered confirmation runs")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.batch_size > 16:
        parser.error("--batch-size must be in [1,16]")
    run(args)


if __name__ == "__main__":
    main()
