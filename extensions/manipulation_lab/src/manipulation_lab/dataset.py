"""Episode-level partitions, train-only statistics and audited RGB action chunks."""
import io
from pathlib import Path

import numpy as np

from .runner import report, verify_episode
from .storage import ROOT, atomic_write, digest, file_hash, inside, read_json, write_json
from .runtime import PauseRequested, RunLock, should_stop
from .telemetry import progress, durable_elapsed
import time

FEATURES = ("observation.state", "observation.images.cam_top", "observation.images.cam_side", "action")
SAMPLING_SUBSET_SCHEMA = "sampling-subset-v1"
DOSE_MANIFEST_SCHEMA = "training-dose-v1"

# Frozen task-reference contracts for the R1 experiment. The channel is a scene quantity (the
# target-marker position) with fixed scene-derived normalisation constants, so it carries no
# data-dependent statistics and cannot leak a validation/test partition. `access` records how
# the value is obtained: `simulator_geometry` is the diagnostic (gt) arm; a camera-derived arm
# is not enabled because its estimator gate failed (reports/r1_contract_20260924/estimator_001).
TASK_REFERENCE_CONTRACTS = {
    "goal_position_v1": {
        "feature": "observation.task_reference", "shape": (2,),
        "center": (0.23, 0.005), "scale": (0.06, 0.085),
        "source": "target-marker planar position: bundle episode initial_goal[:2] / "
                 "env.model.body_pos[env.goal_body][:2]",
        "access": "simulator_geometry", "concat_into": "observation.state",
        "concat_offset": 6,
        "row_fields": (("initial_goal", 2),)},
    # R3: R2's goal channel plus the object's planar position, so the signed object-to-goal
    # displacement becomes linearly computable from the state. Single factor vs R2: the added
    # object channel; same simulator-geometry access, scene-derived normalisation constants.
    "goal_object_position_v1": {
        "feature": "observation.task_reference", "shape": (4,),
        "center": (0.23, 0.005, 0.24, 0.0), "scale": (0.06, 0.085, 0.06, 0.085),
        "source": "target-marker then cube planar positions: bundle episode "
                 "initial_goal[:2] + initial_object[:2] / env.model.body_pos",
        "access": "simulator_geometry", "concat_into": "observation.state",
        "concat_offset": 6,
        "row_fields": (("initial_goal", 2), ("initial_object", 2))},
}


def task_reference_contract(name):
    """Accept a contract name, a frozen contract mapping, or None."""
    if name is None:
        return None
    if isinstance(name, dict):
        if name.get("concat_into") is None:
            raise ValueError("Task-reference mapping must declare concat_into")
        return name
    if name not in TASK_REFERENCE_CONTRACTS:
        raise ValueError("Unknown task reference contract")
    return TASK_REFERENCE_CONTRACTS[name]


def motion_candidate_starts(actions, threshold=.2, window=4):
    """Return starts with horizontal motion in the valid first window offsets."""
    actions = np.asarray(actions)
    if actions.ndim != 2 or actions.shape[1] != 4 or not len(actions):
        raise ValueError("actions must be a nonempty (T, 4) array")
    if not np.isfinite(threshold) or not 0 < threshold <= 1 or type(window) is not int or not 1 <= window:
        raise ValueError("Invalid motion candidate threshold/window")
    moving = np.any(np.abs(actions[:, :2]) > threshold, axis=1)
    candidates = []
    for start in range(len(actions)):
        if moving[start:min(len(actions), start + window)].any():
            candidates.append(start)
    return candidates


PHASE_FRAME_SUBSET_SCHEMA = "phase-frame-subset-v1"
PHASE_FRAME_SUBSET_SCHEMA_V2 = "phase-frame-subset-v2"
PHASE_GRIP_CLOSED = 0.5
PHASE_LOWER_DZ = -0.0005
PHASE_MOTION_FLOOR = 0.0005


def _release_transition_mask(closed):
    release = np.zeros(len(closed), dtype=bool)
    if len(closed) > 1:
        release[:-1] = closed[:-1] & ~closed[1:]
    return release


def phase_frame_mask(actions, *, lower_dz=PHASE_LOWER_DZ, grip_closed=PHASE_GRIP_CLOSED):
    """v1 lower/release phase flags derived from the action stream alone.

    lower(t) = gripper-closed command AND descending command; the release
    transition is marked on the last closed frame before the gripper opens.
    These are student-observable command semantics, not privileged state.
    """
    actions = np.asarray(actions)
    if actions.ndim != 2 or actions.shape[1] != 4 or not len(actions):
        raise ValueError("actions must be a nonempty (T, 4) array")
    if not np.isfinite(actions).all():
        raise ValueError("actions contain non-finite values")
    closed = actions[:, 3] > grip_closed
    lower = closed & (actions[:, 2] < lower_dz)
    return lower | _release_transition_mask(closed)


def phase_frame_mask_v2(actions, *, phases=("approach", "lower", "release"),
                        lower_dz=PHASE_LOWER_DZ, grip_closed=PHASE_GRIP_CLOSED,
                        motion_floor=PHASE_MOTION_FLOOR):
    """v2 flags: approach = open-grip motion frames BEFORE the first closed
    command (the grasp attempt window); lower/release as v1. Unknown phase
    names are rejected so manifests cannot silently widen their scope."""
    actions = np.asarray(actions)
    if actions.ndim != 2 or actions.shape[1] != 4 or not len(actions):
        raise ValueError("actions must be a nonempty (T, 4) array")
    if not np.isfinite(actions).all():
        raise ValueError("actions contain non-finite values")
    unknown = set(phases) - {"approach", "lower", "release"}
    if unknown:
        raise ValueError(f"unknown phases: {sorted(unknown)}")
    closed = actions[:, 3] > grip_closed
    lower = closed & (actions[:, 2] < lower_dz)
    release_transition = _release_transition_mask(closed)
    moving = (np.abs(actions[:, :3]) > motion_floor).any(axis=1)
    approach = np.zeros(len(actions), dtype=bool)
    if closed.any():
        first_closed = int(np.argmax(closed))
        approach[:first_closed] = ~closed[:first_closed] & moving[:first_closed]
    else:
        approach = ~closed & moving
    mask = np.zeros(len(actions), dtype=bool)
    if "approach" in phases:
        mask |= approach
    if "lower" in phases:
        mask |= lower
    if "release" in phases:
        mask |= release_transition
    return mask


def phase_candidate_starts(actions, window=4, *, lower_dz=PHASE_LOWER_DZ):
    """v1 starts whose window contains a lower or release-transition frame."""
    if type(window) is not int or not 1 <= window:
        raise ValueError("Invalid phase candidate window")
    mask = phase_frame_mask(actions, lower_dz=lower_dz)
    return [start for start in range(len(actions)) if mask[start:min(len(actions), start + window)].any()]


def phase_candidate_starts_v2(actions, window=4, *, phases=("approach", "lower", "release")):
    """v2 starts whose window contains any frame in the requested phases."""
    if type(window) is not int or not 1 <= window:
        raise ValueError("Invalid phase candidate window")
    mask = phase_frame_mask_v2(actions, phases=phases)
    return [start for start in range(len(actions)) if mask[start:min(len(actions), start + window)].any()]


def create_phase_frame_subset_manifest_v2(dataset, episode_ids, *, window=4,
                                          phases=("approach", "lower", "release")):
    """Frozen v2 phase-frame candidate manifest (approach ∪ lower ∪ release)."""
    dataset = inside(dataset)
    receipt = read_json(dataset / "bundle.json")
    bundle = receipt["payload"]
    if digest(bundle) != receipt["sha256"]:
        raise ValueError("Dataset payload receipt mismatch")
    episode_ids = list(episode_ids)
    if not episode_ids or len(episode_ids) != len(set(episode_ids)):
        raise ValueError("Phase frame subset IDs must be nonempty and unique")
    if not set(episode_ids).issubset(set(bundle["splits"]["train"])):
        raise ValueError("Phase frame subset may only contain original train members")
    unknown = set(phases) - {"approach", "lower", "release"}
    if unknown:
        raise ValueError(f"unknown phases: {sorted(unknown)}")
    rows = {row["id"]: row for row in bundle["episodes"]}
    candidates, summaries = {}, {}
    for episode_id in episode_ids:
        row = rows[episode_id]
        action_path = inside(dataset / row["files"]["action"]["path"])
        if file_hash(action_path) != row["files"]["action"]["sha256"]:
            raise ValueError(f"Action cache hash mismatch for {episode_id}")
        actions = np.load(action_path, mmap_mode="r", allow_pickle=False)
        selected = phase_candidate_starts_v2(actions, window, phases=phases)
        if not selected:
            raise ValueError(f"No phase-frame chunk candidates for {episode_id}")
        candidates[episode_id] = selected
        summaries[episode_id] = {
            "seed": row["seed"], "frames": row["frames"],
            "action_sha256": row["files"]["action"]["sha256"],
            "candidate_start_count": len(selected),
        }
    return {
        "schema_version": PHASE_FRAME_SUBSET_SCHEMA_V2,
        "purpose": "development_only",
        "phases": list(phases),
        "dataset_bundle_sha256": file_hash(dataset / "bundle.json"),
        "partition": "train",
        "episode_ids": episode_ids,
        "movement_window": int(window),
        "episodes": summaries,
        "candidate_starts": candidates,
        "candidate_starts_sha256": digest(candidates),
    }


def write_phase_frame_subset_manifest_v2(path, payload):
    path = inside(path)
    if path.exists():
        raise FileExistsError(path)
    write_json(path, payload)
    return file_hash(path)


def verify_phase_frame_subset_manifest_v2(path, dataset, bundle, *, window=4):
    """Recompute v2 phase candidates (manifest-recorded phases) from raw actions.

    Returns (subset, file_hash) matching the motion subset verifier's contract.
    """
    path, dataset = inside(path), inside(dataset)
    subset = read_json(path)
    if subset.get("schema_version") != PHASE_FRAME_SUBSET_SCHEMA_V2:
        raise ValueError("Phase frame subset v2 schema mismatch")
    if subset.get("purpose") != "development_only" or subset.get("partition") != "train":
        raise ValueError("Phase frame subset purpose/partition mismatch")
    phases = subset.get("phases")
    if not phases or set(phases) - {"approach", "lower", "release"}:
        raise ValueError("Phase frame subset phases invalid")
    if subset.get("movement_window") != int(window):
        raise ValueError("Phase frame subset window mismatch")
    if subset.get("dataset_bundle_sha256") != file_hash(dataset / "bundle.json"):
        raise ValueError("Phase frame subset dataset drift")
    if subset.get("candidate_starts_sha256") != digest(subset.get("candidate_starts")):
        raise ValueError("Phase frame subset candidate hash mismatch")
    episode_rows = {row["id"]: row for row in bundle["episodes"]}
    if sorted(subset.get("episode_ids", [])) != sorted(subset.get("candidate_starts", {})):
        raise ValueError("Phase frame subset episode/candidate mismatch")
    recomputed = {}
    for episode_id in subset["episode_ids"]:
        row = episode_rows[episode_id]
        actions = np.load(inside(dataset / row["files"]["action"]["path"]), mmap_mode="r", allow_pickle=False)
        recomputed[episode_id] = phase_candidate_starts_v2(actions, window, phases=phases)
        if not recomputed[episode_id]:
            raise ValueError(f"No phase-frame starts for {episode_id}")
    if subset.get("candidate_starts") != recomputed:
        raise ValueError("Phase candidate drift")
    return subset, file_hash(path)


def create_phase_frame_subset_manifest(dataset, episode_ids, *, window=4):
    """Frozen phase-frame candidate manifest from existing train members only."""
    dataset = inside(dataset)
    receipt = read_json(dataset / "bundle.json")
    bundle = receipt["payload"]
    if digest(bundle) != receipt["sha256"]:
        raise ValueError("Dataset payload receipt mismatch")
    episode_ids = list(episode_ids)
    if not episode_ids or len(episode_ids) != len(set(episode_ids)):
        raise ValueError("Phase frame subset IDs must be nonempty and unique")
    if not set(episode_ids).issubset(set(bundle["splits"]["train"])):
        raise ValueError("Phase frame subset may only contain original train members")
    rows = {row["id"]: row for row in bundle["episodes"]}
    candidates, summaries = {}, {}
    for episode_id in episode_ids:
        row = rows[episode_id]
        action_path = inside(dataset / row["files"]["action"]["path"])
        if file_hash(action_path) != row["files"]["action"]["sha256"]:
            raise ValueError(f"Action cache hash mismatch for {episode_id}")
        actions = np.load(action_path, mmap_mode="r", allow_pickle=False)
        selected = phase_candidate_starts(actions, window)
        if not selected:
            raise ValueError(f"No phase-frame chunk candidates for {episode_id}")
        candidates[episode_id] = selected
        mask = phase_frame_mask(actions)
        closed_descending = (mask & (actions[:, 2] < PHASE_LOWER_DZ) &
                             (actions[:, 3] > PHASE_GRIP_CLOSED))
        summaries[episode_id] = {
            "seed": row["seed"], "frames": row["frames"],
            "action_sha256": row["files"]["action"]["sha256"],
            "lower_frame_count": int(closed_descending.sum()),
            "release_frame_count": int((mask & ~closed_descending).sum()),
            "candidate_start_count": len(selected),
        }
    return {
        "schema_version": PHASE_FRAME_SUBSET_SCHEMA,
        "purpose": "development_only",
        "dataset_bundle_sha256": file_hash(dataset / "bundle.json"),
        "partition": "train",
        "episode_ids": episode_ids,
        "movement_window": int(window),
        "episodes": summaries,
        "candidate_starts": candidates,
        "candidate_starts_sha256": digest(candidates),
    }


def write_phase_frame_subset_manifest(path, payload):
    path = inside(path)
    if path.exists():
        raise FileExistsError(path)
    write_json(path, payload)
    return file_hash(path)


def verify_phase_frame_subset_manifest(path, dataset, bundle, *, window=4):
    """Recompute phase candidates from raw actions and compare to the manifest.

    Returns (subset, file_hash) matching the motion subset verifier's contract.
    """
    path, dataset = inside(path), inside(dataset)
    subset = read_json(path)
    if subset.get("schema_version") != PHASE_FRAME_SUBSET_SCHEMA:
        raise ValueError("Phase frame subset schema mismatch")
    if subset.get("purpose") != "development_only" or subset.get("partition") != "train":
        raise ValueError("Phase frame subset purpose/partition mismatch")
    if subset.get("movement_window") != int(window):
        raise ValueError("Phase frame subset window mismatch")
    if subset.get("dataset_bundle_sha256") != file_hash(dataset / "bundle.json"):
        raise ValueError("Phase frame subset dataset drift")
    if subset.get("candidate_starts_sha256") != digest(subset.get("candidate_starts")):
        raise ValueError("Phase frame subset candidate hash mismatch")
    episode_rows = {row["id"]: row for row in bundle["episodes"]}
    if sorted(subset.get("episode_ids", [])) != sorted(subset.get("candidate_starts", {})):
        raise ValueError("Phase frame subset episode/candidate mismatch")
    recomputed = {}
    for episode_id in subset["episode_ids"]:
        row = episode_rows[episode_id]
        actions = np.load(inside(dataset / row["files"]["action"]["path"]), mmap_mode="r", allow_pickle=False)
        recomputed[episode_id] = phase_candidate_starts(actions, window)
        if not recomputed[episode_id]:
            raise ValueError(f"No phase-frame starts for {episode_id}")
    if subset.get("candidate_starts") != recomputed:
        raise ValueError("Phase candidate drift")
    return subset, file_hash(path)


def create_sampling_subset_manifest(dataset, episode_ids, *, movement_threshold=.2, movement_window=4):
    """Create a write-once-ready contract from existing train members only."""
    dataset = inside(dataset)
    receipt = read_json(dataset / "bundle.json")
    bundle = receipt["payload"]
    if digest(bundle) != receipt["sha256"]:
        raise ValueError("Dataset payload receipt mismatch")
    episode_ids = list(episode_ids)
    if not episode_ids or len(episode_ids) != len(set(episode_ids)):
        raise ValueError("Training subset IDs must be nonempty and unique")
    if not set(episode_ids).issubset(set(bundle["splits"]["train"])):
        raise ValueError("Training subset may only contain original train members")
    rows = {row["id"]: row for row in bundle["episodes"]}
    candidates, summaries = {}, {}
    for episode_id in episode_ids:
        row = rows[episode_id]
        action_path = inside(dataset / row["files"]["action"]["path"])
        if file_hash(action_path) != row["files"]["action"]["sha256"]:
            raise ValueError(f"Action cache hash mismatch for {episode_id}")
        actions = np.load(action_path, mmap_mode="r", allow_pickle=False)
        selected = motion_candidate_starts(actions, movement_threshold, movement_window)
        if not selected:
            raise ValueError(f"No horizontal-motion chunk candidates for {episode_id}")
        candidates[episode_id] = selected
        summaries[episode_id] = {
            "seed": row["seed"], "frames": row["frames"],
            "action_sha256": row["files"]["action"]["sha256"],
            "moving_frame_count_dx": int((np.abs(actions[:, 0]) > movement_threshold).sum()),
            "moving_frame_count_dy": int((np.abs(actions[:, 1]) > movement_threshold).sum()),
            "candidate_start_count": len(selected),
        }
    return {
        "schema_version": SAMPLING_SUBSET_SCHEMA,
        "purpose": "development_only",
        "dataset_bundle_sha256": file_hash(dataset / "bundle.json"),
        "partition": "train",
        "episode_ids": episode_ids,
        "movement_threshold": float(movement_threshold),
        "movement_window": movement_window,
        "episodes": summaries,
        "candidate_starts": candidates,
        "candidate_starts_sha256": digest(candidates),
    }


def write_sampling_subset_manifest(path, payload):
    path = inside(path)
    if path.exists():
        raise FileExistsError(path)
    write_json(path, payload)
    return file_hash(path)


def verify_sampling_subset_manifest(path, dataset, bundle, *, movement_threshold, movement_window):
    path, dataset = inside(path), inside(dataset)
    subset = read_json(path)
    expected_bundle_hash = file_hash(dataset / "bundle.json")
    ids = subset.get("episode_ids")
    if (subset.get("schema_version") != SAMPLING_SUBSET_SCHEMA or subset.get("purpose") != "development_only"
            or subset.get("partition") != "train" or subset.get("dataset_bundle_sha256") != expected_bundle_hash):
        raise ValueError("Sampling subset identity/schema mismatch")
    if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
        raise ValueError("Sampling subset IDs must be nonempty and unique")
    if not set(ids).issubset(set(bundle["splits"]["train"])):
        raise ValueError("Sampling subset contains a non-train episode")
    summaries = subset.get("episodes")
    if not isinstance(summaries, dict) or set(summaries) != set(ids):
        raise ValueError("Sampling subset episode summary mismatch")
    if subset.get("movement_threshold") != movement_threshold or subset.get("movement_window") != movement_window:
        raise ValueError("Sampling subset candidate parameters differ from TrainSpec")
    rows = {row["id"]: row for row in bundle["episodes"]}
    expected_candidates = {}
    for episode_id in ids:
        row = rows[episode_id]
        action_path = inside(dataset / row["files"]["action"]["path"])
        if file_hash(action_path) != row["files"]["action"]["sha256"]:
            raise ValueError(f"Action cache hash mismatch for {episode_id}")
        actions = np.load(action_path, mmap_mode="r", allow_pickle=False)
        expected_candidates[episode_id] = motion_candidate_starts(actions, movement_threshold, movement_window)
        if not expected_candidates[episode_id]:
            raise ValueError(f"No horizontal-motion chunk candidates for {episode_id}")
        expected_summary = {
            "seed": row["seed"], "frames": row["frames"],
            "action_sha256": row["files"]["action"]["sha256"],
            "moving_frame_count_dx": int((np.abs(actions[:, 0]) > movement_threshold).sum()),
            "moving_frame_count_dy": int((np.abs(actions[:, 1]) > movement_threshold).sum()),
            "candidate_start_count": len(expected_candidates[episode_id]),
        }
        if actions.shape[0] != row["frames"] or summaries[episode_id] != expected_summary:
            raise ValueError(f"Sampling subset episode summary drift for {episode_id}")
    if subset.get("candidate_starts") != expected_candidates or subset.get("candidate_starts_sha256") != digest(expected_candidates):
        raise ValueError("Sampling candidate list/hash drift")
    return subset, file_hash(path)


def create_dose_manifest(dataset, episode_ids, *, dose_level, out):
    """Freeze a nested training dose from existing train members only.

    Dose (how many demonstrations the optimiser sees) is a separate scientific factor from
    chunk sampling and from the allocation of demonstrations across space; this manifest is
    what makes that distinction auditable.
    """
    dataset = inside(dataset)
    receipt = read_json(dataset / "bundle.json")
    bundle = receipt["payload"]
    if digest(bundle) != receipt["sha256"]:
        raise ValueError("Dataset payload receipt mismatch")
    episode_ids = list(episode_ids)
    if not episode_ids or len(set(episode_ids)) != len(episode_ids):
        raise ValueError("Dose episode IDs must be nonempty and unique")
    train_members = list(bundle["splits"]["train"])
    if not set(episode_ids).issubset(set(train_members)):
        raise ValueError("Dose manifest may only contain original train members")
    rows = {row["id"]: row for row in bundle["episodes"]}
    episodes = {episode_id: {"seed": rows[episode_id]["seed"], "frames": rows[episode_id]["frames"],
                             "source_run": rows[episode_id]["source_run"],
                             "source_index": rows[episode_id]["source_index"],
                             "trace_sha256": rows[episode_id]["trace_sha256"]}
                for episode_id in episode_ids}
    payload = {"schema_version": DOSE_MANIFEST_SCHEMA, "purpose": "development_only",
               "dataset_bundle_sha256": file_hash(dataset / "bundle.json"),
               "dose_level": int(dose_level), "episode_ids": episode_ids,
               "episode_count": len(episode_ids),
               "train_partition_size": len(train_members),
               "selection_rule": "frozen prefix of the train partition order in bundle.json",
               "episodes": episodes}
    out = inside(out)
    if out.exists():
        raise FileExistsError(out)
    write_json(out, payload)
    return payload, file_hash(out)


def verify_dose_manifest(path, dataset, bundle):
    """Re-derive a dose manifest from the bundle; refuse any drift."""
    path = inside(path)
    manifest = read_json(path)
    if manifest.get("schema_version") != DOSE_MANIFEST_SCHEMA or manifest.get("purpose") != "development_only":
        raise ValueError("Dose manifest schema/purpose mismatch")
    if manifest.get("dataset_bundle_sha256") != file_hash(dataset / "bundle.json"):
        raise ValueError("Dose manifest belongs to another dataset bundle")
    ids = manifest.get("episode_ids")
    if not ids or len(ids) != len(set(ids)) or manifest.get("episode_count") != len(ids):
        raise ValueError("Dose manifest episode list mismatch")
    train_members = list(bundle["splits"]["train"])
    if not set(ids).issubset(set(train_members)):
        raise ValueError("Dose manifest contains a non-train episode")
    if manifest.get("train_partition_size") != len(train_members):
        raise ValueError("Dose manifest train partition size drift")
    rows = {row["id"]: row for row in bundle["episodes"]}
    expected = {episode_id: {"seed": rows[episode_id]["seed"], "frames": rows[episode_id]["frames"],
                             "source_run": rows[episode_id]["source_run"],
                             "source_index": rows[episode_id]["source_index"],
                             "trace_sha256": rows[episode_id]["trace_sha256"]}
                for episode_id in ids}
    if manifest.get("episodes") != expected:
        raise ValueError("Dose manifest episode records drift")
    return manifest, file_hash(path)


def build_dataset(runs, out, *, split_seed=82001, resume=False, resource_scope="shared_project"):
    if resource_scope not in ("shared_project", "manipulation_lab"):
        raise ValueError("Unknown dataset resource scope")
    with RunLock(inside(out)):
        return _build_dataset(runs, out, split_seed=split_seed, resume=resume, resource_scope=resource_scope)


def _build_dataset(runs, out, *, split_seed=82001, resume=False, resource_scope="shared_project"):
    out = inside(out)
    runs = list(runs)
    started = time.monotonic()
    used = durable_elapsed(out) if out.exists() else 0.
    if should_stop(out, scope=resource_scope):
        raise PauseRequested("Data preparation pause requested before source audit")
    rows, attempts, groups = [], [], set()
    contract = None
    for run in runs:
        run = inside(run)
        summary = report(run)
        if summary["complete"] != summary["expected"] or not summary["rendered"]:
            raise ValueError("Dataset requires completed, audited RGB expert runs")
        manifest = read_json(run / "manifest.json")
        task_contract = {"spec": manifest["identity"]["spec"],
                         "environment": manifest["identity"]["files"]["src/manipulation_lab/env.py"]}
        if contract is not None and contract != task_contract:
            raise ValueError("Mixed task/geometry contracts")
        contract = task_contract
        for record in summary["episodes"]:
            group = digest({"task": task_contract, "seed": record["seed"]})
            if group in groups:
                raise ValueError("Duplicate source/reset lineage; derived episodes must not cross splits")
            groups.add(group)
            ep = run / "episodes" / f"{record['index']:03d}"
            attempts.append({"run": str(run), "index": record["index"], "seed": record["seed"],
                             "success": record["success"], "termination": record["termination"], "group": group})
            if not record["success"]:
                continue
            with np.load(ep / "trace.npz", allow_pickle=False) as data:
                row = {"id": group[:20], "group": group, "seed": record["seed"], "frames": record["steps"],
                       "source_run": str(run), "source_index": record["index"],
                       "trace_sha256": record["trace_sha256"], "source_manifest_sha256": file_hash(run / "manifest.json"),
                       "initial_object": data["object_pose"][0].tolist(), "initial_goal": data["goal_pose"][0].tolist()}
            rows.append(row)
    if len(rows) < 6:
        raise ValueError("Need at least six distinct successful episodes for train/validation/test")
    rng = np.random.default_rng(split_seed)
    order = rng.permutation(len(rows)).tolist()
    held_out = max(1, len(rows) // 5)
    splits = {"validation": [rows[i]["id"] for i in order[:held_out]],
              "test": [rows[i]["id"] for i in order[held_out:2 * held_out]],
              "train": [rows[i]["id"] for i in order[2 * held_out:]]}
    preparation = {"sources": [{"run": str(inside(p)), "manifest_sha256": file_hash(inside(p) / "manifest.json")} for p in runs],
                   "split_seed": split_seed, "builder_sha256": file_hash(__file__)}
    if resume:
        if read_json(out / "prepare_manifest.json") != preparation:
            raise ValueError("Data preparation identity drift")
        if (out / "bundle.json").exists():
            b = verify_dataset(out)
            return {"path": str(out), "attempted": len(b["attempts"]), "accepted": len(b["episodes"]),
                    "split_counts": {k: len(v) for k, v in b["splits"].items()}, "purpose": b["purpose"]}
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "prepare_manifest.json", preparation)
    stats_samples = {"observation.state": [], "action": []}
    for index, row in enumerate(rows):
        progress(out, "prepare", "RUNNING", index, len(rows), elapsed=used + time.monotonic() - started)
        if should_stop(out, scope=resource_scope):
            progress(out, "prepare", "PAUSED", index, len(rows), elapsed=used + time.monotonic() - started)
            raise PauseRequested("Data preparation paused; completed arrays are preserved")
        ep = Path(row["source_run"]) / "episodes" / f"{row['source_index']:03d}"
        row["files"] = {}
        with np.load(ep / "trace.npz", allow_pickle=False) as data:
            for key in FEATURES:
                value = data[key][:(row["frames"] if key == "action" else row["frames"] + 1)]
                relative = f"episodes/{row['id']}/{key}.npy"
                buffer = io.BytesIO()
                np.save(buffer, value, allow_pickle=False)
                if (out / relative).exists() and resume:
                    if not np.array_equal(np.load(out / relative, allow_pickle=False), value):
                        raise ValueError("Partial dataset array drift")
                else:
                    atomic_write(out / relative, buffer.getvalue())
                row["files"][key] = {"path": relative, "sha256": file_hash(out / relative)}
                if row["id"] in splits["train"] and key in stats_samples:
                    stats_samples[key].append(value[:row["frames"]])
    stats = {}
    for key, samples in stats_samples.items():
        data = np.concatenate(samples).astype(np.float64)
        stats[key] = {"mean": data.mean(0).tolist(), "std": np.maximum(data.std(0), 1e-3).tolist()}
    geometry = np.asarray([r["initial_object"][:2] + r["initial_goal"][:2] for r in rows])
    bundle = {"schema": 1, "purpose": "development_only" if any(read_json(inside(p) / "manifest.json")["identity"]["purpose"] == "development_only" for p in runs) else "research",
              "source": "simulation_expert", "task_contract": contract, "split_seed": split_seed,
              "episodes": rows, "attempts": attempts, "splits": splits, "stats": stats,
              "stats_from": splits["train"], "image_transform": "fixed_imagenet_mean_std",
              "coverage": {"columns": ["object_x", "object_y", "goal_x", "goal_y"],
                           "min": geometry.min(0).tolist(), "max": geometry.max(0).tolist(),
                           "interpretation": "empirical coordinate bounds, not reachable-space coverage"}}
    write_json(out / "bundle.json", {"payload": bundle, "sha256": digest(bundle)})
    verify_dataset(out)
    progress(out, "prepare", "COMPLETE", len(rows), len(rows), elapsed=used + time.monotonic() - started,
             accepted=len(rows), attempted=len(attempts), split_counts={k: len(v) for k, v in splits.items()})
    return {"path": str(out), "attempted": len(attempts), "accepted": len(rows),
            "split_counts": {k: len(v) for k, v in splits.items()}, "purpose": bundle["purpose"]}


def verify_dataset(path, *, verify_sources=True, partitions=None):
    path = inside(path)
    receipt = read_json(path / "bundle.json")
    b = receipt["payload"]
    if digest(b) != receipt["sha256"] or b["schema"] != 1 or b["source"] != "simulation_expert":
        raise ValueError("Dataset identity/schema/source mismatch")
    members = [x for ids in b["splits"].values() for x in ids]
    if set(b["splits"]) != {"train", "validation", "test"} or not all(b["splits"].values()):
        raise ValueError("Missing partitions")
    if len(members) != len(set(members)) or set(members) != {r["id"] for r in b["episodes"]}:
        raise ValueError("Partition overlap or incomplete membership")
    if len({r["group"] for r in b["episodes"]}) != len(b["episodes"]) or b["stats_from"] != b["splits"]["train"]:
        raise ValueError("Lineage leakage or non-training normalization")
    selected_partitions = set(b["splits"]) if partitions is None else set(partitions)
    if not selected_partitions or not selected_partitions.issubset(b["splits"]):
        raise ValueError("Unknown or empty verification partition selection")
    if "train" not in selected_partitions:
        raise ValueError("Verification must include train to reproduce normalization")
    selected_ids = {episode_id for name in selected_partitions for episode_id in b["splits"][name]}
    values = {"observation.state": [], "action": []}
    for row in b["episodes"]:
        if row["id"] not in selected_ids:
            continue
        if set(row["files"]) != set(FEATURES):
            raise ValueError("Unexpected student features")
        for key, resource in row["files"].items():
            p = (path / resource["path"]).resolve()
            if path not in p.parents or file_hash(p) != resource["sha256"]:
                raise ValueError("Dataset file checksum/path mismatch")
            array = np.load(p, mmap_mode="r", allow_pickle=False)
            n = row["frames"]
            shape = (n, 4) if key == "action" else (n + 1, 6) if key == "observation.state" else (n + 1, b["task_contract"]["spec"]["image_size"], b["task_contract"]["spec"]["image_size"], 3)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError("Invalid dataset array")
            if row["id"] in b["splits"]["train"] and key in values:
                values[key].append(np.asarray(array[:n]))
        if verify_sources:
            run = inside(row["source_run"])
            manifest = read_json(run / "manifest.json")
            if file_hash(run / "manifest.json") != row["source_manifest_sha256"]:
                raise ValueError("Source manifest changed")
            record = verify_episode(run / "episodes" / f"{row['source_index']:03d}", manifest)
            if not record["success"] or record["trace_sha256"] != row["trace_sha256"] or record["seed"] != row["seed"]:
                raise ValueError("Source episode changed")
            with np.load(run / "episodes" / f"{row['source_index']:03d}" / "trace.npz", allow_pickle=False) as raw:
                for key in FEATURES:
                    cached = np.load(path / row["files"][key]["path"], mmap_mode="r", allow_pickle=False)
                    if not np.array_equal(cached, raw[key]):
                        raise ValueError("Cached features differ from source trajectory")
    for key, samples in values.items():
        data = np.concatenate(samples).astype(np.float64)
        if not np.allclose(data.mean(0), b["stats"][key]["mean"], rtol=0, atol=1e-12) or not np.allclose(np.maximum(data.std(0), 1e-3), b["stats"][key]["std"], rtol=0, atol=1e-12):
            raise ValueError("Normalization does not reproduce from training episodes")
    return b


class ChunkDataset:
    def __init__(self, path, partition, chunk_size, *, bundle=None, episode_ids=None,
                 task_reference=None, control_memory=None):
        self.path = inside(path)
        if control_memory is not None and partition == 'test':
            raise ValueError('Control-memory comparison excludes reserved test payloads')
        self.bundle = bundle or verify_dataset(path, partitions=('train', 'validation') if control_memory is not None else None)
        if partition not in self.bundle["splits"]:
            raise ValueError(f"Unknown partition: {partition}")
        partition_ids = self.bundle["splits"][partition]
        if episode_ids is None:
            selected_ids = list(partition_ids)
        else:
            selected_ids = list(episode_ids)
            if not selected_ids or len(selected_ids) != len(set(selected_ids)):
                raise ValueError("Episode subset must be nonempty and unique")
            if not set(selected_ids).issubset(set(partition_ids)):
                raise ValueError(f"Episode subset contains members outside {partition}")
        self.partition = partition
        if control_memory is not None:
            from .control_memory import MODES
            if control_memory not in MODES or task_reference != 'goal_position_v1' or partition == 'test':
                raise ValueError('Control memory requires goal_position_v1 and a non-test partition')
        self.control_memory = control_memory
        rows_by_id = {r["id"]: r for r in self.bundle["episodes"]}
        self.rows = [rows_by_id[episode_id] for episode_id in selected_ids]
        self.chunk_size = chunk_size
        self.arrays = [{k: np.load(self.path / r["files"][k]["path"], mmap_mode="r", allow_pickle=False) for k in FEATURES} for r in self.rows]
        self.control_channels = None
        if control_memory is not None:
            from .control_memory import causal_channels
            self.control_channels = [causal_channels(data['action'], mode=control_memory,
                max_delta=self.bundle['task_contract']['spec']['max_delta']) for data in self.arrays]
        self._sampling_contract_cache = {}
        self.task_reference = task_reference_contract(task_reference)
        self.task_reference_values = None
        if self.task_reference is not None:
            fields = self.task_reference.get("row_fields", (("initial_goal", 2),))
            if any(any(len(r.get(name, [])) < width for name, width in fields) for r in self.rows):
                raise ValueError("Task-reference channel requires bundle episode geometry")
            self.task_reference_values = np.asarray(
                [np.concatenate([np.asarray(r[name][:width], dtype=np.float64)
                                 for name, width in fields]) for r in self.rows])

    def sampling_contract(self, *, mode="uniform", movement_threshold=.2, movement_window=4,
                          motion_branch_probability=.5, subset_manifest_sha256=None,
                          candidate_starts=None, phases=("lower", "release")):
        if mode not in ("uniform", "motion_balanced", "phase_balanced"):
            raise ValueError(f"Unknown sampling mode: {mode}")
        key = (mode, float(movement_threshold), int(movement_window), float(motion_branch_probability),
               subset_manifest_sha256, digest(candidate_starts) if candidate_starts is not None else None,
               tuple(phases))
        if key in self._sampling_contract_cache:
            return self._sampling_contract_cache[key]
        if not np.isfinite(movement_threshold) or not 0 < movement_threshold <= 1:
            raise ValueError("movement_threshold must be finite and in (0,1]")
        if type(movement_window) is not int or not 1 <= movement_window:
            raise ValueError("movement_window must be positive")
        if mode in ("motion_balanced", "phase_balanced") and movement_window > self.chunk_size:
            raise ValueError(f"{mode} movement_window must be within the action chunk")
        if not np.isfinite(motion_branch_probability) or not 0 < motion_branch_probability < 1:
            raise ValueError("motion_branch_probability must be in (0,1)")
        ids = [r["id"] for r in self.rows]
        candidates = None
        candidate_hash = None
        if candidate_starts is not None:
            if set(candidate_starts) != set(ids):
                raise ValueError("Candidate episode ordering differs from training subset")
            candidates = {episode_id: list(candidate_starts[episode_id]) for episode_id in ids}
            for episode_id, row, array in zip(ids, self.rows, self.arrays):
                if mode == "phase_balanced":
                    valid = phase_candidate_starts_v2(array["action"], movement_window, phases=phases)
                    if candidates[episode_id] != valid:
                        raise ValueError(f"Phase candidate drift for {episode_id}")
                else:
                    valid = motion_candidate_starts(array["action"], movement_threshold, movement_window)
                    if candidates[episode_id] != valid:
                        raise ValueError(f"Motion candidate drift for {episode_id}")
                if not valid:
                    raise ValueError(f"No candidate starts for {episode_id}")
            candidate_hash = digest(candidates)
        elif mode == "motion_balanced":
            candidates = {}
            for episode_id, array in zip(ids, self.arrays):
                valid = motion_candidate_starts(array["action"], movement_threshold, movement_window)
                if not valid:
                    raise ValueError(f"No horizontal-motion starts for {episode_id}")
                candidates[episode_id] = valid
            candidate_hash = digest(candidates)
        contract = {
            "schema_version": "chunk-sampler-v1",
            "algorithm": ("legacy_episode_then_frame_uniform_v1" if mode == "uniform" else
                          "episode_then_bernoulli_uniform_or_phase_start_v1" if mode == "phase_balanced" else
                          "episode_then_bernoulli_uniform_or_motion_start_v1"),
            "partition": self.partition,
            "mode": mode,
            "episode_ids": ids,
            "frame_counts": {row["id"]: int(row["frames"]) for row in self.rows},
            "movement_threshold": float(movement_threshold),
            "movement_window": movement_window,
            "motion_branch_probability": float(motion_branch_probability),
            "subset_manifest_sha256": subset_manifest_sha256,
            "candidate_starts": candidates,
            "candidate_starts_sha256": candidate_hash,
        }
        self._sampling_contract_cache[key] = contract
        return contract

    def sample(self, rng, batch_size, *, sampling_contract=None, return_trace=False):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be positive")
        mode = "uniform" if sampling_contract is None else sampling_contract.get("mode")
        if sampling_contract is not None and (
                sampling_contract.get("partition") != self.partition
                or sampling_contract.get("episode_ids") != [r["id"] for r in self.rows]
                or sampling_contract.get("frame_counts") != {r["id"]: int(r["frames"]) for r in self.rows}):
            raise ValueError("Sampler contract does not match dataset view")
        if mode == "uniform":
            # Keep the legacy vectorized episode draw and per-row frame draws unchanged.
            indices = [(int(e), int(rng.integers(self.rows[e]["frames"])))
                       for e in rng.integers(len(self.rows), size=batch_size)]
            if not return_trace:
                return indices
            trace = [{"episode_id": self.rows[e]["id"], "episode_index": e, "start_frame": t, "branch": "uniform"}
                     for e, t in indices]
            return indices, trace
        if mode not in ("motion_balanced", "phase_balanced") or sampling_contract is None:
            raise ValueError(f"Unknown or missing sampler contract: {mode}")
        candidates = sampling_contract.get("candidate_starts")
        if not isinstance(candidates, dict) or set(candidates) != {r["id"] for r in self.rows}:
            raise ValueError("Motion-balanced sampler requires a complete candidate map")
        if sampling_contract.get("candidate_starts_sha256") != digest(candidates):
            raise ValueError("Motion candidate hash mismatch")
        probability = sampling_contract["motion_branch_probability"]
        indices, trace = [], []
        for _ in range(batch_size):
            episode = int(rng.integers(len(self.rows)))
            episode_id = self.rows[episode]["id"]
            if rng.random() < probability:
                starts = candidates[episode_id]
                start = int(starts[int(rng.integers(len(starts)))])
                branch = "motion"
            else:
                start = int(rng.integers(self.rows[episode]["frames"]))
                branch = "uniform"
            indices.append((episode, start))
            trace.append({"episode_id": episode_id, "episode_index": episode, "start_frame": start, "branch": branch})
        return (indices, trace) if return_trace else indices

    def batch(self, indices, device):
        import torch
        result = {k: [] for k in FEATURES}
        result["action_is_pad"] = []
        for episode, t in indices:
            row, data = self.rows[episode], self.arrays[episode]
            n = row["frames"]
            if not 0 <= t < n:
                raise IndexError("Chunk start outside episode")
            steps = t + np.arange(self.chunk_size)
            result["action"].append(data["action"][np.minimum(steps, n - 1)])
            result["action_is_pad"].append(steps >= n)
            result["observation.state"].append(data["observation.state"][t])
            for camera in FEATURES[1:3]:
                result[camera].append(data[camera][t].transpose(2, 0, 1))
        if self.task_reference is not None:
            joined = [np.concatenate([row, self.task_reference_values[episode]])
                      for row, (episode, _) in zip(result["observation.state"], indices)]
            result["observation.state"] = joined
        tensors = {k: torch.as_tensor(np.asarray(v).copy(), device=device) for k, v in result.items()}
        normalized = normalize(tensors, self.bundle["stats"], self.task_reference)
        if self.control_channels is not None:
            from .control_memory import append_channels
            normalized = append_channels(normalized, np.asarray([self.control_channels[e][t] for e, t in indices]))
        return normalized


def normalize(batch, stats, task_reference=None):
    import torch
    task_reference = task_reference_contract(task_reference)
    result = dict(batch)
    widened = task_reference["concat_into"] if task_reference is not None else None
    for key in ("observation.state", "action"):
        if key in result and key != widened:
            x = result[key].float()
            result[key] = (x - torch.tensor(stats[key]["mean"], device=x.device)) / torch.tensor(stats[key]["std"], device=x.device)
    for key in FEATURES[1:3]:
        x = result[key].float() / 255.
        result[key] = (x - torch.tensor([.485, .456, .406], device=x.device)[None, :, None, None]) / torch.tensor([.229, .224, .225], device=x.device)[None, :, None, None]
    if task_reference is not None and task_reference["concat_into"] in result:
        key = task_reference["concat_into"]
        x = result[key].float()
        mean = torch.tensor(list(stats[key]["mean"]) + list(task_reference["center"]), device=x.device)
        std = torch.tensor(list(stats[key]["std"]) + list(task_reference["scale"]), device=x.device)
        if (x.shape[-1],) != tuple(mean.shape):
            raise ValueError("Task-reference channel width does not match the contract")
        result[key] = (x - mean) / std
    return result
