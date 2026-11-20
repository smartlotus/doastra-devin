"""Exact dataset view methods copied from the current CubePlace source.
Only supplied, independently verified portable bundles are accepted; no runtime imports.
"""
from pathlib import Path
import numpy as np
from portable_unit.manifest import digest

def inside(path):
    p=Path(path)
    if not p.is_absolute():raise ValueError("An explicit verified dataset root is required")
    return p.resolve()

def verify_dataset(*args,**kwargs):
    raise ValueError("Use cubeplace_unit.adapter.verify and pass its bundle explicitly")

FEATURES = ("observation.state", "observation.images.cam_top", "observation.images.cam_side", "action")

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
