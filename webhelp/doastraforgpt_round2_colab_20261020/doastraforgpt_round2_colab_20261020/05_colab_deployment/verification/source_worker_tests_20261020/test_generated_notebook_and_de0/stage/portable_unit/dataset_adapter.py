"""Round-2 PushT arrays with lazy mmap images and exact registered normalization."""
from collections import Counter
import copy
from pathlib import Path
import numpy as np
from .manifest import inside, digest

CONDITIONS = ("home", "target_x_p030")
KEYS = ("cam_top", "cam_side", "joint_state", "action_xy")


def validate_selection(m):
    if m["line_id"] != "mainline_pusht":
        raise ValueError("This backend implements PushT only; CubePlace/Can need their own adapters")
    e = m["experiment"]
    if e["dose_sizes"] != [24, 96] or e["updates_per_model"] != 5000:
        raise ValueError("Expected the new 24/96, final5000 contract")
    if (e["micro_batch"], e["accumulation"], e["effective_batch"]) != (4, 4, 16):
        raise ValueError("Registered effective batch differs")
    seeds = e["optimization_seeds"]
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Three explicit unique optimizer seeds required")
    order = e["model_order"]
    expected = {(size, seed) for size in (24, 96) for seed in seeds}
    if len(order) != 6 or {(v["dose"], v["seed"]) for v in order} != expected:
        raise ValueError("Incomplete paired six-model order")
    if len({v["id"] for v in order}) != 6:
        raise ValueError("Duplicate model id")
    for i in (0, 2, 4):
        if order[i]["seed"] != order[i+1]["seed"] or order[i]["dose"] == order[i+1]["dose"]:
            raise ValueError("Freeze adjacent seed pairs")
    d = m["data"]
    small, large = d["small_episode_ids"], d["large_episode_ids"]
    if len(small) != 24 or len(set(small)) != 24 or len(large) != 96 or len(set(large)) != 96 or not set(small) <= set(large):
        raise ValueError("Independent nested 24/96 episodes not established")
    if d["normalization_fit_ids"] != small:
        raise ValueError("Shared statistics must fit the frozen base24 order")
    if d["normalization_sha256"] != digest(m["stats"]):
        raise ValueError("Statistics content identity differs")
    rows = m["episodes"]
    if len(rows) != 96 or {r["id"] for r in rows} != set(large):
        raise ValueError("Episode inventory does not equal frozen large dose")
    if len({r["root"] for r in rows}) != 96:
        raise ValueError("Repeated independent roots")
    if len({r["source_contract"] for r in rows}) != 1:
        raise ValueError("Mixed label/source contracts")
    by_id = {r["id"]: r for r in rows}
    for r in rows:
        if r["source"] != "simulation_expert" or r["split"] != "train" or r["label_qualified"] is not True:
            raise ValueError("Unqualified/non-training episode")
        if r["condition"] not in CONDITIONS or type(r["steps"]) is not int or r["steps"] < 1:
            raise ValueError("Bad condition or executed length")
        if not r.get("provenance_asset"):
            raise ValueError("Qualified source receipt asset required")
    for ids, count in ((small, 12), (large, 48)):
        if Counter(by_id[i]["condition"] for i in ids) != {k: count for k in CONDITIONS}:
            raise ValueError("Condition balance differs")
    eval_roots = e["evaluation_root_ids"]
    if len(eval_roots) != 48 or len(set(eval_roots)) != 48:
        raise ValueError("Freeze 48 distinct development evaluation roots")
    if set(r["root"] for r in rows) & set(eval_roots):
        raise ValueError("Training/evaluation root overlap")
    return by_id


class Sampler:
    """Condition, episode and anchor streams, matching p3a_data_scale.data.Sampler."""
    def __init__(self, rows, seed):
        self.rows = rows
        self.by_condition = [[i for i, row in enumerate(rows) if row["condition"] == c] for c in CONDITIONS]
        if any(not pool for pool in self.by_condition):
            raise ValueError("Both conditions required")
        self.rngs = [np.random.default_rng(np.random.SeedSequence([seed, offset])) for offset in (201020, 201021, 201022)]
        self.exposure = np.zeros(len(rows), np.int64)
        self.condition_exposure = np.zeros(2, np.int64)

    def draw(self, count):
        conditions = self.rngs[0].integers(0, 2, size=count)
        episode_uniform = self.rngs[1].random(count)
        anchor_uniform = self.rngs[2].random(count)
        samples = []
        for condition, u, v in zip(conditions, episode_uniform, anchor_uniform):
            pool = self.by_condition[int(condition)]
            episode = pool[min(len(pool)-1, int(u*len(pool)))]
            n = self.rows[episode]["steps"]
            anchor = min(n-1, int(v*n))
            self.exposure[episode] += 1
            self.condition_exposure[int(condition)] += 1
            samples.append((episode, anchor))
        return samples

    def state(self):
        return dict(rngs=[copy.deepcopy(r.bit_generator.state) for r in self.rngs],
                    exposure=self.exposure.tolist(), condition_exposure=self.condition_exposure.tolist())

    def restore(self, state):
        if len(state["rngs"]) != 3 or len(state["exposure"]) != len(self.rows):
            raise ValueError("Sampler shape mismatch")
        for rng, value in zip(self.rngs, state["rngs"]):
            rng.bit_generator.state = copy.deepcopy(value)
        self.exposure = np.asarray(state["exposure"], np.int64)
        self.condition_exposure = np.asarray(state["condition_exposure"], np.int64)


class Dataset:
    def __init__(self, root, manifest, ids):
        by_id = {r["id"]: r for r in manifest["episodes"]}
        self.rows = [by_id[i] for i in ids]
        self.stats = manifest["stats"]
        self.arrays = []
        for r in self.rows:
            arrays = {key: np.load(inside(root, r["arrays"][key]), mmap_mode="r", allow_pickle=False) for key in KEYS}
            n = r["steps"]
            for camera in ("cam_top", "cam_side"):
                if arrays[camera].dtype != np.uint8 or arrays[camera].shape != (n+1, 224, 224, 3):
                    raise ValueError("N+1 raw RGB224 observations required")
            if arrays["action_xy"].shape != (n, 2) or arrays["joint_state"].shape != (n+1, 5):
                raise ValueError("Executed action/state alignment differs")
            if not np.isfinite(arrays["joint_state"]).all() or not np.isfinite(arrays["action_xy"]).all():
                raise ValueError("Nonfinite action/state")
            self.arrays.append(arrays)

    def batch_numpy(self, indices):
        from .vendor_data import observation_numpy, action_window, normalize
        result = {k: [] for k in ("observation.images.cam_top", "observation.images.cam_side",
                                  "observation.state", "action", "action_is_pad")}
        for ep, t in indices:
            a, n = self.arrays[ep], self.rows[ep]["steps"]
            if not 0 <= t < n:
                raise ValueError("Terminal observation is not a legal anchor")
            obs = observation_numpy({c: a[c][t] for c in ("cam_top", "cam_side")}, a["joint_state"][t], self.stats)
            for k, v in obs.items():
                result[k].append(v)
            actions, pad = action_window(a["action_xy"], t, n)
            result["action"].append(normalize(actions, self.stats["action"]))
            result["action_is_pad"].append(pad)
        return {k: np.stack(v) for k, v in result.items()}

    def batch(self, indices, device):
        import torch
        return {k: torch.from_numpy(v).to(device) for k, v in self.batch_numpy(indices).items()}


def check_stats(root, m):
    base = Dataset(root, m, m["data"]["small_episode_ids"])
    for key, array_key in (("state", "joint_state"), ("action", "action_xy")):
        values = np.concatenate([a[array_key][:r["steps"]].astype(np.float64) for a, r in zip(base.arrays, base.rows)])
        actual = dict(mean=values.mean(0), std=np.maximum(values.std(0), 1e-6))
        for name in ("mean", "std"):
            if not np.allclose(actual[name], m["stats"][key][name], rtol=0, atol=1e-12):
                raise ValueError("Base24 normalization differs: " + key)
    if m["stats"]["images"]["mean"] != [.485, .456, .406] or m["stats"]["images"]["std"] != [.229, .224, .225]:
        raise ValueError("ImageNet constants differ")

