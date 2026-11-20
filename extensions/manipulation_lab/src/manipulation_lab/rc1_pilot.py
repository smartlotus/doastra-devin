"""RC1 pilot trainer: queue datasets, expert-pair alignment and consistency-armed ACT.

Implements the frozen contract ``L1_RC1_LOCAL_CONSISTENCY_PILOT_V1``
(reports/l1_model_master_20260929/m05_design/pilot/RC1_PILOT_PROTOCOL_DRAFT.json) on top of the
untouched lab modules:

* :func:`build_queue_dataset` assembles one recorded RC1 queue (schema ``rc1-joint-pair-v1``:
  24 home + 32 shifted attempts) into the lab's audited dataset format (schema 1) and proves it
  with the lab's own :func:`manipulation_lab.dataset.verify_dataset`.
* :func:`pair_alignment` reproduces the frozen collection calibration: progress-matched
  home/shifted pairs via ``research.generalization.rc1_consistency.pair_by_progress`` with the
  recorded absolute EE-site poses in the ``actions`` slot (the CubePlace action channel is a
  per-step increment and cannot carry the translation relation directly), so the defect
  ``d_i = (ee_s(t) - ee_h(t)) - delta`` reproduces reports/rc1_collection_freeze/
  pair_calibration.json exactly (226 + 223 pairs, tau = 0.0075174733933145565 m, ESS 283.5/449).
* :func:`train_pilot` trains the three registered arms.  ``BC`` delegates to
  :func:`manipulation_lab.learning.train` verbatim.  ``UNIFORM_CONSISTENCY`` and
  ``VALIDITY_WEIGHTED`` run a copy of the lab loop whose only difference is the update step:
  one forward pass over a batch in which home and shifted partners share the batch, plus the
  RC1 consistency term.  No extra data draw and no extra model forward beyond the BC batch.

Normalisation convention (documented decision): the consistency term is computed in PHYSICAL
METRES.  The lab ``ChunkDataset`` normalises actions with dataset statistics, and the env turns
a normalised action channel into a physical per-step increment via ``spec.max_delta``
(``env.step``: ``candidate = target + action[:3] * max_delta``), so the reconstructed position
is ``anchor + cumsum(denorm(chunk[:, :2]) * max_delta)`` with the anchor the EE-site FK of the
same observation frame.  The recorded translation ``d`` and the FK anchor are physical
quantities, so the residual is unit-consistent.  A normalised-space reconstruction would force
``d`` to be rescaled by the data-dependent action std (silently coupling the term's weight to
dataset statistics) and cannot host an FK anchor at all, because the state statistics are joint
statistics, not site-position statistics.  The BC term keeps the registered lab loss (normalised
ACT L1 + KL) in both arm families, i.e. the BC component of the consistency arms is the same
recipe the BC control arm runs; each additive term is internally unit-consistent.
"""
from __future__ import annotations

from dataclasses import asdict
import io
import math
import os
import time
from pathlib import Path

import numpy as np

from .budget import (BUDGET_CONTRACT_VERSION, BudgetSession, budget_contract,
                     recover_budget_state)
from .dataset import FEATURES, ChunkDataset, verify_dataset
from .ee_fk import EeSiteFK
from .learning import (TrainSpec, load_checkpoint, model, newest_committed_checkpoint,
                       restore_rng, rng_state, runtime_identity, seed_all, tensor_digest,
                       train, validation)
from .runner import report
from .runtime import (RunLock, archive_dead_worker_lock, preflight, require_dedicated_gpu,
                      should_stop, stop_path)
from .specs import TaskSpec
from .storage import (ROOT, archive_sources, atomic_write, digest, file_hash, identity, inside,
                      read_json, write_json)
from .telemetry import durable_elapsed, progress

#: Registered pilot arms (RC1_PILOT_PROTOCOL_DRAFT.json "arms").
ARMS = ("BC", "UNIFORM_CONSISTENCY", "VALIDITY_WEIGHTED")
#: Frozen tau (m) from reports/rc1_collection_freeze/pair_calibration.json: the median recorded
#: defect magnitude over the pooled 449 queue pairs, floored at the preregistered 1e-3 m.  Bound
#: before any model result; never refit on outcomes.
TAU_FROZEN_M = 0.0075174733933145565
#: Registered uniform-consistency coefficient (w = 1, lam = 1).
UNIFORM_LAMBDA = 1.0
#: Sampler schema recorded in training receipts for the two consistency arms.
PAIR_SAMPLER_SCHEMA = "rc1-pair-sampler-v1"
#: Planar position channels of the 4-channel action chunk.
POSITION_CHANNELS = 2
_RC1_CONSISTENCY = None


def _research_root():
    """Repo root that carries ``research/generalization/rc1_consistency.py`` (read-only import)."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "research/generalization/rc1_consistency.py").is_file():
            return parent
    raise ImportError("research/generalization/rc1_consistency.py not found above the lab package")


def _rc1():
    """Lazily import the frozen RC1 design module (CPU-offline machinery; it trains nothing)."""
    global _RC1_CONSISTENCY
    if _RC1_CONSISTENCY is None:
        import sys
        root = str(_research_root())
        if root not in sys.path:
            sys.path.insert(0, root)
        from research.generalization import rc1_consistency
        _RC1_CONSISTENCY = rc1_consistency
    return _RC1_CONSISTENCY


# ---------------------------------------------------------------------------
# Queue dataset assembly
# ---------------------------------------------------------------------------

def build_queue_dataset(recorded_run, out_dir, *, hold_out=2):
    """Assemble the lab dataset format (schema 1) from one recorded RC1 queue.

    Home and shifted attempts are ALL training material: every successful episode becomes a
    bundle row (id = digest({queue, seed, condition})[:20], group = digest({task, seed})), the
    manifest attempts are carried with their outcome, splits are the deterministic sorted-id
    hold-out (validation hold_out//2, test the remainder, train the rest), statistics are
    computed from TRAIN rows only, and the result must pass ``verify_dataset``.
    """
    recorded_run, out = inside(recorded_run), inside(out_dir)
    if type(hold_out) is not int or hold_out < 2:
        raise ValueError("hold_out must be an integer >= 2")
    summary = report(recorded_run)
    if summary["complete"] != summary["expected"] or not summary["rendered"]:
        raise ValueError("Dataset requires completed, audited RGB expert runs")
    manifest = read_json(recorded_run / "manifest.json")
    collection = manifest["identity"]["rc1_collection"]
    task_contract = {"spec": manifest["identity"]["spec"],
                     "environment": manifest["identity"]["files"]["src/manipulation_lab/env.py"]}
    receipts = {row["index"]: row for row in summary["episodes"]}
    rows, attempts, groups = [], [], set()
    for attempt in manifest["attempts"]:
        index = attempt["index"]
        receipt = receipts[index]
        group = digest({"task": task_contract, "seed": attempt["seed"]})
        if group in groups:
            raise ValueError("Duplicate source/reset lineage; derived episodes must not cross splits")
        groups.add(group)
        attempts.append({"run": str(recorded_run), "index": index, "seed": attempt["seed"],
                         "condition": attempt["condition"], "base_seed": attempt.get("base_seed"),
                         "axis": attempt.get("axis"), "sign": attempt.get("sign"),
                         "delta": attempt.get("delta"), "success": receipt["success"],
                         "termination": receipt["termination"], "group": group})
        if not receipt["success"]:
            continue
        with np.load(recorded_run / "episodes" / f"{index:03d}" / "trace.npz", allow_pickle=False) as data:
            rows.append({
                "id": digest({"queue": collection["queue"], "seed": attempt["seed"],
                              "condition": attempt["condition"]})[:20],
                "group": group, "seed": attempt["seed"], "frames": receipt["steps"],
                "source_run": str(recorded_run), "source_index": index,
                "trace_sha256": receipt["trace_sha256"],
                "source_manifest_sha256": file_hash(recorded_run / "manifest.json"),
                "initial_object": data["object_pose"][0].tolist(),
                "initial_goal": data["goal_pose"][0].tolist()})
    if len(rows) < 6 or len(rows) <= hold_out:
        raise ValueError("Need at least six successful episodes and more rows than the hold-out")
    if out.exists():
        raise FileExistsError(f"dataset already exists: {out}")
    out.mkdir(parents=True, exist_ok=False)
    with RunLock(out):
        progress(out, "prepare", "RUNNING", 0, len(rows), elapsed=0., budget=None)
        ordered = sorted(rows, key=lambda row: row["id"])
        splits = {"train": [row["id"] for row in ordered[hold_out:]],
                  "validation": [row["id"] for row in ordered[:hold_out // 2]],
                  "test": [row["id"] for row in ordered[hold_out // 2:hold_out]]}
        stats_samples = {"observation.state": [], "action": []}
        for row in rows:
            row["files"] = {}
            with np.load(Path(row["source_run"]) / "episodes" / f"{row['source_index']:03d}" / "trace.npz",
                         allow_pickle=False) as data:
                for key in FEATURES:
                    value = data[key][:(row["frames"] if key == "action" else row["frames"] + 1)]
                    relative = f"episodes/{row['id']}/{key}.npy"
                    buffer = io.BytesIO()
                    np.save(buffer, value, allow_pickle=False)
                    atomic_write(out / relative, buffer.getvalue())
                    row["files"][key] = {"path": relative, "sha256": file_hash(out / relative)}
                    if row["id"] in splits["train"] and key in stats_samples:
                        stats_samples[key].append(value[:row["frames"]])
        stats = {}
        for key, samples in stats_samples.items():
            data = np.concatenate(samples).astype(np.float64)
            stats[key] = {"mean": data.mean(0).tolist(),
                          "std": np.maximum(data.std(0), 1e-3).tolist()}
        geometry = np.asarray([row["initial_object"][:2] + row["initial_goal"][:2] for row in rows])
        purpose = ("development_only"
                   if manifest["identity"]["purpose"] == "development_only" else "research")
        bundle = {"schema": 1, "purpose": purpose, "source": "simulation_expert",
                  "task_contract": task_contract, "split_seed": None,
                  "split_rule": "deterministic sorted-episode-id hold-out; no RNG",
                  "hold_out": hold_out, "episodes": rows, "attempts": attempts, "splits": splits,
                  "stats": stats, "stats_from": splits["train"],
                  "image_transform": "fixed_imagenet_mean_std",
                  "coverage": {"columns": ["object_x", "object_y", "goal_x", "goal_y"],
                               "min": geometry.min(0).tolist(), "max": geometry.max(0).tolist(),
                               "interpretation": "empirical coordinate bounds, not reachable-space coverage"},
                  "rc1": {"queue": collection["queue"], "recorded_run": str(recorded_run),
                          "recorded_manifest_sha256": file_hash(recorded_run / "manifest.json"),
                          "delta_m": collection["delta_m"], "axes": collection["axes"]}}
        write_json(out / "bundle.json", {"payload": bundle, "sha256": digest(bundle)})
        verify_dataset(out)
        result = {"path": str(out), "queue": collection["queue"], "attempted": len(attempts),
                  "accepted": len(rows), "split_counts": {k: len(v) for k, v in splits.items()},
                  "purpose": purpose}
        progress(out, "prepare", "COMPLETE", len(rows), len(rows), elapsed=0.,
                 accepted=len(rows), attempted=len(attempts),
                 split_counts=result["split_counts"])
        return result


# ---------------------------------------------------------------------------
# Expert pair alignment (frozen calibration reproduction)
# ---------------------------------------------------------------------------

def pair_alignment(recorded_run):
    """Per-shifted-attempt progress-matched alignment records (deterministic).

    Each record carries the attempt's axis/sign/delta, the home/shifted episode indices and one
    entry per progress-matched pair with the home/shifted frame indices, the aligned EE poses and
    the recorded defect ``(ee_s - ee_h) - delta``.  The ``actions`` slot of
    ``pair_by_progress`` carries the recorded absolute EE-site XY (n+1, 2); the CubePlace action
    channel is a per-step increment, so it cannot carry the translation relation directly (same
    convention as reports/rc1_collection_freeze/pair_calibration.json).  Unpairable attempts are
    recorded with an ``error`` (shortfall), never silently retried.
    """
    recorded_run = inside(recorded_run)
    manifest = read_json(recorded_run / "manifest.json")
    attempts = sorted(manifest["attempts"], key=lambda attempt: attempt["index"])
    collection = manifest["identity"].get("rc1_collection", {})
    episodes = {}
    for attempt in attempts:
        directory = recorded_run / "episodes" / f"{attempt['index']:03d}"
        receipt = read_json(directory / "episode.json")
        with np.load(directory / "trace.npz", allow_pickle=False) as blob:
            object_xy = blob["object_pose"][:, :2].astype(np.float64)
            goal_xy = blob["goal_pose"][:, :2].astype(np.float64)
            episodes[attempt["index"]] = {
                "attempt": attempt, "receipt": receipt,
                "ee_xy": blob["ee_pose"][:, :2].astype(np.float64),
                "dxy": np.linalg.norm(object_xy - goal_xy, axis=1)}
    home_by_seed = {row["attempt"]["seed"]: index
                    for index, row in episodes.items() if row["attempt"]["condition"] == "home"}
    records = []
    for index in sorted(episodes):
        attempt = episodes[index]["attempt"]
        if attempt["condition"] != "shifted":
            continue
        axis, delta = attempt["axis"], float(attempt["delta"])
        vector = [delta if axis == 0 else 0.0, delta if axis == 1 else 0.0]
        record = {"queue": collection.get("queue"), "shifted_episode": index,
                  "shifted_seed": attempt["seed"], "home_seed": attempt["base_seed"],
                  "axis": axis, "sign": attempt["sign"], "delta": delta, "delta_vector": vector,
                  "pairs": []}
        home_index = home_by_seed.get(attempt["base_seed"])
        if home_index is None:
            record["error"] = "home partner episode absent from the recorded queue"
            records.append(record)
            continue
        record["home_episode"] = home_index
        home, shifted = episodes[home_index], episodes[index]
        try:
            pairs = _rc1().pair_by_progress(
                {"actions": home["ee_xy"], "dxy": home["dxy"]},
                {"actions": shifted["ee_xy"], "dxy": shifted["dxy"]},
                np.asarray(vector, dtype=np.float64))
        except ValueError as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            records.append(record)
            continue
        for pair in pairs:
            record["pairs"].append({
                "quantile": pair["quantile"], "home_frame": pair["home_index"],
                "shifted_frame": pair["shifted_index"],
                "ee_home": np.asarray(pair["action_home"], dtype=np.float64).tolist(),
                "ee_shifted": np.asarray(pair["action_shifted"], dtype=np.float64).tolist(),
                "delta": pair["delta"].tolist(),
                "defect": (pair["action_shifted"] - pair["action_home"] - pair["delta"]).tolist(),
                "mask_alignment": bool(pair["mask_alignment"]),
                "mask_phase": bool(pair["mask_phase"])})
        records.append(record)
    return records


def training_pairs(recorded_run, bundle):
    """Train-restricted pair table for the consistency arms (deterministic order).

    A pair contributes only when both members are successful bundle rows AND both sit in the
    train partition, so the consistency term never trains on a held-out episode; pairs whose
    aligned frame is not a valid chunk start are dropped (the registered quantiles never select
    one; the guard keeps the sampler inside ``ChunkDataset.batch``).
    """
    train_ids = set(bundle["splits"]["train"])
    rows = {row["seed"]: row for row in bundle["episodes"]}
    table = []
    for record in pair_alignment(recorded_run):
        home, shifted = rows.get(record["home_seed"]), rows.get(record["shifted_seed"])
        if home is None or shifted is None:
            continue
        if home["id"] not in train_ids or shifted["id"] not in train_ids:
            continue
        for pair in record["pairs"]:
            if not (0 <= pair["home_frame"] < home["frames"]
                    and 0 <= pair["shifted_frame"] < shifted["frames"]):
                continue
            table.append({"home_episode": home["id"], "home_frame": pair["home_frame"],
                          "shifted_episode": shifted["id"], "shifted_frame": pair["shifted_frame"],
                          "axis": record["axis"], "sign": record["sign"],
                          "delta": pair["delta"], "defect": pair["defect"],
                          "mask_alignment": float(pair["mask_alignment"]),
                          "mask_phase": bool(pair["mask_phase"])})
    return table


def _weighted_pair_table(recorded_run, bundle, arm, tau):
    """Pair table with the registered validity weights and the ESS gate record.

    ``w_i = exp(-|d_i|^2 / tau^2) * mask_alignment_i`` for VALIDITY_WEIGHTED (tau frozen) and
    ``w_i = 1`` for UNIFORM_CONSISTENCY.  The frozen calibration ESS (283.5/449) uses the
    alignment mask, so the phase flag is recorded per pair but not multiplied into the weight.
    """
    rc1 = _rc1()
    pairs = training_pairs(recorded_run, bundle)
    if not pairs:
        raise ValueError("No train-restricted progress-matched pairs; pair validity fails for this queue")
    defects = np.asarray([pair["defect"] for pair in pairs], dtype=np.float64)
    masks = np.asarray([pair["mask_alignment"] for pair in pairs], dtype=np.float64)
    if arm == "VALIDITY_WEIGHTED":
        tau = TAU_FROZEN_M if tau is None else float(tau)
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be finite and positive")
        weights = rc1.validity_weights(defects, tau, masks)
    elif arm == "UNIFORM_CONSISTENCY":
        tau, weights = None, masks.copy()
    else:
        raise ValueError(f"Unknown arm: {arm}")
    for pair, weight in zip(pairs, weights):
        pair["weight"] = float(weight)
    gate = rc1.ess_gate(weights)
    return pairs, tau, gate


# ---------------------------------------------------------------------------
# Position reconstruction (physical metres; shared by training and unit tests)
# ---------------------------------------------------------------------------

def physical_increments(chunk, action_mean, action_std):
    """Denormalise a policy chunk's first two channels with the dataset action statistics.

    Works on numpy arrays and torch tensors; the result is the per-step position command in the
    action's own (normalised-command) units, which the env scales by ``spec.max_delta``.
    """
    return chunk[..., :POSITION_CHANNELS] * action_std[:POSITION_CHANNELS] + action_mean[:POSITION_CHANNELS]


def reconstruct_positions(anchor_xy, increments):
    """``pos[..., h, :] = anchor[..., :] + sum_{k<=h} increments[..., k, :]``.

    One anchor per chunk: the EE-site FK of the observation frame that produced the chunk (the
    RC0 rule), never re-anchored mid-chunk.  Supports numpy arrays and torch tensors.
    """
    return anchor_xy[..., None, :] + increments.cumsum(-2)


def _fk_anchors(fk, train_data, indices, device):
    """EE-site XY anchor per batch row from the RAW served joint state (never normalised)."""
    import torch
    states = np.stack([np.asarray(train_data.arrays[episode]["observation.state"][start],
                                  dtype=np.float32) for episode, start in indices])
    xyz = fk.site_xyz(states)[:, :POSITION_CHANNELS]
    return torch.as_tensor(np.ascontiguousarray(xyz), dtype=torch.float32, device=device)


def _consistency_term(*, policy_chunk, slots, pairs, anchors, action_stats, max_delta, lam, device,
                      action_is_pad=None):
    """``lam * (sum_i w_i * |(pos(pi(o_i^d)) - pos(pi(o_i))) - d_i|_1) / (sum_i w_i)`` in metres.

    The reduction mirrors ``rc1_consistency.consistency_loss``'s registered weighted mean
    (per-pair L1 over the chunk horizon and the two planar channels; the 0 fallback when the
    weight mass vanishes).  Uses only the BC batch's single forward pass (the captured chunk).

    ``action_is_pad`` (batch rows x chunk horizon) repairs the padding defect: both partners of a
    pair are masked with the intersection of their valid steps, a pair with no valid step drops out
    of the denominator instead of contributing padding residuals, and a zero weight mass still
    returns a differentiable zero.  Omitting it reproduces the original RC1 formula exactly, which
    is what the historical runs executed.
    """
    import torch
    mean = torch.as_tensor(np.asarray(action_stats["mean"][:POSITION_CHANNELS], dtype=np.float32),
                           device=device)
    std = torch.as_tensor(np.asarray(action_stats["std"][:POSITION_CHANNELS], dtype=np.float32),
                          device=device)
    increments = physical_increments(policy_chunk, mean, std) * float(max_delta)
    positions = reconstruct_positions(anchors, increments)
    home = torch.stack([positions[slot["home"]] for slot in slots])
    shifted = torch.stack([positions[slot["shifted"]] for slot in slots])
    deltas = torch.as_tensor(np.asarray([pairs[slot["pair"]]["delta"] for slot in slots],
                                        dtype=np.float32), device=device)
    weights = torch.as_tensor(np.asarray([pairs[slot["pair"]]["weight"] for slot in slots],
                                         dtype=np.float32), device=device)
    residual = shifted - home - deltas[:, None, :]
    if action_is_pad is None:
        per_pair = residual.abs().sum(dim=(1, 2))
        support = weights
    else:
        valid = (~torch.as_tensor(action_is_pad, device=device).to(torch.bool)).to(residual.dtype)
        home_valid = torch.stack([valid[slot["home"]] for slot in slots])
        shifted_valid = torch.stack([valid[slot["shifted"]] for slot in slots])
        step_mask = home_valid * shifted_valid
        per_pair = (residual.abs() * step_mask.unsqueeze(-1)).sum(dim=(1, 2))
        support = weights * (step_mask.sum(dim=1) > 0).to(weights.dtype)
    total = support.sum()
    if float(total) <= 0:
        return torch.zeros((), device=device, dtype=positions.dtype)
    return lam * (support * per_pair).sum() / total


def _sample_row(train_data, episode, start, branch, pair):
    row = train_data.rows[episode]
    return {"episode_id": row["id"], "episode_index": episode, "start_frame": start,
            "branch": branch, "pair_index": pair}


def _draw_training_batch(rng, pairs, train_data, batch_size):
    """One update's samples: ``batch_size // 2`` progress-aligned pairs (+ one uniform row if odd).

    Both partners of a pair share the batch (contract requirement); exactly ``batch_size`` rows
    are produced, so there is no extra data draw and no extra model forward beyond the BC batch.
    """
    indices, trace, slots = [], [], []
    for _ in range(batch_size // 2):
        pick = int(rng.integers(len(pairs)))
        pair = pairs[pick]
        slots.append({"pair": pick, "home": len(indices), "shifted": len(indices) + 1})
        indices.extend([(pair["home_row"], pair["home_frame"]),
                        (pair["shifted_row"], pair["shifted_frame"])])
        trace.extend([_sample_row(train_data, pair["home_row"], pair["home_frame"], "pair_home", pick),
                      _sample_row(train_data, pair["shifted_row"], pair["shifted_frame"],
                                  "pair_shifted", pick)])
    for _ in range(batch_size % 2):
        episode = int(rng.integers(len(train_data.rows)))
        start = int(rng.integers(train_data.rows[episode]["frames"]))
        indices.append((episode, start))
        trace.append(_sample_row(train_data, episode, start, "uniform", None))
    return indices, trace, slots


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_pilot(run, dataset, spec, *, arm, tau=None, lam=None, fk=None, resume=False,
                pause_after=None, _monotonic_clock=None, _wall_clock=None):
    """Train one RC1 pilot arm.

    ``BC`` delegates to ``learning.train`` (identical recipe).  The two consistency arms run the
    lab loop with the consistency term of the frozen protocol added to the update step; the
    identity records arm/tau/lam/pair-table digest so resume drift checks cover them.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown RC1 arm: {arm}")
    if arm == "BC":
        return train(run, dataset, spec, resume=resume, pause_after=pause_after,
                     _monotonic_clock=_monotonic_clock, _wall_clock=_wall_clock)
    if arm == "VALIDITY_WEIGHTED" and lam is None:
        raise ValueError("VALIDITY_WEIGHTED requires a calibrated lam")
    if lam is None:
        lam = UNIFORM_LAMBDA
    lam = float(lam)
    if not math.isfinite(lam) or lam < 0:
        raise ValueError("lam must be finite and non-negative")
    return _train_consistency(run, dataset, spec, arm=arm, tau=tau, lam=lam, fk=fk, resume=resume,
                              pause_after=pause_after, _monotonic_clock=_monotonic_clock,
                              _wall_clock=_wall_clock)


def _train_consistency(run, dataset, spec, *, arm, tau, lam, fk, resume, pause_after,
                       _monotonic_clock, _wall_clock):
    """The lab training loop with the RC1 consistency update step (learning.train's structure)."""
    import psutil
    import torch
    run, dataset = inside(run), inside(dataset)
    worker_created_epoch = psutil.Process().create_time()
    if spec.train_subset_manifest is not None or spec.train_episode_manifest is not None:
        raise ValueError("RC1 pilot arms use the plain uniform train partition")
    if spec.sampling_mode != "uniform":
        raise ValueError("RC1 consistency arms require uniform sampling")
    bundle = verify_dataset(dataset)
    if spec.purpose == "research" and bundle["purpose"] != "research":
        raise ValueError("Development data cannot enter formal training")
    allowed = ROOT / (".runtime/training" if spec.purpose == "development_only" else "runs/training")
    if allowed not in run.parents:
        raise ValueError("Training run outside its profile root")
    recorded_run = bundle["rc1"]["recorded_run"]
    pairs, tau, ess_gate = _weighted_pair_table(recorded_run, bundle, arm, tau)
    train_data = ChunkDataset(dataset, "train", spec.chunk_size, bundle=bundle,
                              task_reference=spec.task_reference)
    valid_data = ChunkDataset(dataset, "validation", spec.chunk_size, bundle=bundle,
                             task_reference=spec.task_reference)
    positions = {row["id"]: index for index, row in enumerate(train_data.rows)}
    sampler_pairs = [{**pair, "home_row": positions[pair["home_episode"]],
                      "shifted_row": positions[pair["shifted_episode"]]} for pair in pairs]
    fk = fk or EeSiteFK()
    sampler_seed = spec.sampler_seed if spec.sampler_seed is not None else spec.seed + 1
    sampling_contract = {
        "schema_version": PAIR_SAMPLER_SCHEMA,
        "algorithm": "progress_pair_then_uniform_row_v1",
        "partition": "train",
        "episode_ids": [row["id"] for row in train_data.rows],
        "frame_counts": {row["id"]: int(row["frames"]) for row in train_data.rows},
        "row_universe_contract": train_data.sampling_contract(mode="uniform"),
        "pair_count": len(sampler_pairs),
        "pair_table_sha256": digest(sampler_pairs),
        "pairs_per_update": spec.batch_size // 2,
        "unpaired_rows_per_update": spec.batch_size % 2,
        "sampler_seed": sampler_seed,
        "consistency_space": "physical_metres",
    }
    gpu = require_dedicated_gpu(spec.device)
    rc1_identity = {
        "arm": arm, "tau_m": tau, "lam": lam,
        "loss": ("BC + mean_i |(pos(pi(o_i^d)) - pos(pi(o_i))) - d_i|_1 over aligned pairs, w_i = 1"
                 if arm == "UNIFORM_CONSISTENCY" else
                 "BC + lam * (sum_i w_i |(pos(pi(o_i^d)) - pos(pi(o_i))) - d_i|_1) / (sum_i w_i), "
                 "w_i = exp(-|d_i|^2 / tau^2) * mask_alignment_i"),
        "normalization": ("physical metres: denormalised policy chunk (dataset action stats) x "
                          "spec.max_delta, cumulated over the chunk horizon, plus the EE-site FK "
                          "anchor of the same observation frame"),
        "pair_table_sha256": digest(sampler_pairs), "pair_count": len(sampler_pairs),
        "ess": ess_gate, "queue": bundle["rc1"]["queue"], "recorded_run": recorded_run,
    }
    ident = {"training": asdict(spec), "dataset": str(dataset),
             "dataset_sha256": file_hash(dataset / "bundle.json"),
             "training_subset_manifest_sha256": None, "training_dose_manifest_sha256": None,
             "sampling": sampling_contract,
             "code": identity(TaskSpec(**bundle["task_contract"]["spec"]), True),
             "runtime": runtime_identity(), "gpu": gpu, "rc1": rc1_identity}
    key = digest(ident)
    contract = budget_contract(spec)
    if resume:
        prior_manifest = read_json(run / "manifest.json")
        if prior_manifest["identity"] != ident:
            raise ValueError("Training identity/config/data/runtime drift")
        if prior_manifest.get("budget_contract") != contract:
            raise ValueError("Training budget contract drift or missing v2 contract")
        if file_hash(run / "source.zip") != prior_manifest["source_archive_sha256"]:
            raise ValueError("Training source archive changed")
        archive_dead_worker_lock(run)

    with RunLock(run):
        if resume:
            manifest = read_json(run / "manifest.json")
            if manifest["identity"] != ident:
                raise ValueError("Training identity/config/data/runtime drift")
            if manifest.get("budget_contract") != contract:
                raise ValueError("Training budget contract drift or missing v2 contract")
            if file_hash(run / "source.zip") != manifest["source_archive_sha256"]:
                raise ValueError("Training source archive changed")
            if (run / "TRAINING_REPORT.json").exists():
                prior_report = read_json(run / "TRAINING_REPORT.json")
                if prior_report.get("complete"):
                    state = load_checkpoint(prior_report["checkpoint"])
                    if state["identity"] != key or state["step"] != spec.updates:
                        raise ValueError("Completed training checkpoint mismatch")
                    return prior_report
            if stop_path(run).exists():
                stop_path(run).unlink()
            preflight(render=spec.device == "cuda", scope=spec.resource_scope, run=run)
            ledger = read_json(run / "BUDGET_LEDGER.json")
            progress_row = read_json(run / "progress.json") if (run / "progress.json").exists() else None
            wall_clock = _wall_clock or time.time
            recovered = recover_budget_state(
                ledger, contract, durable_active_seconds=durable_elapsed(run),
                progress=progress_row, now_epoch=wall_clock())
            prior_active = recovered["prior_active_seconds"]
            if prior_active >= spec.max_seconds:
                raise ValueError("Active-time cap is spent; this training run cannot be resumed")
            run_started_epoch = recovered["run_started_at_epoch"]
            stage_seconds = recovered["stage_seconds"]
            sessions = recovered["sessions"]
        else:
            preflight(render=spec.device == "cuda", scope=spec.resource_scope, run=run)
            run.mkdir(parents=True, exist_ok=False)
            source_hash = archive_sources(run, ident["code"])
            write_json(run / "manifest.json", {
                "identity": ident, "identity_hash": key, "source_archive_sha256": source_hash,
                "budget_contract": contract,
            })
            prior_active, stage_seconds, sessions = 0.0, {}, []
            run_started_epoch = worker_created_epoch
            wall_clock = _wall_clock or time.time

        monotonic_clock = _monotonic_clock or time.monotonic
        session = BudgetSession(
            contract, prior_active_seconds=prior_active, run_started_at_epoch=run_started_epoch,
            stage_seconds=stage_seconds, monotonic_clock=monotonic_clock, wall_clock=wall_clock)
        session_started_epoch = wall_clock()
        sessions.append({
            "pid": os.getpid(), "process_created_at_epoch": worker_created_epoch,
            "active_started_at_epoch": session_started_epoch, "active_seconds_at_start": prior_active,
            "active_seconds_at_last_write": prior_active, "status": "RUNNING",
        })

        def write_ledger(status):
            now = wall_clock()
            elapsed_seconds = session.elapsed()
            current = sessions[-1]
            current.update(active_seconds_at_last_write=elapsed_seconds,
                           last_updated_at_epoch=now, status=status)
            if status != "RUNNING":
                current["ended_at_epoch"] = now
            row = session.snapshot(status=status, updated_at_epoch=now)
            row["sessions"] = [dict(item) for item in sessions]
            row["budget_events"] = [dict(item) for item in budget_events]
            row["recovery_gap_upper_bound_seconds"] = recovered["recovery_gap_upper_bound_seconds"] if resume else 0.0
            row["reconciled_durable_elapsed_seconds"] = recovered["reconciled_durable_elapsed_seconds"] if resume else 0.0
            write_json(run / "BUDGET_LEDGER.json", row, replace=True)
            write_json(run / "elapsed.json", {
                "seconds": elapsed_seconds, "active_total_seconds": elapsed_seconds,
                "wall_seconds": row["wall_seconds"], "budget_contract_version": BUDGET_CONTRACT_VERSION,
                "status": status,
            }, replace=True)
            return row

        def publish(status, progress_status, done, **details):
            row = write_ledger(status)
            progress(
                run, "train", progress_status, done, spec.updates,
                elapsed=row["active_total_seconds"], budget=spec.max_seconds,
                active_total_seconds=row["active_total_seconds"], wall_seconds=row["wall_seconds"],
                budget_contract_version=BUDGET_CONTRACT_VERSION, budget_status=status,
                budget_compliant=row["active_total_seconds"] <= spec.max_seconds,
                stage_seconds=row["stage_seconds"], **details)
            return row

        step, losses, sample_trace = 0, [], []
        budget_events = recovered["budget_events"] if resume else []
        initial_digest, initial_validation = None, None
        final_validation, final_validation_skip_reason = None, None
        validation_history = []
        policy = optimizer = rng = None
        restored = None

        def persist_sampling_trace(status):
            trace_path = run / "SAMPLING_TRACE.json"
            write_json(trace_path, {
                "schema_version": "sampling-trace-v1", "status": status,
                "run": str(run), "training_identity": key,
                "sampling_contract": sampling_contract,
                "updates_recorded": len(sample_trace), "updates": sample_trace,
            }, replace=True)
            return file_hash(trace_path)

        def committed_checkpoint_path():
            latest_path = run / "LATEST.json"
            if not latest_path.is_file():
                return None
            latest = read_json(latest_path)
            checkpoint_path = inside(run / latest["path"])
            receipt_path, state_path = checkpoint_path / "checkpoint.json", checkpoint_path / "state.pt"
            if latest.get("step") != step or not receipt_path.is_file() or not state_path.is_file():
                return None
            receipt = read_json(receipt_path)
            if receipt.get("step") != step or receipt.get("identity") != key:
                return None
            return checkpoint_path

        def terminalize(status, *, reason, checkpoint_path=None, model_digest=None,
                        parameters_changed=None, preserve_existing_trace=False):
            active_seconds = session.freeze()
            if active_seconds > spec.max_seconds:
                status = "BUDGET_OVERRUN"
            budget_compliant = active_seconds <= spec.max_seconds
            checkpoint_path = checkpoint_path or committed_checkpoint_path()
            checkpoint_committed = checkpoint_path is not None
            updates_complete = step == spec.updates
            validation_complete = final_validation is not None and math.isfinite(final_validation)
            complete = (status == "COMPLETE" and updates_complete and checkpoint_committed
                        and budget_compliant and validation_complete)
            if not complete and status == "COMPLETE":
                status = "BUDGET_EXHAUSTED"
            if preserve_existing_trace and (run / "SAMPLING_TRACE.json").is_file():
                trace_hash = file_hash(run / "SAMPLING_TRACE.json")
            else:
                trace_hash = persist_sampling_trace("complete" if complete else "partial")
            budget_at_report = session.snapshot(status=status)
            stage_at_report = budget_at_report["stage_seconds"]
            report_row = {
                "run": str(run), "steps": step, "planned": spec.updates,
                "complete": complete, "updates_complete": updates_complete,
                "checkpoint_committed": checkpoint_committed, "budget_compliant": budget_compliant,
                "validation_complete": validation_complete, "status": status, "budget_status": status,
                "budget_contract_version": BUDGET_CONTRACT_VERSION, "budget_contract": contract,
                "budget_events": [dict(item) for item in budget_events],
                "active_total_seconds": active_seconds,
                "accounted_active_stage_seconds": budget_at_report["accounted_active_stage_seconds"],
                "unattributed_active_seconds": budget_at_report["unattributed_active_seconds"],
                "wall_seconds": max(0.0, wall_clock() - run_started_epoch),
                "overrun_seconds": max(0.0, active_seconds - spec.max_seconds),
                "purpose": spec.purpose, "seconds": active_seconds,
                "initial_validation_l1": initial_validation, "final_validation_l1": final_validation,
                "validation_history": validation_history,
                "final_validation_skip_reason": None if validation_complete else reason,
                "parameters_changed": parameters_changed, "model_digest": model_digest,
                "checkpoint": str(checkpoint_path) if checkpoint_path else None,
                "sampling_mode": spec.sampling_mode,
                "sampling_contract_sha256": digest(sampling_contract),
                "sampling_contract": sampling_contract,
                "training_subset_manifest_sha256": None, "training_dose_manifest_sha256": None,
                "sampling_trace": str(run / "SAMPLING_TRACE.json"),
                "sampling_trace_sha256": trace_hash,
                "closed_loop_learning": "not assessed by training loss",
                "resource_scope": spec.resource_scope, "paused": status == "PAUSED",
                "stage_seconds_at_active_cutoff": stage_at_report,
                "stage_timing_scope": "host-observed aggregates; CUDA kernel time is not separately measured",
                "terminal_artifact_flush_in_active_total": False, "rc1": rc1_identity,
            }
            flush_started = monotonic_clock()
            write_json(run / "TRAINING_REPORT.json", report_row, replace=True)
            flush_duration = monotonic_clock() - flush_started
            if math.isfinite(flush_duration) and flush_duration >= 0:
                session.record_stage("terminal_artifact_flush_outside_active_cutoff", flush_duration)
            ledger_row = write_ledger(status)
            report_row["wall_seconds"] = ledger_row["wall_seconds"]
            write_json(run / "TRAINING_REPORT.json", report_row, replace=True)
            progress(
                run, "train", status, step, spec.updates,
                elapsed=active_seconds, budget=spec.max_seconds,
                active_total_seconds=active_seconds, wall_seconds=ledger_row["wall_seconds"],
                budget_contract_version=BUDGET_CONTRACT_VERSION, budget_status=status,
                budget_compliant=budget_compliant,
                validation_l1=final_validation, checkpoint=str(checkpoint_path) if checkpoint_path else None,
                checkpoint_committed=checkpoint_committed, overrun_seconds=report_row["overrun_seconds"],
                stage_seconds=ledger_row["stage_seconds"], loss=losses[-1]["loss"] if losses else None)
            return report_row

        def checkpoint():
            state_started = monotonic_clock()
            remaining_at_entry = session.remaining()
            if remaining_at_entry <= 0:
                budget_events.append({"type": "MANDATORY_CHECKPOINT_AFTER_DEADLINE", "step": step,
                                      "active_seconds": session.elapsed()})
            elif remaining_at_entry <= session.finalization_reserve:
                budget_events.append({"type": "MANDATORY_CHECKPOINT_BELOW_RESERVE", "step": step,
                                      "active_seconds": session.elapsed()})
            state = {
                "identity": key, "step": step, "elapsed": session.elapsed(),
                "budget_contract_version": BUDGET_CONTRACT_VERSION, "budget_contract": contract,
                "budget_events": [dict(item) for item in budget_events],
                "budget_snapshot": session.snapshot(status="RUNNING"),
                "model": policy.state_dict(), "optimizer": optimizer.state_dict(),
                "sampler": rng.bit_generator.state, "rng": rng_state(),
                "losses": losses, "sample_trace": sample_trace,
                "sampling_contract": sampling_contract, "stats": bundle["stats"],
                "train_spec": asdict(spec), "task_spec": bundle["task_contract"]["spec"],
                "initial_digest": initial_digest, "initial_validation": initial_validation,
                "dataset": str(dataset), "validation_history": validation_history,
                "rc1": rc1_identity,
            }
            path = run / "checkpoints" / f"step_{step:06d}"
            if not path.exists():
                pending = run / "checkpoints" / f".pending_{step:06d}"
                pending.mkdir(parents=True, exist_ok=False)
                buffer = io.BytesIO()
                torch.save(state, buffer)
                atomic_write(pending / "state.pt", buffer.getvalue())
                write_json(pending / "checkpoint.json", {
                    "identity": key, "step": step, "sha256": file_hash(pending / "state.pt")})
                pending.rename(path)
            session.record_stage("checkpoint_state_serialization_and_commit",
                                 monotonic_clock() - state_started)
            trace_started = monotonic_clock()
            write_json(run / "LATEST.json", {"path": path.relative_to(run).as_posix(), "step": step},
                       replace=True)
            persist_sampling_trace("running")
            session.record_stage("trace_and_pointer_persistence", monotonic_clock() - trace_started)
            progress_status = "BUDGET_OVERRUN" if session.elapsed() > spec.max_seconds else "RUNNING"
            telemetry_started = monotonic_clock()
            publish(progress_status, progress_status, step, checkpoint=str(path),
                    checkpoint_committed=True, loss=losses[-1]["loss"] if losses else None)
            session.record_stage("telemetry_persistence", monotonic_clock() - telemetry_started)
            return path

        try:
            if resume and not session.can_initialize():
                latest = read_json(run / "LATEST.json") if (run / "LATEST.json").exists() else None
                step = latest.get("step", 0) if latest else 0
                checkpoint_path = inside(run / latest["path"]) if latest else None
                publish("BUDGET_EXHAUSTED", "BUDGET_EXHAUSTED", step,
                        checkpoint_committed=checkpoint_path is not None,
                        budget_admission="initialization_refused")
                return terminalize("BUDGET_EXHAUSTED", reason="initialization reserve unavailable",
                                   checkpoint_path=checkpoint_path, preserve_existing_trace=True)
            if should_stop(run, scope=spec.resource_scope):
                if resume and (run / "LATEST.json").exists():
                    latest = read_json(run / "LATEST.json")
                    step = latest["step"]
                    checkpoint_path = inside(run / latest["path"])
                else:
                    checkpoint_path = None
                publish("PAUSED", "PAUSED", step, checkpoint_committed=checkpoint_path is not None)
                return terminalize("PAUSED", reason="user pause before model initialization",
                                   checkpoint_path=checkpoint_path, preserve_existing_trace=resume)
            publish("RUNNING", "LOADING", 0, checkpoint_committed=False)
            if not session.can_initialize():
                publish("BUDGET_EXHAUSTED", "BUDGET_EXHAUSTED", 0,
                        checkpoint_committed=False, budget_admission="initialization_refused")
                return terminalize("BUDGET_EXHAUSTED", reason="initialization reserve unavailable")

            seed_all(spec.seed)
            with session.measure("model_initialization_and_optimizer_setup"):
                policy = model(spec, bundle["task_contract"]["spec"]["image_size"])
                optimizer = torch.optim.AdamW(policy.parameters(), lr=spec.learning_rate,
                                              weight_decay=1e-4)
                rng = np.random.default_rng(sampler_seed)
                initial_digest = tensor_digest(policy)

            if resume:
                with session.measure("checkpoint_restore_cpu_and_state_apply"):
                    restored = newest_committed_checkpoint(run, key)
                if restored:
                    _, state = restored
                    if state["identity"] != key:
                        raise ValueError("Checkpoint belongs to another run")
                    if state.get("budget_contract_version") != BUDGET_CONTRACT_VERSION or state.get("budget_contract") != contract:
                        raise ValueError("Checkpoint budget contract is missing or drifted")
                    if state.get("train_spec") != asdict(spec) or state.get("rc1") != rc1_identity:
                        raise ValueError("Checkpoint RC1/TrainSpec drift")
                    session.raise_elapsed_floor(state["elapsed"])
                    policy.load_state_dict(state["model"])
                    optimizer.load_state_dict(state["optimizer"])
                    step, losses = state["step"], state["losses"]
                    if state.get("sampling_contract") != sampling_contract:
                        raise ValueError("Checkpoint sampling contract drift")
                    sample_trace = state.get("sample_trace", [])
                    if len(sample_trace) != state["step"]:
                        raise ValueError("Checkpoint sample trace update sequence is incomplete")
                    if [row.get("update") for row in sample_trace] != list(range(1, state["step"] + 1)):
                        raise ValueError("Checkpoint sample trace update sequence is incomplete")
                    rng.bit_generator.state = state["sampler"]
                    restore_rng(state["rng"])
                    initial_digest = state["initial_digest"]
                    initial_validation = state["initial_validation"]
                    validation_history = list(state.get("validation_history", []))
                elif (run / "LATEST.json").exists():
                    raise ValueError("Resume run has a latest pointer but no committed checkpoint")

            if session.elapsed() >= spec.max_seconds:
                dest = committed_checkpoint_path()
                return terminalize(
                    "BUDGET_OVERRUN" if session.elapsed() > spec.max_seconds else "BUDGET_EXHAUSTED",
                    reason="budget spent during model setup or checkpoint restore", checkpoint_path=dest,
                    preserve_existing_trace=dest is None)

            if initial_validation is None and session.can_start_validation() and not should_stop(run, scope=spec.resource_scope):
                with session.measure("initial_validation"):
                    initial_validation = validation(policy, valid_data, spec.device)
                validation_history.append({"step": 0, "l1": initial_validation})
            if initial_validation is None:
                final_validation_skip_reason = "initial validation reserve unavailable or pause requested"

            def update_checkpoint_if_needed():
                latest = read_json(run / "LATEST.json") if (run / "LATEST.json").exists() else None
                if latest and latest.get("step") == step:
                    return inside(run / latest["path"])
                return checkpoint()

            if not resume:
                checkpoint()
            elif restored is None and not (run / "LATEST.json").exists():
                checkpoint()

            if initial_validation is None:
                if should_stop(run, scope=spec.resource_scope):
                    status = "PAUSED"
                    reason = "user pause before initial validation"
                else:
                    status = "BUDGET_OVERRUN" if session.elapsed() > spec.max_seconds else "BUDGET_EXHAUSTED"
                    reason = final_validation_skip_reason
                dest = committed_checkpoint_path()
                return terminalize(status, reason=reason, checkpoint_path=dest,
                                   preserve_existing_trace=resume and dest is None)

            policy.train()
            while step < spec.updates and not should_stop(run, scope=spec.resource_scope):
                if not session.can_start_update():
                    break
                with session.measure("sample_selection"):
                    indices, selected, slots = _draw_training_batch(
                        rng, sampler_pairs, train_data, spec.batch_size)
                with session.measure("batch_materialization"):
                    batch = train_data.batch(indices, spec.device)
                with session.measure("forward_backward_optimizer_host_observed"):
                    optimizer.zero_grad(set_to_none=True)
                    captured = {}
                    handle = policy.model.register_forward_hook(
                        lambda module, inputs, output: captured.__setitem__("actions", output[0]))
                    try:
                        loss_bc, _details = policy(batch)
                    finally:
                        handle.remove()
                    if not torch.isfinite(loss_bc):
                        raise FloatingPointError("Nonfinite ACT loss")
                    loss, consistency = loss_bc, None
                    if slots:
                        consistency = _consistency_term(
                            policy_chunk=captured["actions"], slots=slots, pairs=sampler_pairs,
                            anchors=_fk_anchors(fk, train_data, indices, spec.device),
                            action_stats=bundle["stats"]["action"],
                            max_delta=bundle["task_contract"]["spec"]["max_delta"],
                            lam=lam, device=spec.device,
                            action_is_pad=batch["action_is_pad"])
                        loss = loss_bc + consistency
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.,
                                                          error_if_nonfinite=True)
                    optimizer.step()
                    step += 1
                    sample_trace.append({"update": step, "samples": selected})
                    losses.append({"step": step, "loss": float(loss.detach()),
                                   "grad_norm": float(norm), "sample_digest": digest(indices),
                                   "loss_bc": float(loss_bc.detach()),
                                   "consistency": None if consistency is None else float(consistency.detach())})
                if step % 10 == 0:
                    publish("RUNNING", "RUNNING", step, loss=losses[-1]["loss"],
                            grad_norm=losses[-1]["grad_norm"],
                            checkpoint_committed=committed_checkpoint_path() is not None)
                if step % spec.checkpoint_every == 0:
                    with session.measure("periodic_validation"):
                        validation_history.append({"step": step, "l1": validation(policy, valid_data, spec.device)})
                    checkpoint()
                    print(f"RC1 {arm} update {step}/{spec.updates}: loss={losses[-1]['loss']:.6f}",
                          flush=True)
                if pause_after is not None and step == pause_after:
                    write_json(stop_path(run), {"reason": "training recovery probe"})

            paused = should_stop(run, scope=spec.resource_scope)
            updates_complete = step == spec.updates
            dest = update_checkpoint_if_needed()
            with session.measure("final_model_digest"):
                current_digest = tensor_digest(policy)
            parameters_changed = current_digest != initial_digest
            if paused:
                status, final_validation_skip_reason = "PAUSED", "user pause exit"
            elif not updates_complete:
                status, final_validation_skip_reason = "BUDGET_EXHAUSTED", "update admission reserve reached"
            elif session.elapsed() > spec.max_seconds:
                status, final_validation_skip_reason = "BUDGET_OVERRUN", "budget overrun before final validation"
            elif session.can_start_validation():
                with session.measure("final_validation"):
                    final_validation = validation(policy, valid_data, spec.device)
                if not validation_history or validation_history[-1]["step"] != step:
                    validation_history.append({"step": step, "l1": final_validation})
                status, final_validation_skip_reason = "COMPLETE", None
            else:
                status, final_validation_skip_reason = "BUDGET_EXHAUSTED", "final validation reserve unavailable"

            if session.elapsed() > spec.max_seconds:
                status = "BUDGET_OVERRUN"
            return terminalize(status, reason=final_validation_skip_reason, checkpoint_path=dest,
                               model_digest=current_digest, parameters_changed=parameters_changed)
        except Exception as exc:
            session.freeze()
            try:
                persist_sampling_trace("failed")
                publish("FAILED", "FAILED", step, error=str(exc),
                        checkpoint_committed=committed_checkpoint_path() is not None)
                write_json(run / "FAILURE.json", {
                    "type": type(exc).__name__, "message": str(exc), "step": step,
                    "budget_contract_version": BUDGET_CONTRACT_VERSION,
                    "active_total_seconds": session.elapsed(),
                }, replace=True)
            except Exception:
                pass
            raise


# ---------------------------------------------------------------------------
# CLI (child entry point for the two consistency arms; the lab CLI stays untouched)
# ---------------------------------------------------------------------------

def main(argv=None):
    import argparse
    import json
    parser = argparse.ArgumentParser(description="RC1 pilot: queue datasets, pair alignment, consistency-armed ACT training")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="assemble one recorded queue into the lab dataset format")
    prepare.add_argument("--run", required=True)
    prepare.add_argument("--out", required=True)
    prepare.add_argument("--hold-out", type=int, default=2)
    align = sub.add_parser("align", help="progress-matched pair alignment for one recorded queue")
    align.add_argument("--run", required=True)
    trainer = sub.add_parser("train", help="train one RC1 pilot arm")
    trainer.add_argument("--run", required=True)
    trainer.add_argument("--config")
    trainer.add_argument("--dataset")
    trainer.add_argument("--arm", choices=ARMS, required=True)
    trainer.add_argument("--tau", type=float)
    trainer.add_argument("--lam", type=float)
    trainer.add_argument("--resume", action="store_true")
    trainer.add_argument("--execute", action="store_true")
    trainer.add_argument("--pause-after", type=int)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = build_queue_dataset(args.run, args.out, hold_out=args.hold_out)
    elif args.command == "align":
        result = {"run": str(inside(args.run)), "records": pair_alignment(args.run)}
    else:
        if args.resume:
            manifest = read_json(inside(args.run) / "manifest.json")
            config, dataset = manifest["identity"]["training"], manifest["identity"]["dataset"]
            rc1 = manifest["identity"].get("rc1") or {"arm": "BC", "tau_m": None, "lam": None}
            arm, tau, lam = (rc1[field] for field in ("arm", "tau_m", "lam"))
            spec = TrainSpec(**config)
        else:
            if not args.config or not args.dataset:
                parser.error("train requires --config and --dataset")
            spec, dataset = TrainSpec(**read_json(inside(args.config))), args.dataset
            arm, tau, lam = args.arm, args.tau, args.lam
        if spec.purpose == "research" and not args.execute:
            parser.error("Research training requires --execute after user launch authorization")
        result = train_pilot(args.run, dataset, spec, arm=arm, tau=tau, lam=lam,
                             resume=args.resume, pause_after=args.pause_after)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result.get("complete", True) else 3


if __name__ == "__main__":
    from .runtime import PauseRequested, install_stop_handlers
    install_stop_handlers()
    try:
        raise SystemExit(main())
    except PauseRequested as exc:
        print(json.dumps({"status": "PAUSED", "reason": str(exc)}))
        raise SystemExit(3)
