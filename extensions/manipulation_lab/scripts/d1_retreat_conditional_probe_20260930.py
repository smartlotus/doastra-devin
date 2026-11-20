"""Stage06 retreat-conditional probe - teacher-forced, inference only, no environment step.

Question, frozen in plans/20260929_d1_stage06/NEXT_STUDY_CHARTER.md: the five delivered D1 policies
release the cube inside the goal tolerance and then issue zero upward commands, while every expert
demonstration ascends 13-18 rows after release. Does the retreat conditional exist in the network but
fail to fire on the policy's own state (H1), or was it never learned at all (H2)?

Method: feed each frozen checkpoint the DEMONSTRATED post-release observation through the same served
input construction that evaluation.py uses, and read the predicted action chunk. No env reset, no
action issued, no state feedback, no training, no collection.

Fidelity note that must travel with any result: the deployed policy is driven through
`select_action`, which ensembles overlapping chunks across an episode. This probe calls
`predict_action_chunk` once per anchor, which is what `select_action` returns on a fresh queue and is
also what training's own `validation()` measures. The read is therefore "the policy's single-frame
conditional", not "the policy under temporal ensembling".

Enforced rules:
  * simulator truth selects anchors and is never a model input, except the episode-constant goal channel
    that the frozen task_reference contract already feeds the served policy (evaluation.py:133-145);
  * the batch builder is asserted equivalent to ChunkDataset.batch before any cell is counted;
  * identity, checksum, recipe or stats drift is a refusal, never a warning;
  * a budget stop writes technical incompleteness and NO branch label;
  * the output directory must not already exist.

Modes: --plan builds the anchor table on CPU with no model and exits; --rehearse runs a single real
forward pass and reports measured cost; otherwise the chartered pass runs.
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from manipulation_lab.dataset import (FEATURES, normalize, task_reference_contract,   # noqa: E402
                                      verify_dataset)
from manipulation_lab.specs import SuccessTracker, TaskSpec, Truth                     # noqa: E402
from manipulation_lab.storage import file_hash, read_json                              # noqa: E402

SCHEMA_VERSION = "d1-retreat-conditional-probe-v1"
# Design constants. Changing any of them after a read invalidates the study.
ANCHORS_PER_EPISODE = 4           # primary retreat anchors, per episode per policy
CONTROL_ANCHORS_PER_EPISODE = 2   # dense-phase positive control, bundle episodes only
UP_ROW_THRESHOLD = 0.05           # a normalised dz above this counts as an upward row
AGREEMENT_HIGH = 0.70             # branch A threshold, per policy
AGREEMENT_LOW = 0.30              # branch B threshold, per policy
MAJORITY_STRONG = 4               # of 5 policies
MAJORITY = 3                      # of 5 policies
MEMORISATION_DELTA = 0.30         # train agreement minus held-out agreement, branch C
MAX_CELLS = 2000                  # charter §6 bound on forward-pass cells
BATCH = 4
REQUIRED_RECIPE = {"chunk_size": 16, "action_steps": 4, "dim_model": 128,
                   "task_reference": "goal_position_v1", "sampling_mode": "uniform",
                   "purpose": "research", "updates": 10000}
TRUTH_KEYS = ("object_pose", "goal_pose", "ee_pose", "linear_speed", "angular_speed",
              "fixed_contact", "moving_contact", "table_contact", "jaw_open")


class ProbeError(RuntimeError):
    """A precondition of the registered measurement failed; nothing was interpreted."""


class BudgetStop(RuntimeError):
    """A budget stop is a technical outcome, never a scientific one."""


# ------------------------------------------------------------------ anchor machinery (pure numpy)

def conjunction_flags(arrays, spec):
    """The placement-minus-withdrawal conjunction, with the endpoint's own sticky lift history."""
    steps = int(arrays["action"].shape[0])
    obj = np.asarray(arrays["object_pose"], dtype=float)[:, :3]
    goal = np.asarray(arrays["goal_pose"], dtype=float)[:, :3]
    planar = np.hypot(obj[:, 0] - goal[:, 0], obj[:, 1] - goal[:, 1]) <= spec.place_tolerance
    supported = (np.asarray(arrays["table_contact"]).astype(bool)
                 & (np.abs(obj[:, 2] - spec.cube_half_size) < 0.004))
    released = (np.asarray(arrays["jaw_open"]).astype(bool)
                & ~np.asarray(arrays["fixed_contact"]).astype(bool)
                & ~np.asarray(arrays["moving_contact"]).astype(bool))
    stable = ((np.asarray(arrays["linear_speed"], dtype=float) <= spec.max_linear_speed)
              & (np.asarray(arrays["angular_speed"], dtype=float) <= spec.max_angular_speed))
    tracker = SuccessTracker(spec)
    lifted = np.zeros(steps + 1, dtype=bool)
    for index in range(1, steps + 1):
        tracker.update(Truth(**{name: arrays[name][index] for name in Truth.__dataclass_fields__}))
        lifted[index] = tracker.lifted
    return planar & supported & released & stable & lifted


def _pick(rows, limit):
    if limit <= 0 or rows.size == 0:
        return []
    chosen = rows[np.unique(np.linspace(0, rows.size - 1, min(limit, int(rows.size))).round().astype(int))]
    return [int(value) for value in chosen]


def anchor_rows(action, *, horizon, lo, hi, upward, limit):
    """Rows whose NEXT ``horizon`` demonstrated dz mean is upward (or downward, for controls).

    Truth is consulted only through ``lo``/``hi``, which the caller derived. The dz test itself reads
    the action channel, which is also a model output target, never a privileged observation.
    """
    steps = int(np.asarray(action).shape[0])
    hi = min(hi, steps - horizon)
    if hi < lo or steps < horizon:
        return []
    rows = np.arange(lo, hi + 1)
    means = np.array([float(np.asarray(action)[t:t + horizon, 2].mean()) for t in rows])
    rows = rows[means > 0] if upward else rows[means < 0]
    return _pick(rows, limit)


def anchors_for_episode(arrays, spec, *, horizon, retreat_limit, control_limit):
    flags = conjunction_flags(arrays, spec)
    steps = int(arrays["action"].shape[0])
    release = next((int(index) for index in np.flatnonzero(flags[:steps])), None)
    goal = np.asarray(arrays["goal_pose"], dtype=float)[:, :3]
    drift = float(np.abs(goal[1:, :2] - goal[0, :2]).max()) if goal.shape[0] > 1 else 0.0
    retreat = anchor_rows(arrays["action"], horizon=horizon, lo=(release + 1) if release is not None else 0,
                          hi=steps - 1, upward=True, limit=retreat_limit) if release is not None else []
    control = anchor_rows(arrays["action"], horizon=horizon, lo=0, hi=release - 1 if release else steps - 1,
                          upward=False, limit=control_limit)
    return {"release_row": release, "steps": steps, "retreat_starts": retreat,
            "control_starts": control, "goal_static_drift_m": round(drift, 9),
            "demonstrated_dz_mean": [round(float(np.asarray(arrays["action"])[t:t + horizon, 2].mean()), 5)
                                     for t in retreat],
            "demonstrated_upward_rows": [int((np.asarray(arrays["action"])[t:t + horizon, 2]
                                              > UP_ROW_THRESHOLD).sum()) for t in retreat]}


# ------------------------------------------------------------------ episode sources

def bundle_truth(lab, row):
    """The bundle carries model arrays only; simulator truth lives in the recording run it came from.

    The recording trace is bound to the bundle by its own recorded sha256, so anchor selection uses
    truth whose provenance is checked rather than assumed.
    """
    source = row.get("source_run")
    index = row.get("source_index")
    if not source or index is None:
        raise ProbeError(f"bundle episode {row['id']} records no source run/index for truth")
    path = Path(source) / "episodes" / f"{int(index):03d}" / "trace.npz"
    if not path.is_absolute():
        path = lab / path
    if not path.is_file():
        path = ROOT / Path(source).name / "episodes" / f"{int(index):03d}" / "trace.npz"
    if not path.is_file():
        raise ProbeError(f"recording trace for {row['id']} not found at {path}")
    if row.get("trace_sha256") and file_hash(path) != row["trace_sha256"]:
        raise ProbeError(f"recording trace checksum drift for {row['id']}")
    with np.load(path, allow_pickle=False) as blob:
        return {key: blob[key] for key in TRUTH_KEYS}


def bundle_episodes(lab, relative, partitions, *, task_reference, horizon, anchors, control_anchors):
    bundle = verify_dataset(lab / relative)
    rows_by_id = {row["id"]: row for row in bundle["episodes"]}
    contract = task_reference_contract(task_reference)
    fields = contract.get("row_fields", (("initial_goal", 2),))
    missing = [row["id"] for row in bundle["episodes"]
               if any(len(row.get(name, [])) < width for name, width in fields)]
    if missing:
        raise ProbeError(f"bundle episodes lacking task-reference geometry: {missing[:3]}")
    out = []
    for partition in partitions:
        if partition not in bundle["splits"]:
            raise ProbeError(f"unknown partition {partition} in {relative}")
        for episode_id in bundle["splits"][partition]:
            row = rows_by_id[episode_id]
            arrays = {key: np.load(lab / relative / row["files"][key]["path"], mmap_mode="r",
                                   allow_pickle=False) for key in FEATURES}
            arrays.update(bundle_truth(lab, row))
            item = {"id": f"{partition}:{episode_id}", "arrays": arrays, "seed": int(row["seed"]),
                    "source": relative, "partition": partition,
                    "initial_goal": np.asarray(row["initial_goal"][:2], dtype=np.float64)}
            item["anchors"] = anchors_for_episode(arrays, TaskSpec(**bundle["task_contract"]["spec"]),
                                                  horizon=horizon, retreat_limit=anchors,
                                                  control_limit=control_anchors)
            out.append(item)
    return out, bundle


def cohort_episodes(lab, relative, spec, *, horizon, anchors, control_anchors):
    """A recording run, not a bundle: cube_place_cohort_a keeps the same array names inside trace.npz."""
    root = lab / relative / "episodes"
    if not root.is_dir():
        raise ProbeError(f"held-out cohort absent: {root}")
    out = []
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        with np.load(directory / "trace.npz", allow_pickle=False) as blob:
            arrays = {key: blob[key] for key in (*FEATURES, *TRUTH_KEYS)}
        receipt = read_json(directory / "episode.json")
        item = {"id": f"{Path(relative).name}/{directory.name}", "arrays": arrays,
                "seed": int(receipt["seed"]), "source": relative, "partition": "recording",
                "initial_goal": np.asarray(arrays["goal_pose"][0, :2], dtype=np.float64)}
        item["anchors"] = anchors_for_episode(arrays, spec, horizon=horizon, retreat_limit=anchors,
                                              control_limit=control_anchors)
        out.append(item)
    return out


def build_pool(lab, *, held_out_cohort, bundle_relative, held_out_partitions, contrast_partition,
               horizon, anchors, control_anchors, spec):
    pool = cohort_episodes(lab, held_out_cohort, spec, horizon=horizon, anchors=anchors,
                           control_anchors=0)
    for item in pool:
        item["set"] = "held_out"
    secondary, bundle = bundle_episodes(lab, bundle_relative, held_out_partitions,
                                        task_reference=REQUIRED_RECIPE["task_reference"],
                                        horizon=horizon, anchors=anchors,
                                        control_anchors=control_anchors)
    for item in secondary:
        item["set"] = "held_out"
    contrast, _ = bundle_episodes(lab, bundle_relative, [contrast_partition],
                                  task_reference=REQUIRED_RECIPE["task_reference"],
                                  horizon=horizon, anchors=anchors, control_anchors=control_anchors)
    for item in contrast:
        item["set"] = "contrast"
    pool = pool + secondary + contrast
    drifting = [item["id"] for item in pool if item["set"] == "held_out"
                and item["anchors"]["goal_static_drift_m"] > 1e-9]
    if drifting:
        raise ProbeError(f"held-out episodes whose goal channel is not episode-constant: {drifting[:3]}")
    return pool, bundle


# ------------------------------------------------------------------ served batch construction

def served_batch(episode, start):
    """The served construction from evaluation.py: state(6) ++ goal(2), images HWC to CHW."""
    state = np.asarray(episode["arrays"]["observation.state"][start], dtype=np.float32)
    if state.shape != (6,):
        raise ProbeError(f"observation.state width drift for {episode['id']}: {state.shape}")
    batch = {"observation.state": np.concatenate([state,
                                                  np.asarray(episode["initial_goal"], dtype=np.float32)]),
             FEATURES[1]: np.asarray(episode["arrays"][FEATURES[1]][start]).transpose(2, 0, 1),
             FEATURES[2]: np.asarray(episode["arrays"][FEATURES[2]][start]).transpose(2, 0, 1)}
    if set(batch) != {"observation.state", FEATURES[1], FEATURES[2]}:
        raise ProbeError(f"served batch key set drift: {sorted(batch)}")
    return batch


def stack(batches):
    return {key: torch.as_tensor(np.asarray([item[key] for item in batches]).copy())
            for key in sorted(batches[0])}


# ------------------------------------------------------------------ metrics

def agreement_cells(records):
    retreat = [row for row in records if row["kind"] == "retreat"]
    control = [row for row in records if row["kind"] == "control"]
    comparable = [row for row in retreat if abs(row["demonstrated_horizontal_mean"][0]) > 1e-6
                  or abs(row["demonstrated_horizontal_mean"][1]) > 1e-6]
    cells = {"retreat_anchors": len(retreat), "control_anchors": len(control),
             "retreat_direction_agreement": None if not retreat else round(
                 float(np.mean([row["predicted_dz_mean"] > 0 for row in retreat])), 4),
             "control_direction_agreement": None if not control else round(
                 float(np.mean([row["predicted_dz_mean"] < 0 for row in control])), 4),
             "retreat_upward_row_share": None if not retreat else round(
                 float(np.mean([row["predicted_upward_rows"] / row["horizon"] for row in retreat])), 4),
             "dz_l1": None if not retreat else round(float(np.mean([row["dz_l1"] for row in retreat])), 5),
             "horizontal_comparable_anchors": len(comparable),
             "horizontal_agreement": None if not comparable else round(
                 float(np.mean([row["horizontal_sign_ok"] for row in comparable])), 4)}
    per_episode = {}
    for row in retreat:
        per_episode.setdefault(row["episode"], []).append(row["predicted_dz_mean"] > 0)
    cells["retreat_agreement_per_episode"] = {key: round(float(np.mean(values)), 4)
                                              for key, values in sorted(per_episode.items())}
    cells["episodes_all_retreat_anchors_agreeing"] = sum(
        1 for value in cells["retreat_agreement_per_episode"].values() if value >= 1.0)
    return cells


def decide_branch(per_policy, technical):
    """The chartered branch table, evaluated exactly once on the frozen thresholds."""
    if technical:
        return "E", {"reason": technical}
    held = [item for item in per_policy.values() if item.get("set") == "held_out"]
    if len(held) != 5:
        return "E", {"reason": f"expected 5 held-out policy reads, saw {len(held)}"}
    control = [item for item in held if (item.get("control_direction_agreement") or 0) >= AGREEMENT_HIGH]
    if len(control) < MAJORITY_STRONG:
        return "D", {"reason": "the dense-phase control is weak for at least 2 policies, so direction "
                               "tracking is not established and neither blame can be assigned",
                     "policies_with_passing_control": len(control)}
    high = sum(1 for item in held if (item.get("retreat_direction_agreement") or 0) >= AGREEMENT_HIGH)
    low = sum(1 for item in held if (item.get("retreat_direction_agreement") or 0) <= AGREEMENT_LOW)
    contrast = {item["policy"]: item for item in per_policy.values() if item.get("set") == "contrast"}
    deltas = []
    for item in held:
        other = contrast.get(item["policy"])
        if other and other.get("retreat_direction_agreement") is not None \
                and item.get("retreat_direction_agreement") is not None:
            deltas.append(other["retreat_direction_agreement"] - item["retreat_direction_agreement"])
    memorised = (len(deltas) >= MAJORITY
                 and sum(1 for value in deltas if value >= MEMORISATION_DELTA) >= MAJORITY)
    summary = {"policies_high": high, "policies_low": low, "policies_with_passing_control": len(control),
               "train_minus_heldout_deltas": [round(value, 4) for value in deltas]}
    if high >= MAJORITY_STRONG:
        return "A", {"reason": "held-out retreat agreement is at or above 0.70 for at least 4 of 5 policies: "
                              "the mapping exists but does not fire on the policy's own state", **summary}
    if memorised and low >= MAJORITY:
        return "C", {"reason": "held-out agreement is low while trained-frame agreement is high: the "
                              "retreat is fitted, not acquired", **summary}
    if low >= MAJORITY:
        return "B", {"reason": "held-out retreat agreement is at or below 0.30 for at least 3 of 5 policies "
                              "while the control holds: the conditional was never learned", **summary}
    return "D", {"reason": "the read sits in the undecided band; the question closes as an information gap",
                 **summary}


# ------------------------------------------------------------------ checkpoint binding

def bind_checkpoint(path, frozen, *, expect_spec, allow_cpu):
    from manipulation_lab.learning import load_checkpoint
    directory = Path(path) if Path(path).is_absolute() else ROOT / path
    if not directory.is_dir():
        raise ProbeError(f"checkpoint directory absent: {directory}")
    state = load_checkpoint(directory)          # verifies state.pt checksum and identity internally
    suffix = f"{directory.parent.parent.name}/checkpoints/{directory.name}"
    record = next((item for item in frozen["policies"]
                   if str(item["checkpoint_path"]).replace("\\", "/").endswith(suffix)), None)
    if record is None:
        raise ProbeError(f"checkpoint is not in the chartered frozen set: {suffix}")
    digest = file_hash(directory / "state.pt")
    if digest != record["checkpoint_sha256"]:
        raise ProbeError(f"checkpoint hash drift: {suffix} {digest[:12]} != {record['checkpoint_sha256'][:12]}")
    train = state["train_spec"]
    drift = {key: (train.get(key), value) for key, value in REQUIRED_RECIPE.items() if train.get(key) != value}
    if drift:
        raise ProbeError(f"recipe drift against the charter: {drift}")
    bound = TaskSpec(**state["task_spec"])
    if bound.to_dict() != expect_spec.to_dict():
        raise ProbeError(f"task contract drift against the plan: {bound.to_dict()}")
    if train["device"] != "cuda" and not allow_cpu:
        raise ProbeError(f"checkpoint device is {train['device']}; the chartered path is cuda")
    return {"directory": directory, "state": state, "task_spec": bound, "train_spec": train,
            "frozen": record, "policy": record["policy"],
            "device": "cuda" if not allow_cpu else "cpu"}


def build_policy(binding, image_size):
    from manipulation_lab.learning import TrainSpec, model
    # the checkpoint carries its recipe as a dict; the policy builder wants the validated dataclass
    policy = model(TrainSpec(**binding["train_spec"]), image_size)
    policy.load_state_dict(binding["state"]["model"])
    policy.eval()
    return policy


# ------------------------------------------------------------------ the pass

def cell_count(pool, control_ids):
    primary = sum(len(item["anchors"]["retreat_starts"]) for item in pool)
    control = sum(len(item["anchors"]["control_starts"]) for item in pool if item["id"] in control_ids)
    return {"primary_cells_per_policy": primary, "control_cells_per_policy": control,
            "cells_total_at_5_policies": 5 * (primary + control)}


def run_anchor_set(policy, binding, episodes, kind, stats, contract, device, budget, horizon):
    rows, seconds_total = [], 0.0
    index = [(item, start) for item in episodes for start in item["anchors"][f"{kind}_starts"]]
    for offset in range(0, len(index), BATCH):
        if budget.expired():
            raise BudgetStop(f"budget of {budget.limit}s expired in the {kind} set after "
                             f"{budget.elapsed():.1f}s and {len(rows)} cells")
        block = index[offset:offset + BATCH]
        batch = to_device(stack([served_batch(item, start) for item, start in block]), device)
        batch = normalize(batch, stats, contract)
        started = time.monotonic()
        with torch.no_grad():
            chunk = policy.predict_action_chunk(batch)
        elapsed = time.monotonic() - started
        seconds_total += elapsed
        raw = chunk[:, :horizon, :].float().cpu().numpy()
        raw = raw * np.asarray(stats["action"]["std"]) + np.asarray(stats["action"]["mean"])
        for (item, start), prediction in zip(block, raw):
            demonstrated = np.asarray(item["arrays"]["action"][start:start + horizon], dtype=float)
            rows.append({"policy": binding["policy"], "set": item["set"], "episode": item["id"],
                         "seed": item["seed"], "kind": kind, "start": int(start), "horizon": horizon,
                         "release_row": item["anchors"]["release_row"],
                         "predicted_dz_mean": round(float(prediction[:, 2].mean()), 6),
                         "demonstrated_dz_mean": round(float(demonstrated[:, 2].mean()), 6),
                         "predicted_upward_rows": int((prediction[:, 2] > UP_ROW_THRESHOLD).sum()),
                         "demonstrated_upward_rows": int((demonstrated[:, 2] > UP_ROW_THRESHOLD).sum()),
                         "demonstrated_horizontal_mean": [round(float(value), 6)
                                                          for value in demonstrated[:, :2].mean(axis=0)],
                         "horizontal_sign_ok": bool(
                             [np.sign(value) for value in prediction[:, :2].mean(axis=0)]
                             == [np.sign(value) for value in demonstrated[:, :2].mean(axis=0)]),
                         "dz_l1": round(float(np.abs(prediction[:, 2] - demonstrated[:, 2]).mean()), 6),
                         "predicted_action": [[round(float(item), 5) for item in row]
                                              for row in prediction.tolist()],
                         "seconds_per_cell": round(elapsed / len(block), 5), "device": str(device)})
    return rows, seconds_total


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def verify_builder_equivalence(pool, bundle, stats, contract):
    """The probe's input builder must reproduce the training-time batch, or this measures nothing."""
    from manipulation_lab.dataset import ChunkDataset
    sample = next((item for item in pool if item["set"] == "held_out"
                   and item["id"].startswith("validation:") and item["anchors"]["retreat_starts"]), None)
    if sample is None:
        raise ProbeError("no validation-partition retreat anchor exists to verify the builder against")
    dataset = ChunkDataset(ROOT / "datasets/m1_research_20260925_001", "validation",
                           REQUIRED_RECIPE["chunk_size"], task_reference=REQUIRED_RECIPE["task_reference"])
    position = next(i for i, row in enumerate(dataset.rows) if row["id"] == sample["id"].split(":")[1])
    reference = dataset.batch([(position, sample["anchors"]["retreat_starts"][0])], "cpu")
    mine = normalize(to_device(stack([served_batch(sample, sample["anchors"]["retreat_starts"][0])]), "cpu"),
                     stats, contract)
    gaps = {}
    for key in ("observation.state", FEATURES[1], FEATURES[2]):
        gaps[key] = round(float(np.abs(reference[key].float() - mine[key].float()).max()), 8)
    worst = max(gaps.values())
    if worst > 1e-5:
        raise ProbeError(f"served batch differs from ChunkDataset.batch: {gaps}")
    return {"verified": True, "episode": sample["id"], "start": sample["anchors"]["retreat_starts"][0],
            "max_abs_difference": worst, "per_key": gaps}


def coverage_report(pool, control_ids, cells):
    releases = [item["anchors"]["release_row"] for item in pool if item["anchors"]["release_row"] is not None]
    return {"episodes": {name: sum(1 for item in pool if item["set"] == name)
                         for name in ("held_out", "contrast")},
             "episodes_without_any_retreat_anchor": sorted(item["id"] for item in pool
                                                           if not item["anchors"]["retreat_starts"]),
             "control_eligible_episodes": len(control_ids),
             "release_row_median": float(np.median(releases)) if releases else None,
             "retreat_anchor_count": cells["primary_cells_per_policy"],
             "control_anchor_count": cells["control_cells_per_policy"],
             "chartered_cell_bound": MAX_CELLS, "cells": cells}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--held-out-cohort", default="runs/expert/cube_place_cohort_a")
    parser.add_argument("--bundle", default="datasets/m1_research_20260925_001")
    parser.add_argument("--held-out-partitions", nargs="+", default=["validation", "test"])
    parser.add_argument("--contrast-partition", default="train")
    parser.add_argument("--frozen-objects",
                        default="reports/d1_stage06_release_retreat_20260929/FROZEN_OBJECTS.json")
    parser.add_argument("--anchors-per-episode", type=int, default=ANCHORS_PER_EPISODE)
    parser.add_argument("--control-anchors-per-episode", type=int, default=CONTROL_ANCHORS_PER_EPISODE)
    parser.add_argument("--max-seconds", type=int, default=1800)
    parser.add_argument("--out-dir", default="reports/d1_stage06_retreat_probe_20260930")
    parser.add_argument("--plan", action="store_true", help="CPU only: build the anchor table and exit")
    parser.add_argument("--rehearse", action="store_true", help="one real forward pass, then exit")
    parser.add_argument("--allow-cpu", action="store_true", help="tests only; changes the numeric path")
    parser.add_argument("--preflight-scope", default="manipulation_lab")
    args = parser.parse_args(argv)

    lab, spec = ROOT, TaskSpec()
    horizon = REQUIRED_RECIPE["action_steps"]
    if (args.anchors_per_episode, args.control_anchors_per_episode) != (ANCHORS_PER_EPISODE,
                                                                        CONTROL_ANCHORS_PER_EPISODE):
        print(f"note: anchor counts differ from the chartered pair "
              f"{ANCHORS_PER_EPISODE}/{CONTROL_ANCHORS_PER_EPISODE}; this must be declared before any read")
    frozen = read_json(lab / args.frozen_objects)
    pool, bundle = build_pool(lab, held_out_cohort=args.held_out_cohort, bundle_relative=args.bundle,
                              held_out_partitions=args.held_out_partitions,
                              contrast_partition=args.contrast_partition, horizon=horizon,
                              anchors=args.anchors_per_episode,
                              control_anchors=args.control_anchors_per_episode, spec=spec)
    control_ids = {item["id"] for item in pool if item["partition"] in ("validation", "test", "train")}
    cells = cell_count(pool, control_ids)
    if bundle["task_contract"]["spec"] != spec.to_dict():
        raise ProbeError("bundle task contract differs from the frozen TaskSpec")
    if cells["cells_total_at_5_policies"] > MAX_CELLS:
        raise ProbeError(f"chartered cell bound exceeded: {cells['cells_total_at_5_policies']} > {MAX_CELLS}. "
                         f"Reduce the anchor count BEFORE any batch run, never after seeing results")
    coverage = coverage_report(pool, control_ids, cells)
    if args.plan:
        print(json.dumps({"mode": "plan", "coverage": coverage,
                          "episodes": [{"id": item["id"], "set": item["set"], "seed": item["seed"],
                                        "release_row": item["anchors"]["release_row"],
                                        "retreat_starts": item["anchors"]["retreat_starts"],
                                        "control_starts": item["anchors"]["control_starts"],
                                        "demonstrated_dz_mean": item["anchors"]["demonstrated_dz_mean"],
                                        "goal_drift_m": item["anchors"]["goal_static_drift_m"]}
                                       for item in pool]}, indent=1))
        return 0

    guard = None
    if not args.allow_cpu:
        from manipulation_lab.runtime import preflight
        guard = preflight(render=True, scope=args.preflight_scope)
    out_dir = lab / args.out_dir
    if out_dir.exists():
        raise ProbeError(f"output directory already exists, refusing to overwrite: {out_dir}")
    bindings = [bind_checkpoint(path, frozen, expect_spec=spec, allow_cpu=args.allow_cpu)
                for path in args.checkpoints]
    budget = Budget(args.max_seconds)
    records, technical, equivalence = [], None, None

    if args.rehearse:
        binding = bindings[0]
        policy = build_policy(binding, binding["task_spec"].image_size)
        subset = [item for item in pool if item["set"] == "held_out" and item["anchors"]["retreat_starts"]][:1]
        rows, seconds = run_anchor_set(policy, binding, subset, "retreat", binding["state"]["stats"],
                                       task_reference_contract(REQUIRED_RECIPE["task_reference"]),
                                       binding["device"], budget, horizon)
        per_cell = seconds / max(len(rows), 1)
        projected = per_cell * cells["cells_total_at_5_policies"]
        print(json.dumps({"mode": "rehearse", "cells_measured": len(rows), "set_seconds": round(seconds, 3),
                          "seconds_per_cell": round(per_cell, 5),
                          "projected_full_pass_seconds": round(projected, 1),
                          "chartered_bound_seconds": args.max_seconds,
                          "projection_is_measured_not_borrowed": True,
                          "preflight": guard, "first_rows": rows,
                          "model_load_seconds": None}, indent=1))
        if projected > args.max_seconds:
            print("REHEARSAL VERDICT: projected pass exceeds the cap; reduce anchors before the full run.")
        return 0

    try:
        for binding in bindings:
            policy = build_policy(binding, binding["task_spec"].image_size)
            stats, contract = binding["state"]["stats"], task_reference_contract(
                REQUIRED_RECIPE["task_reference"])
            if equivalence is None:
                equivalence = verify_builder_equivalence(pool, bundle, stats, contract)
            for kind in ("retreat", "control"):
                subset = [item for item in pool
                          if item["anchors"][f"{kind}_starts"]
                          and (kind == "retreat" or item["id"] in control_ids)]
                rows, _ = run_anchor_set(policy, binding, subset, kind, stats, contract,
                                        binding["device"], budget, horizon)
                records.extend(rows)
            print(f"bound {binding['policy']}: {budget.elapsed():.1f}s elapsed, {len(records)} cells")
            del policy
            if binding["device"] == "cuda":
                torch.cuda.empty_cache()
    except BudgetStop as stop:
        technical = str(stop)

    per_policy = {}
    for (policy, which), rows in _group(records).items():
        per_policy[f"{policy}|{which}"] = {"policy": policy, "set": which, **agreement_cells(rows)}
    if technical:
        branch, rationale = "E", {"reason": technical}
    else:
        branch, rationale = decide_branch(per_policy, None)
    report = {
        "schema_version": SCHEMA_VERSION,
        "reviewed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "charter": "plans/20260929_d1_stage06/NEXT_STUDY_CHARTER.md",
        "instrument": {"script": "scripts/d1_retreat_conditional_probe_20260930.py",
                       "sha256": file_hash(ROOT / "scripts/d1_retreat_conditional_probe_20260930.py")},
        "design_constants": {"anchors_per_episode": args.anchors_per_episode,
                             "control_anchors_per_episode": args.control_anchors_per_episode,
                             "action_horizon_rows": horizon, "up_row_threshold": UP_ROW_THRESHOLD,
                             "agreement_high": AGREEMENT_HIGH, "agreement_low": AGREEMENT_LOW,
                             "majority_strong": MAJORITY_STRONG, "majority": MAJORITY,
                             "memorisation_delta": MEMORISATION_DELTA, "batch": BATCH},
        "fidelity_caveat": "single-frame predict_action_chunk, not select_action under temporal ensembling",
        "preflight": guard, "builder_equivalence": equivalence, "coverage": coverage,
        "elapsed_seconds": round(budget.elapsed(), 2), "budget_seconds": args.max_seconds,
        "technical_stop": technical, "policies": per_policy, "branch": branch,
        "branch_rationale": rationale,
        "checkpoint_bindings": [{"policy": item["policy"], "path": str(item["directory"]),
                                 "sha256": item["frozen"]["checkpoint_sha256"],
                                 "training_identity": item["frozen"]["training_identity"]}
                                for item in bindings],
        "cells_record": records}
    out_dir.mkdir(parents=True)
    (out_dir / "PROBE_REPORT.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    columns = sorted({key for row in records for key in row})
    with (out_dir / "PROBE_CELLS.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in records:
            writer.writerow({key: (json.dumps(row[key]) if isinstance(row[key], (list, dict)) else row[key])
                             for key in columns})
    print(json.dumps({"branch": branch, "rationale": rationale, "technical_stop": technical,
                      "elapsed_seconds": report["elapsed_seconds"],
                      "builder_equivalence": equivalence, "preflight": guard,
                      "coverage": {key: value for key, value in coverage.items()
                                   if key != "episodes_without_any_retreat_anchor"},
                      "episodes_without_retreat_anchor": coverage["episodes_without_any_retreat_anchor"],
                      "policies": {key: {name: value for name, value in item.items()
                                         if value is not None and name != "episode"
                                         and not isinstance(value, dict)}
                                   for key, item in sorted(per_policy.items())}}, indent=1))
    return 0


def _group(records):
    grouped = {}
    for row in records:
        grouped.setdefault((row["policy"], row["set"]), []).append(row)
    return grouped


class Budget:
    def __init__(self, max_seconds):
        self.limit = max_seconds
        self.started = time.monotonic()

    def elapsed(self):
        return time.monotonic() - self.started

    def expired(self):
        return self.elapsed() > self.limit


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ProbeError, BudgetStop) as error:
        print(f"PROBE REFUSED: {error}")
        raise SystemExit(2)
