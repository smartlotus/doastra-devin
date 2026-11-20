"""D1 release-and-withdraw scorer - offline, deterministic, CPU only (Stage06 pre-registration).

Scores an existing home-evaluation run directory under two frozen predicates at once:

  registered          the cube_place endpoint exactly as specs.SuccessTracker defines it,
                      including the requirement that the gripper withdraw at least
                      retreat_distance after release while everything else stays still;
  retreat_free        the identical conjunction with ONLY the withdrawal term removed.

Both are evaluated on the same recorded trajectories, so the divergence between them is a property of
the endpoint, not of sampling. Per episode the instrument locates every stretch in which the cube was
released, supported, inside goal tolerance and quiet after a lift, and reports the longest one. The
endpoint's own stability requirement then assigns the blame, so no second tunable window exists that
could drift against the metric it is auditing.

Classification vocabulary, exactly one per episode:
  SUCCESS                       the registered endpoint is satisfied;
  NO_OPPORTUNITY                the conjunction minus withdrawal never held for one row after a lift;
  METRIC_SENSITIVE_CANDIDATE    some stretch reached the stability requirement with only withdrawal
                                missing - the endpoint, not the behaviour, is what refused;
  BEHAVIOURAL_RECONTACT         no stretch reached it and the best one ended because the jaws or the
                                cube contact came back;
  PLACEMENT_NOT_SUSTAINED       no stretch reached it and the best one ended because the cube left the
                                goal tolerance or the support;
  DISTURBED_NOT_QUIET           no stretch reached it and the best one ended only because the cube
                                exceeded the speed limit;
  UNDETERMINED_BREAK            the recorded rows do not name a cause; reported, never reassigned.

``recontact_lag_steps`` is measured from the start of the best stretch to the first contact after that
stretch ends, so an episode coded METRIC_SENSITIVE whose earlier attempt was knocked away reports None
and the earlier attempt remains visible in ``run_count`` and ``first_run_rows``.
``censored_at_trace_end`` marks a stretch still holding when the recording stopped: the withdrawal
counterfactual is then unknown, not failed.

Nothing here launches a rollout or modifies a driver. It refuses, rather than guessing, when a receipt
or trace fails its own integrity checks.
"""
import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from manipulation_lab.specs import SuccessTracker, TaskSpec, Truth    # noqa: E402
from manipulation_lab.storage import file_hash, read_json             # noqa: E402

# Pre-registered instrument identity. Frozen in this file; changing any classification rule invalidates
# every study registered against this digest and must be done in a new dated protocol, not in place.
# There is deliberately no tunable window here: the stability requirement is read from the task spec,
# so the blame rule cannot drift against the endpoint it is auditing.
SCHEMA_VERSION = "d1-release-retreat-score-v2"
CLASSIFICATIONS = ("SUCCESS", "NO_OPPORTUNITY", "METRIC_SENSITIVE_CANDIDATE",
                   "BEHAVIOURAL_RECONTACT", "PLACEMENT_NOT_SUSTAINED", "DISTURBED_NOT_QUIET",
                   "UNDETERMINED_BREAK")

CONJUNCT_NAMES = ("planar", "supported", "released", "retreat", "stable")
# The withdrawal term is what the study audits, so it can never be reported as the reason a placement
# broke; cause detection reads only the conjunction that was satisfied up to that moment.
CAUSE_NAMES = ("planar", "supported", "released", "stable")


class IntegrityError(RuntimeError):
    """An artifact disagrees with itself; the episode is not scorable."""


def _truth_row(blob, index):
    return Truth(**{name: blob[name][index] for name in Truth.__dataclass_fields__})


def _longest_run(flags, required_prefix):
    best = current = 0
    for index, flag in enumerate(flags):
        current = current + 1 if (flag and required_prefix[index]) else 0
        best = max(best, current)
    return best


def _runs(flags, last_index):
    """Maximal (start, end, length) stretches of ``flags`` over rows 0..last_index, inclusive."""
    found, index = [], 0
    while index <= last_index:
        if flags[index]:
            start = index
            while index + 1 <= last_index and flags[index + 1]:
                index += 1
            found.append((start, index, index - start + 1))
        index += 1
    return found


def score_episode(directory, manifest, spec, expected_identity=None):
    """Classify one home episode from its receipt and trace, with frozen thresholds."""
    directory = Path(directory)
    receipt_path = directory / "episode.json"
    trace_path = directory / "trace.npz"
    if not receipt_path.is_file() or not trace_path.is_file():
        raise IntegrityError(f"missing receipt or trace in {directory}")
    receipt = read_json(receipt_path)
    steps = int(receipt["steps"])
    if receipt.get("identity") != manifest["identity_hash"]:
        raise IntegrityError(f"episode identity drift: {directory.name}")
    if file_hash(trace_path) != receipt.get("trace_sha256"):
        raise IntegrityError(f"trace checksum mismatch: {directory.name}")

    with np.load(trace_path, allow_pickle=False) as blob:
        if blob["action"].shape != (steps, 4) or blob["observation.state"].shape != (steps + 1, 6):
            raise IntegrityError(f"trace shape mismatch: {directory.name}")
        if set(blob.files) < {"action", "phase", "time", "observation.state",
                              *Truth.__dataclass_fields__}:
            raise IntegrityError(f"trace schema mismatch: {directory.name}")
        if not np.allclose(blob["time"], np.arange(steps + 1) / spec.control_hz, rtol=0, atol=1e-12):
            raise IntegrityError(f"trace time base mismatch: {directory.name}")
        object_pose = blob["object_pose"][:, :3].astype(float)
        goal_pose = blob["goal_pose"][:, :3].astype(float)
        ee_pose = blob["ee_pose"][:, :3].astype(float)
        fixed = blob["fixed_contact"].astype(bool)
        moving = blob["moving_contact"].astype(bool)
        table = blob["table_contact"].astype(bool)
        jaw = blob["jaw_open"].astype(bool)
        linear = blob["linear_speed"].astype(float)
        angular = blob["angular_speed"].astype(float)
        tracker = SuccessTracker(spec)
        lifted_before = np.zeros(steps + 1, dtype=bool)
        for index in range(1, steps + 1):
            tracker.update(_truth_row(blob, index))
            lifted_before[index] = tracker.lifted
        if bool(tracker.success) != bool(receipt["success"]) or bool(tracker.lifted) != bool(receipt["lifted"]):
            raise IntegrityError(
                f"receipt disagrees with recomputed predicate: {directory.name} "
                f"receipt success={receipt['success']} lifted={receipt['lifted']} "
                f"recomputed success={tracker.success} lifted={tracker.lifted}")

    planar = np.hypot(object_pose[:, 0] - goal_pose[:, 0],
                       object_pose[:, 1] - goal_pose[:, 1]) <= spec.place_tolerance
    supported = table & (np.abs(object_pose[:, 2] - spec.cube_half_size) < 0.004)
    released = jaw & ~fixed & ~moving
    gap = np.linalg.norm(object_pose - ee_pose, axis=1)
    retreat = gap >= spec.retreat_distance
    stable = (linear <= spec.max_linear_speed) & (angular <= spec.max_angular_speed)
    contact = fixed | moving
    masks = {"planar": planar, "supported": supported, "released": released,
             "retreat": retreat, "stable": stable}

    conjunction = planar & supported & released & stable
    required_stable_steps = math.ceil(spec.stable_seconds * spec.control_hz)
    withdrawal_rows = _longest_run(conjunction & retreat, lifted_before)
    settled_registered = withdrawal_rows >= required_stable_steps
    # Every stretch of the placement-minus-withdrawal conjunction, over the whole trajectory. The
    # endpoint's own stability requirement assigns the blame, so no second tunable window can drift
    # against it: if any stretch already reached that requirement, only withdrawal was missing and the
    # metric refused; if none did, something physical stopped it and the failing term names the cause.
    runs = _runs(conjunction & lifted_before, steps)
    best = max(runs, key=lambda item: (item[2], -item[0])) if runs else None
    settled_retreat_free = bool(best and best[2] >= required_stable_steps)
    detail = {"opportunity_step": runs[0][0] if runs else None,
              "first_run_rows": runs[0][2] if runs else None, "run_count": len(runs),
              "placement_rows_total": int((conjunction & lifted_before).sum()),
              "best_run_start": best[0] if best else None,
              "best_run_rows": best[2] if best else 0,
              "settled_rows_without_withdrawal": best[2] if best else 0,
              "censored_at_trace_end": bool(best and best[1] >= steps),
              "withdrawal_rows_best": withdrawal_rows,
              "closest_object_ee_gap_mm_in_best_run":
                  round(1000 * float(gap[best[0]:best[1] + 1].min()), 2) if best else None,
              "recontact_lag_steps": None, "break_row": None, "break_cause": None,
              "failing_conjuncts_at_opportunity":
                  [name for name, mask in masks.items() if not bool(mask[runs[0][0]])]
                  if runs else []}
    classification = "NO_OPPORTUNITY"
    if settled_registered:
        classification = "SUCCESS"
    elif best is not None:
        # When the end-effector next comes back, recorded for every stretch and not only the ones the
        # behaviour is blamed for: a policy that holds and then returns is still worth describing.
        contacts = np.flatnonzero(contact[best[1] + 1:steps + 1])
        detail["recontact_lag_steps"] = (int(contacts[0]) + best[1] + 1 - best[0]
                                         if contacts.size else None)
        if best[2] >= required_stable_steps:
            classification = "METRIC_SENSITIVE_CANDIDATE"
        elif best[1] >= steps:
            classification = "UNDETERMINED_BREAK"
            detail["break_cause"] = "trace_ended_inside_the_conjunction"
        else:
            row = best[1] + 1
            detail["break_row"] = row
            caused = [name for name in CAUSE_NAMES if not bool(masks[name][row])]
            if not caused:
                detail["break_cause"] = "lift_history_ended"
                classification = "UNDETERMINED_BREAK"
            elif "released" in caused:
                # the end-effector came back: a recontact that also knocked the cube out of tolerance
                # is still the behaviour's doing, so this term outranks a simultaneous planar failure.
                classification = "BEHAVIOURAL_RECONTACT"
                detail["break_cause"] = "+".join(caused)
            elif "planar" in caused or "supported" in caused:
                classification = "PLACEMENT_NOT_SUSTAINED"
                detail["break_cause"] = "+".join(caused)
            else:
                classification = "DISTURBED_NOT_QUIET"
                detail["break_cause"] = "+".join(caused)

    return {"episode_key": directory.name, "reset_seed": int(receipt["seed"]),
            "index": int(receipt["index"]), "steps": steps,
            "receipt_success": bool(receipt["success"]), "receipt_lifted": bool(receipt["lifted"]),
            "termination": receipt["termination"], "recorded_error": receipt.get("error"),
            "settled_registered": bool(settled_registered),
            "settled_retreat_free": bool(settled_retreat_free),
            "classification": classification, "trace_sha256": file_hash(trace_path),
            "receipt_sha256": file_hash(receipt_path), **detail}


def score_run(run_directory, *, expected_checkpoint=None, expected_training_identity=None):
    """Score every episode of one home-evaluation run and its metadata."""
    run_directory = Path(run_directory)
    manifest_path = run_directory / "manifest.json"
    if not manifest_path.is_file():
        raise IntegrityError(f"no evaluation manifest in {run_directory}")
    manifest = read_json(manifest_path)
    identity = manifest["identity"]
    if digest_mismatch(identity, manifest.get("identity_hash")):
        raise IntegrityError("evaluation manifest checksum mismatch")
    spec = TaskSpec(**identity["spec"])
    if expected_checkpoint and Path(str(identity["checkpoint_path"])) != Path(expected_checkpoint):
        raise IntegrityError(f"checkpoint identity mismatch in {run_directory.name}")
    if expected_training_identity and identity.get("training_identity") != expected_training_identity:
        raise IntegrityError(f"training identity mismatch in {run_directory.name}")
    episodes = sorted(directory for directory in (run_directory / "episodes").iterdir()
                      if directory.is_dir())
    expected_jobs = {f"{job['index']:03d}" for job in manifest["jobs"]}
    if {directory.name for directory in episodes} != expected_jobs:
        raise IntegrityError(f"episode set differs from manifest jobs in {run_directory.name}")
    return {"schema_version": SCHEMA_VERSION, "evaluation_run": run_directory.name,
            "purpose": identity.get("purpose"), "train_step": identity.get("train_step"),
            "checkpoint_path": str(identity["checkpoint_path"]),
            "training_identity": identity.get("training_identity"),
            "reset_seeds": [int(seed) for seed in manifest["seeds"]],
            "condition_ids": sorted({job["condition"]["id"] for job in manifest["jobs"]}),
            "constants": {"place_tolerance_m": spec.place_tolerance,
                          "retreat_distance_m": spec.retreat_distance,
                          "lift_height_m": spec.lift_height, "control_hz": spec.control_hz,
                          "stable_seconds": spec.stable_seconds,
                          "stable_steps_required": math.ceil(spec.stable_seconds * spec.control_hz),
                          "classifications": list(CLASSIFICATIONS)},
            "episodes": [score_episode(directory, manifest, spec) for directory in episodes]}


def digest_mismatch(identity, recorded):
    from manipulation_lab.storage import digest
    return digest(identity) != recorded


def summarise(results):
    """Roll up the primary divergence statistic. Episodes are grouped by policy, never pooled alone."""
    counted = [name for name in CLASSIFICATIONS if name not in ("SUCCESS", "NO_OPPORTUNITY")]
    for result in results:
        for row in result["episodes"]:
            if row["classification"] not in CLASSIFICATIONS:
                raise IntegrityError(f"unknown classification: {row['classification']}")
    policies = {}
    for result in results:
        opportunities = [row for row in result["episodes"] if row["classification"] not in
                         ("NO_OPPORTUNITY", "SUCCESS")]
        successes = sum(1 for row in result["episodes"] if row["settled_registered"])
        retreat_free = sum(1 for row in result["episodes"] if row["settled_retreat_free"])
        policies[result["evaluation_run"]] = {
            "episodes": len(result["episodes"]), "reset_seeds": result["reset_seeds"],
            "settled_registered": successes, "settled_retreat_free": retreat_free,
            "with_opportunity": len(opportunities),
            "classification_counts": {name: sum(1 for row in opportunities
                                                if row["classification"] == name)
                                      for name in counted}}
    opportunities = [row for result in results for row in result["episodes"]
                     if row["classification"] not in ("NO_OPPORTUNITY", "SUCCESS")]
    behavioural = sum(1 for row in opportunities if row["classification"] == "BEHAVIOURAL_RECONTACT")
    metric = sum(1 for row in opportunities if row["classification"] == "METRIC_SENSITIVE_CANDIDATE")
    return {"schema_version": SCHEMA_VERSION, "policies": policies,
            "pooled_episode_opportunities": len(opportunities),
            "behavioural_recontact": behavioural, "metric_sensitive": metric,
            "classification_counts": {name: sum(1 for row in opportunities
                                                if row["classification"] == name)
                                      for name in counted},
            "cluster_unit": "policy",
            "note": "pooled episode counts describe this cohort only; the decision statistic is "
                    "per-policy, because episodes inside one policy are not independent draws"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="home-evaluation run directories to score")
    parser.add_argument("--out-json")
    parser.add_argument("--out-csv")
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    root = Path(args.root)
    results = []
    for value in args.runs:
        directory = Path(value)
        results.append(score_run(directory if directory.is_absolute() else root / directory))
    summary = summarise(results)
    print(json.dumps(summary, indent=1))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"reviewed_at": datetime.now().astimezone()
                                                   .isoformat(timespec="seconds"),
                                                   "summary": summary, "runs": results},
                                                  indent=1) + "\n", encoding="utf-8")
    if args.out_csv:
        columns = sorted({key for result in results for row in result["episodes"] for key in row})
        with Path(args.out_csv).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for result in results:
                for row in result["episodes"]:
                    writer.writerow({key: json.dumps(row[key]) if isinstance(row[key], (list, dict))
                                     else row[key] for key in columns}
                                    | {"evaluation_run": result["evaluation_run"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
