"""Stage06 measurement pass - CPU only, reads existing artifacts, writes this report directory.

Produces four things:
  CLOSED_COHORT_SCORING.json / CLOSED_COHORT_EPISODES.csv  the five delivered D1 policies, both predicates
  EXPERT_COHORT_SCORING.json                              the demonstration cohorts under the same instrument
  SEGMENT_GEOMETRY.json                                   where the credited segment sits inside an episode
  ACTION_ENVELOPE.json                                    which envelope rule ended each student episode
  RESET_BLOCK_AUDIT.json                                  which reset seeds are already spent, which are clean

It never launches a rollout, never touches a run directory and refuses an artifact that disagrees with itself.
"""
import csv
import importlib.util
import json
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / "src"))

from manipulation_lab.specs import SuccessTracker, TaskSpec, Truth          # noqa: E402
from manipulation_lab.storage import digest, file_hash, read_json           # noqa: E402

spec = importlib.util.spec_from_file_location(
    "d1_scorer", str(LAB / "scripts/d1_release_retreat_scorer_20260929.py"))
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)

TASK = TaskSpec()
REQUIRED = 5
LOW = np.array([0.13, -0.12, 0.012])
HIGH = np.array([0.32, 0.13, 0.21])
AXES = ("x", "y", "z")
CANDIDATE_RESETS = list(range(886001, 886017))


def dump(name, payload):
    (HERE / name).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return name


def truth_arrays(directory):
    with np.load(directory / "trace.npz", allow_pickle=False) as blob:
        steps = int(blob["action"].shape[0])
        values = {key: blob[key] for key in blob.files}
    obj, goal, ee = (values[key][:, :3].astype(float)
                     for key in ("object_pose", "goal_pose", "ee_pose"))
    planar = np.hypot(obj[:, 0] - goal[:, 0], obj[:, 1] - goal[:, 1]) <= TASK.place_tolerance
    supported = (values["table_contact"].astype(bool)
                 & (np.abs(obj[:, 2] - TASK.cube_half_size) < 0.004))
    released = (values["jaw_open"].astype(bool) & ~values["fixed_contact"].astype(bool)
                & ~values["moving_contact"].astype(bool))
    stable = ((values["linear_speed"].astype(float) <= TASK.max_linear_speed)
              & (values["angular_speed"].astype(float) <= TASK.max_angular_speed))
    tracker = SuccessTracker(TASK)
    lifted = np.zeros(steps + 1, dtype=bool)
    for index in range(1, steps + 1):
        tracker.update(Truth(**{name: values[name][index] for name in Truth.__dataclass_fields__}))
        lifted[index] = tracker.lifted
    return {"steps": steps, "action": values["action"].astype(float), "ee": ee, "gap":
            np.linalg.norm(obj - ee, axis=1), "conjunction": planar & supported & released & stable,
            "retreat": np.linalg.norm(obj - ee, axis=1) >= TASK.retreat_distance, "lifted": lifted,
            "phase": values["phase"].astype(str)}


def geometry(directory):
    arrays = truth_arrays(directory)
    flags = arrays["conjunction"] & arrays["lifted"]
    release = next((index for index in range(arrays["steps"] + 1) if flags[index]), None)
    gap = arrays["gap"]
    withdraw = None
    if release is not None:
        after = np.flatnonzero(gap[release + 1:] >= TASK.retreat_distance)
        withdraw = int(after[0]) + release + 1 if after.size else None
    commanded = arrays["ee"][:-1] + arrays["action"][:, :3] * TASK.max_delta
    violation = np.where((commanded < LOW) | (commanded > HIGH))
    bounds = {}
    for row, axis in zip(*violation):
        bound = "high" if commanded[row, axis] > HIGH[axis] else "low"
        key = f"{AXES[axis]}-{bound}"
        bounds[key] = max(bounds.get(key, 0.0), float(abs(commanded[row, axis]
                                                         - (HIGH[axis] if bound == "high"
                                                            else LOW[axis]))))
    phases = {}
    for value in arrays["phase"]:
        phases[value] = phases.get(value, 0) + 1
    return {
        "steps": arrays["steps"], "release_step": release,
        "rows_from_release_to_end": None if release is None else arrays["steps"] - release,
        "withdraw_step": withdraw,
        "release_to_withdraw_steps": None if withdraw is None else withdraw - release,
        "max_gap_after_release_mm": round(1000 * float(gap[release:].max()), 2)
            if release is not None else None,
        "credited_rows_in_best_run": int((flags & arrays["retreat"]).sum()),
        "out_of_envelope_bounds_mm": {key: round(1000 * value, 2) for key, value in bounds.items()},
        "action_saturation_xyz": [round(float(np.mean(np.abs(arrays["action"][:, axis]) > 0.999)), 4)
                                  for axis in range(3)],
        "phase_rows": phases,
    }


def episode_rows(directories, receipts):
    rows = []
    for directory, receipt in zip(directories, receipts):
        scored = scorer.score_episode(directory, {"identity_hash": receipt.get("identity")}, TASK)
        scored.update(geometry(directory))
        scored["recorded_error_full"] = receipt.get("error")
        scored["final_phase"] = receipt.get("final_phase")
        scored["source_run"] = directory.parent.parent.name
        rows.append(scored)
    return rows


reviewed_at = datetime.now().astimezone().isoformat(timespec="seconds")
student_runs = sorted((LAB / "runs/evaluation").glob("*d1_pool*_home_20260928_001"))
student = []
for run in student_runs:
    manifest = read_json(run / "manifest.json")
    result = scorer.score_run(run)
    for directory in sorted((run / "episodes").iterdir()):
        receipt = read_json(directory / "episode.json")
        row = scorer.score_episode(directory, manifest, TASK)
        row["source_run"] = run.name
        row["policy"] = run.name.replace("d1_d1_", "").replace("_home_20260928_001", "")
        row.update({key: value for key, value in geometry(directory).items()})
        row["recorded_error_full"] = receipt.get("error")
        student.append(row)
summary = scorer.summarise([scorer.score_run(run) for run in student_runs])

expert = {}
for relative in ("runs/expert/m1_transport_research_20260925_001", "runs/expert/cube_place_cohort_a"):
    root = LAB / relative
    if not (root / "episodes").is_dir():
        continue
    directories = sorted(path for path in (root / "episodes").iterdir() if path.is_dir())
    receipts = [read_json(path / "episode.json") for path in directories]
    rows = episode_rows(directories, receipts)
    counts = {}
    for row in rows:
        counts[row["classification"]] = counts.get(row["classification"], 0) + 1
    releases = [row for row in rows if row["release_step"] is not None]
    expert[Path(relative).name] = {
        "path": relative, "episodes": len(rows), "classifications": counts,
        "reached_release": len(releases),
        "withdrew_after_release": sum(1 for row in releases
                                      if row["withdraw_step"] is not None),
        "release_to_withdraw_steps": sorted(row["release_to_withdraw_steps"] for row in releases
                                            if row["release_to_withdraw_steps"] is not None),
        "rows_from_release_to_end": sorted(row["rows_from_release_to_end"] for row in releases),
        "credited_rows_in_best_run": sorted({row["credited_rows_in_best_run"] for row in releases}),
        "max_gap_mm": sorted(row["max_gap_after_release_mm"] for row in releases),
        "out_of_envelope_episodes": sum(1 for row in rows if row["out_of_envelope_bounds_mm"]),
        "phase_rows": {key: sum(row["phase_rows"].get(key, 0) for row in rows)
                       for key in sorted({key for row in rows for key in row["phase_rows"]})},
        "episode_rows": rows,
    }

student_releases = [row for row in student if row["release_step"] is not None]
kinds = {}
for row in student:
    key = (row["recorded_error"] or row["termination"] or "none").split(":")[0][:34]
    kinds[key] = kinds.get(key, 0) + 1
dump("CLOSED_COHORT_SCORING.json", {
    "reviewed_at": reviewed_at,
    "instrument": {"path": "scripts/d1_release_retreat_scorer_20260929.py",
                   "sha256": file_hash(LAB / "scripts/d1_release_retreat_scorer_20260929.py"),
                   "schema_version": scorer.SCHEMA_VERSION},
    "summary": scorer.summarise([scorer.score_run(run) for run in student_runs]),
    "per_episode_geometry": student,
    "cohort_totals": {
        "episodes": len(student), "policies": len(student_runs),
        "ever_held_placement_without_withdrawal": sum(1 for row in student
                                                      if row["settled_retreat_free"]),
        "credited_by_endpoint": sum(1 for row in student if row["settled_registered"]),
        "reached_a_release": len(student_releases),
        "withdrew_45mm_after_release": sum(1 for row in student_releases
                                           if row["withdraw_step"] is not None),
        "ended_within_25_rows_of_release": sum(1 for row in student_releases
                                               if row["rows_from_release_to_end"] <= 25),
        "episodes_with_out_of_envelope_command": sum(1 for row in student
                                                     if row["out_of_envelope_bounds_mm"]),
        "termination_kinds": kinds,
    }})

with (HERE / "CLOSED_COHORT_EPISODES.csv").open("w", newline="", encoding="utf-8") as stream:
    columns = sorted({key for row in student for key in row})
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for row in student:
        writer.writerow({key: (json.dumps(row[key]) if isinstance(row[key], (list, dict))
                               else row[key]) for key in columns})
dump("EXPERT_COHORT_SCORING.json", {"reviewed_at": reviewed_at, "cohorts": expert})
student_geometry = {
    "episodes_reaching_release": len(student_releases),
    "release_to_end_rows": sorted(row["rows_from_release_to_end"] for row in student_releases),
    "release_to_withdraw_rows": sorted(row["release_to_withdraw_steps"] for row in student_releases
                                       if row["release_to_withdraw_steps"] is not None),
    "max_gap_after_release_mm": sorted(row["max_gap_after_release_mm"] for row in student_releases
                                       if row["max_gap_after_release_mm"] is not None),
}
expert_geometry = {name: {key: value for key, value in cohort.items() if key != "episode_rows"}
                   for name, cohort in expert.items()}
dump("SEGMENT_GEOMETRY.json", {
    "reviewed_at": reviewed_at,
    "endpoint_requirement_rows": REQUIRED,
    "retreat_distance_m": TASK.retreat_distance,
    "student": student_geometry,
    "expert": expert_geometry})
dump("ACTION_ENVELOPE.json", {
    "reviewed_at": reviewed_at,
    "development_box_low": [0.13, -0.12, 0.012], "development_box_high": [0.32, 0.13, 0.21],
    "note": "z-low here is the table plane; env.py raises on a commanded target outside the box and "
            "the runner ends the episode, so an out-of-envelope command can truncate a placement in "
            "progress. Recomputed from ee + action * max_delta, so it is an approximation of the "
            "commanded target, not the env's internal target.",
    "student": [{"policy": row["policy"], "episode": row["episode_key"],
                 "release_step": row["release_step"],
                 "rows_from_release_to_end": row["rows_from_release_to_end"],
                 "classification": row["classification"],
                 "out_of_envelope_bounds_mm": row["out_of_envelope_bounds_mm"],
                 "action_saturation_xyz": row["action_saturation_xyz"],
                 "error": row["recorded_error"]} for row in student],
    "expert_out_of_envelope_episodes": {name: cohort["out_of_envelope_episodes"]
                                        for name, cohort in expert.items()}})

spent = set()
for bundle in sorted((LAB / "datasets").glob("*/bundle.json")):
    payload = read_json(bundle)["payload"]
    spent |= {int(attempt["seed"]) for attempt in payload.get("attempts", [])}
    spent |= {int(episode["seed"]) for episode in payload.get("episodes", [])}
for manifest in sorted((LAB / "runs").glob("**/manifest.json")):
    document = read_json(manifest)
    identity = document.get("identity") or {}
    for key in ("seeds", "reset_seeds", "evaluation_seeds"):
        spent |= {int(value) for value in document.get(key, []) or []}
        spent |= {int(value) for value in identity.get(key, []) or []}
    for job in document.get("jobs", []):
        if isinstance(job, dict) and isinstance(job.get("seed"), int):
            spent |= {int(job["seed"])}
for status in sorted((LAB / "runs").glob("**/STATUS.json")):
    document = read_json(status)
    for episode in document.get("episodes", []):
        if isinstance(episode.get("seed"), int):
            spent.add(int(episode["seed"]))
clean = [seed for seed in CANDIDATE_RESETS if seed not in spent]
dump("RESET_BLOCK_AUDIT.json", {
    "reviewed_at": reviewed_at, "proposed_block": [CANDIDATE_RESETS[0], CANDIDATE_RESETS[-1]],
    "seeds": CANDIDATE_RESETS, "spent_seed_count": len(spent),
    "collisions_with_spent": sorted(set(CANDIDATE_RESETS) & spent), "clean_seeds": clean,
    "clean": clean == CANDIDATE_RESETS,
    "leakage_guard": "evaluation.evaluate refuses any seed present in the bundle attempts list",
    "block_digest": digest({"seeds": CANDIDATE_RESETS, "task": TASK.task, "version": TASK.version})})
print(f"reviewed_at={reviewed_at}")
print(f"student episodes={len(student)} releases={len(student_releases)} summary={ {key: summary[key] for key in ('pooled_episode_opportunities', 'behavioural_recontact', 'metric_sensitive')} }")
print(f"expert cohorts={ {name: (cohort['episodes'], cohort['reached_release'], cohort['withdrew_after_release']) for name, cohort in expert.items()} }")
print(f"reset block clean={clean == CANDIDATE_RESETS} collisions={sorted(set(CANDIDATE_RESETS) & spent)}")
