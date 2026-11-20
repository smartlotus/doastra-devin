"""Post-release commanded-action profile on the existing student traces - CPU only.

The runner ends an episode on an out-of-envelope command, so the ACHIEVED pose cannot tell us what the
policy was trying to do at the end. The COMMANDED action channel can. This asks, for every student
episode that reached a release inside goal tolerance: after the release, does the policy command the
demonstrated retreat (sustained +z and increasing separation), or does it keep driving downward?

Expert reference distributions are reported from the same source so the comparison is not rhetorical.
"""
from pathlib import Path
import sys

import numpy as np

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "src"))

from manipulation_lab.specs import SuccessTracker, TaskSpec, Truth         # noqa: E402
from manipulation_lab.storage import read_json                              # noqa: E402

TASK = TaskSpec()
LOW = np.array([0.13, -0.12, 0.012])
HIGH = np.array([0.32, 0.13, 0.21])
DEMO_LATENCY = (13, 17)


def profile(directory, label):
    with np.load(directory / "trace.npz", allow_pickle=False) as blob:
        steps = int(blob["action"].shape[0])
        action = blob["action"].astype(float)
        obj, goal, ee = (blob[key][:, :3].astype(float)
                         for key in ("object_pose", "goal_pose", "ee_pose"))
        planar = np.hypot(obj[:, 0] - goal[:, 0], obj[:, 1] - goal[:, 1]) <= TASK.place_tolerance
        supported = (blob["table_contact"].astype(bool)
                     & (np.abs(obj[:, 2] - TASK.cube_half_size) < 0.004))
        released = (blob["jaw_open"].astype(bool) & ~blob["fixed_contact"].astype(bool)
                    & ~blob["moving_contact"].astype(bool))
        stable = ((blob["linear_speed"].astype(float) <= TASK.max_linear_speed)
                  & (blob["angular_speed"].astype(float) <= TASK.max_angular_speed))
        tracker = SuccessTracker(TASK)
        lifted = np.zeros(steps + 1, dtype=bool)
        for index in range(1, steps + 1):
            tracker.update(Truth(**{name: blob[name][index] for name in Truth.__dataclass_fields__}))
            lifted[index] = tracker.lifted
    gap = np.linalg.norm(obj - ee, axis=1)
    flags = planar & supported & released & stable & lifted
    release = next((index for index in range(steps + 1) if flags[index]), None)
    if release is None:
        return None
    tail = action[release:]
    rows = len(tail)
    dz, dx, dy = tail[:, 2], tail[:, 0], tail[:, 1]
    commanded = ee[:-1] + action[:, :3] * TASK.max_delta
    # separation the policy could still have achieved, had the runner not stopped it: the commanded
    # z path integrated from the release, ignoring the termination rule
    z_path = ee[min(release, steps - 1), 2] + np.cumsum(dz[:rows]) * TASK.max_delta
    out_of_box = ((commanded[release:release + rows] < LOW)
                  | (commanded[release:release + rows] > HIGH))
    first_violation = int(np.flatnonzero(out_of_box.any(axis=1))[0]) if out_of_box.any() else None
    return {
        "label": label, "episode": directory.name, "run": directory.parent.parent.name,
        "release_step": release, "rows_after_release": rows,
        "mean_commanded_dz": round(float(dz.mean()), 4),
        "median_commanded_dz": round(float(np.median(dz)), 4),
        "rows_commanded_downward": int((dz < -0.05).sum()),
        "rows_commanded_upward": int((dz > 0.05).sum()),
        "share_commanded_upward": round(float((dz > 0.05).mean()), 3),
        "mean_abs_horizontal_mm": round(1000 * float(np.hypot(dx, dy).mean()) * TASK.max_delta, 2),
        "achieved_gap_at_release_mm": round(1000 * float(gap[release]), 2),
        "achieved_gap_final_mm": round(1000 * float(gap[steps]), 2),
        "ever_crossed_45mm": bool(gap[release:].max() >= TASK.retreat_distance),
        "hypothetical_z_rise_mm_if_run_continued": round(1000 * float(z_path.max() - ee[min(release, steps - 1), 2]), 2),
        "first_out_of_box_row_after_release": first_violation,
        "out_of_box_axes": sorted({f"{'xyz'[axis]}-{'low' if commanded[release + first_violation, axis] < LOW[axis] else 'high'}"
                                   for axis in range(3)} if first_violation is not None else set()),
    }


print("### student episodes that reached a release")
student = []
for run in sorted((LAB / "runs/evaluation").glob("*d1_pool*_home_20260928_001")):
    for episode in sorted((run / "episodes").iterdir()):
        row = profile(episode, run.name.replace("d1_d1_", "").replace("_home_20260928_001", ""))
        if row:
            row["seed"] = read_json(episode / "episode.json")["seed"]
            row["error"] = read_json(episode / "episode.json").get("error")
            student.append(row)
for row in student:
    print(f"{row['label']:20s} ep{row['episode']} seed={row['seed']} rows_after_release={row['rows_after_release']:4d} "
          f"mean_dz={row['mean_commanded_dz']:+.4f} down={row['rows_commanded_downward']:3d} "
          f"up={row['rows_commanded_upward']:3d} share_up={row['share_commanded_upward']:.3f} "
          f"gap_rel={row['achieved_gap_at_release_mm']:6.2f}mm gap_final={row['achieved_gap_final_mm']:6.2f}mm "
          f"crossed45={row['ever_crossed_45mm']} first_oob={row['first_out_of_box_row_after_release']} "
          f"{row['out_of_box_axes']} err={(row['error'] or 'none')[:22]}")

print("\n### expert reference (the demonstrated post-release profile)")
expert = []
for relative in ("runs/expert/m1_transport_research_20260925_001", "runs/expert/cube_place_cohort_a"):
    root = LAB / relative
    for episode in sorted(path for path in (root / "episodes").iterdir() if path.is_dir()):
        row = profile(episode, Path(relative).name)
        if row:
            expert.append(row)
up = [row["share_commanded_upward"] for row in expert]
down = [row["rows_commanded_downward"] for row in expert]
rows_after = [row["rows_after_release"] for row in expert]
print(f"expert episodes={len(expert)} rows_after_release median={int(np.median(rows_after))} "
      f"range={min(rows_after)}-{max(rows_after)}")
print(f"expert share_commanded_upward: median={np.median(up):.3f} min={min(up):.3f}")
print(f"expert rows_commanded_downward: median={int(np.median(down))} max={max(down)}")
print(f"expert crossed 45 mm after release: {sum(1 for row in expert if row['ever_crossed_45mm'])}"
      f"/{len(expert)}")
print(f"expert out-of-envelope after release: {sum(1 for row in expert if row['first_out_of_box_row_after_release'] is not None)}")

print("\n### separation")
student_up = [row["share_commanded_upward"] for row in student]
student_down = [row["rows_commanded_downward"] for row in student]
print(f"student episodes after release: {len(student)}; share_upward median={np.median(student_up):.3f}")
print(f"student rows_commanded_downward median={int(np.median(student_down))}")
print(f"students that crossed 45 mm: {sum(1 for row in student if row['ever_crossed_45mm'])}/{len(student)}")
print(f"students whose post-release commands go below the table plane: "
      f"{sum(1 for row in student if row['first_out_of_box_row_after_release'] is not None)}")
out = Path(LAB / "reports/d1_stage06_release_retreat_20260929/POST_RELEASE_COMMANDS.json")
import json
out.write_text(json.dumps({"reviewed_from": "existing traces, no rollout",
                           "demonstrated_release_to_withdraw_rows": list(DEMO_LATENCY),
                           "student": student,
                           "expert_summary": {
                               "episodes": len(expert),
                               "rows_after_release_median": int(np.median(rows_after)),
                               "share_commanded_upward_median": float(np.median(up)),
                               "crossed_45mm": sum(1 for row in expert if row["ever_crossed_45mm"]),
                               "out_of_envelope_after_release":
                                   sum(1 for row in expert if row["first_out_of_box_row_after_release"] is not None)}},
                          indent=1) + "\n", encoding="utf-8")
print(f"\nwrote {out.name}")
