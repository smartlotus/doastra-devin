"""Where in the episode does each policy ever command upward? CPU only, existing traces.

Separates "the retreat action is not in the policy at all" from "it exists earlier in the episode but
disappears the moment the jaw opens", using the same commanded-action channel as before.
"""
from pathlib import Path
import sys

import numpy as np

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "src"))

from manipulation_lab.specs import SuccessTracker, TaskSpec, Truth        # noqa: E402
from manipulation_lab.storage import read_json                             # noqa: E402

TASK = TaskSpec()
UP = 0.05


def window(directory):
    with np.load(directory / "trace.npz", allow_pickle=False) as blob:
        steps = int(blob["action"].shape[0])
        action = blob["action"].astype(float)
        jaw = blob["jaw_open"].astype(bool)
        obj, goal, ee = (blob[key][:, :3].astype(float)
                         for key in ("object_pose", "goal_pose", "ee_pose"))
        planar = np.hypot(obj[:, 0] - goal[:, 0], obj[:, 1] - goal[:, 1]) <= TASK.place_tolerance
        supported = (blob["table_contact"].astype(bool)
                     & (np.abs(obj[:, 2] - TASK.cube_half_size) < 0.004))
        stable = ((blob["linear_speed"].astype(float) <= TASK.max_linear_speed)
                  & (blob["angular_speed"].astype(float) <= TASK.max_angular_speed))
        tracker = SuccessTracker(TASK)
        lifted = np.zeros(steps + 1, dtype=bool)
        for index in range(1, steps + 1):
            tracker.update(Truth(**{name: blob[name][index] for name in Truth.__dataclass_fields__}))
            lifted[index] = tracker.lifted
    first_open = next((int(index) for index in np.flatnonzero(jaw[1:])), None)
    release = next((index for index in range(steps + 1)
                    if (planar & supported & jaw & stable & lifted)[index]), None)
    dz = action[:, 2]
    def share(lo, hi):
        return None if hi <= lo else round(float((dz[lo:hi] > UP).mean()), 3)
    return {"steps": steps, "first_jaw_open_row": first_open, "release_row": release,
            "lifted": bool(lifted[steps]), "upward_share_whole": share(0, steps),
            "upward_share_before_jaw_open": share(0, first_open) if first_open else None,
            "upward_share_after_jaw_open": share(first_open, steps) if first_open else None,
            "upward_share_after_release": share(release, steps) if release else None,
            "downward_rows_after_release": None if release is None
                else int((dz[release:] < -UP).sum())}


def summarise(title, rows):
    print(f"\n### {title}")
    print(f"{'run/episode':40s} {'steps':6s} {'open':5s} {'rel':5s} {'whole':7s} "
          f"{'pre-open':9s} {'post-open':10s} {'post-release':13s} {'down_rows':9s} lifted")
    for row in rows:
        print(f"{row['name']:40s} {row['steps']:6d} {str(row['first_jaw_open_row']):5s} "
              f"{str(row['release_row']):5s} {str(row['upward_share_whole']):7s} "
              f"{str(row['upward_share_before_jaw_open']):9s} "
              f"{str(row['upward_share_after_jaw_open']):10s} "
              f"{str(row['upward_share_after_release']):13s} "
              f"{str(row['downward_rows_after_release']):9s} {row['lifted']}")


def collect(pattern, label):
    rows = []
    for run in sorted((LAB / "runs/evaluation").glob(pattern)) if "evaluation" in pattern else []:
        for episode in sorted((run / "episodes").iterdir()):
            row = window(episode)
            row["name"] = f"{label}/{run.name.replace('d1_d1_', '').replace('_home_20260928_001', '')}/{episode.name}"
            rows.append(row)
    return rows


student = []
for run in sorted((LAB / "runs/evaluation").glob("*d1_pool*_home_20260928_001")):
    for episode in sorted((run / "episodes").iterdir()):
        row = window(episode)
        row["name"] = f"{run.name.replace('d1_d1_', '').replace('_home_20260928_001', '')}/{episode.name}"
        student.append(row)
summarise("student closed-loop episodes (20)", student)

expert = []
for relative in ("runs/expert/m1_transport_research_20260925_001", "runs/expert/cube_place_cohort_a"):
    root = LAB / relative
    for episode in sorted(path for path in (root / "episodes").iterdir() if path.is_dir()):
        row = window(episode)
        row["name"] = f"{Path(relative).name}/{episode.name}"
        expert.append(row)
summarise("expert demonstrations (first 12 of 84 shown)", expert[:12])

def pooled(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return None if not values else round(float(np.median(values)), 3)

print("\n### pooled medians")
print(f"expert   : whole={pooled(expert, 'upward_share_whole')} pre-open={pooled(expert, 'upward_share_before_jaw_open')}"
      f" post-open={pooled(expert, 'upward_share_after_jaw_open')} post-release={pooled(expert, 'upward_share_after_release')}")
for policy in sorted({row["name"].split("/")[0] for row in student}):
    subset = [row for row in student if row["name"].startswith(policy + "/")]
    print(f"{policy:22s}: whole={pooled(subset, 'upward_share_whole')} "
          f"pre-open={pooled(subset, 'upward_share_before_jaw_open')} "
          f"post-open={pooled(subset, 'upward_share_after_jaw_open')} "
          f"post-release={pooled(subset, 'upward_share_after_release')} "
          f"episodes_with_any_upward_after_release="
          f"{sum(1 for row in subset if (row['upward_share_after_release'] or 0) > 0)}"
          f"/{len(subset)}")

import json
(LAB / "reports/d1_stage06_release_retreat_20260929/UPWARD_COMMAND_MAP.json").write_text(
    json.dumps({"student": student, "expert": expert,
                "expert_medians": {key: pooled(expert, key) for key in (
                    "upward_share_whole", "upward_share_before_jaw_open",
                    "upward_share_after_jaw_open", "upward_share_after_release")}},
               indent=1) + "\n", encoding="utf-8")
print("\nwrote UPWARD_COMMAND_MAP.json")
