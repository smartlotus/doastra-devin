"""Offline follow-up measurements for the D1 closure. Reads existing traces only; launches nothing.

Two analyses, both descriptive and both computed after the coding contract in
FAILURE_CODING_SPEC.md was frozen, so neither can move a coded stage label:

1. conjunct census - for each episode that reached the settle test, how many post-lift steps each
   registered conjunct holds, and which single conjunct is the sole blocker at those steps.
2. persistence test - after the first step where everything except gripper retreat holds, does the
   cube physically remain at the goal without contact, and does the end-effector re-contact it.

The retreat-dropped counterfactual is reported to bound how much of the score depends on one
conjunct. It is NOT a proposed acceptance rule: re-tuning the endpoint on these same twenty
endpoints would be threshold refitting on the data that motivated it.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import sys

LAB = Path("C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab")
sys.path.insert(0, str(LAB / "src"))
from manipulation_lab.specs import TaskSpec                              # noqa: E402
from manipulation_lab.storage import file_hash, read_json                # noqa: E402

SPEC = TaskSpec(**read_json(sorted((LAB / "runs/evaluation").glob(
    "*d1_pool*_home_20260928_001/manifest.json"))[0])["identity"]["spec"])
LIFT_Z = SPEC.cube_half_size + SPEC.lift_height
STABLE_RUN = 5


def episode_arrays(path):
    with np.load(path, allow_pickle=False) as blob:
        obj = blob["object_pose"][:, :3].astype(float)
        goal = blob["goal_pose"][:, :3].astype(float)
        ee = blob["ee_pose"][:, :3].astype(float)
        fixed = blob["fixed_contact"].astype(bool)
        moving = blob["moving_contact"].astype(bool)
        table = blob["table_contact"].astype(bool)
        jaw = blob["jaw_open"].astype(bool)
        lin = blob["linear_speed"].astype(float)
        ang = blob["angular_speed"].astype(float)
    planar = np.hypot(obj[:, 0] - goal[:, 0], obj[:, 1] - goal[:, 1]) <= SPEC.place_tolerance
    supported = table & (np.abs(obj[:, 2] - SPEC.cube_half_size) < 0.004)
    released = jaw & ~fixed & ~moving
    retreat = np.linalg.norm(obj - ee, axis=1) >= SPEC.retreat_distance
    stable = (lin <= SPEC.max_linear_speed) & (ang <= SPEC.max_angular_speed)
    lifted = np.zeros(obj.shape[0], dtype=bool)
    event = (fixed & moving) & (obj[:, 2] >= LIFT_Z) & ~table
    for i in range(1, obj.shape[0]):
        lifted[i] = bool(event[i]) or lifted[i - 1]
    return {"obj": obj, "ee": ee, "planar": planar, "supported": supported, "released": released,
            "retreat": retreat, "stable": stable, "lifted": lifted, "event": event,
            "contact": fixed | moving, "n": int(obj.shape[0] - 1)}


def longest(mask, lifted):
    best = current = 0
    for i in range(1, len(mask)):
        current = current + 1 if (mask[i] and lifted[i - 1]) else 0
        best = max(best, current)
    return best


results = {"constants_used": {"place_tolerance_m": SPEC.place_tolerance, "lift_height_m": SPEC.lift_height,
                               "cube_half_size_m": SPEC.cube_half_size, "retreat_distance_m": SPEC.retreat_distance,
                               "max_linear_speed": SPEC.max_linear_speed, "max_angular_speed": SPEC.max_angular_speed,
                               "stable_steps_required": STABLE_RUN, "task": "cube_place"},
           "episodes": [], "aggregates": {}}
counterfactual = {"registered_success": 0, "registered_recomputed": 0, "without_retreat_conjunct": 0,
                   "ever_planar_supported_released": 0}

for eval_dir in sorted((LAB / "runs/evaluation").glob("*d1_pool*_home_20260928_001")):
    for episode_dir in sorted((eval_dir / "episodes").iterdir()):
        if not episode_dir.is_dir():
            continue
        receipt = read_json(episode_dir / "episode.json")
        arrays = episode_arrays(episode_dir / "trace.npz")
        n = arrays["n"]
        lifted, planar, supported, released, retreat, stable = (
            arrays["lifted"], arrays["planar"], arrays["supported"], arrays["released"],
            arrays["retreat"], arrays["stable"])
        first_lift = next((i for i in range(1, n + 1) if arrays["event"][i]), None)
        window = np.zeros(n + 1, dtype=bool)
        window[first_lift:] = True if first_lift else False
        base = lifted & window
        conjuncts = {"planar": planar, "supported": supported, "released": released,
                      "retreat": retreat, "stable": stable}
        census = {name: int((mask & base).sum()) for name, mask in conjuncts.items()}
        sole_blocker = {}
        for name, mask in conjuncts.items():
            others = np.ones(n + 1, dtype=bool)
            for other_name, other_mask in conjuncts.items():
                if other_name != name:
                    others &= other_mask
            sole_blocker[name] = int((base & others & ~mask).sum())
        with_retreat = longest(planar & supported & released & retreat & stable, lifted) >= STABLE_RUN
        without_retreat = longest(planar & supported & released & stable, lifted) >= STABLE_RUN
        triple_any = bool((planar & supported & released & base).any())
        persistence = {"first_non_retreat_ready_step": None, "consecutive_steps_held_after": 0,
                        "recontact_after": None, "min_ee_object_distance_after": None,
                        "classification": "NO_READY_STEP"}
        ready = planar & supported & released & stable
        tau = next((i for i in range(1, n + 1) if ready[i] and lifted[i - 1]), None)
        if tau is not None:
            hold = 0
            for i in range(tau + 1, n + 1):
                if planar[i] and supported[i] and not arrays["contact"][i]:
                    hold += 1
                else:
                    break
            tail = slice(tau + 1, n + 1)
            persistence = {
                "first_non_retreat_ready_step": tau, "consecutive_steps_held_after": hold,
                "recontact_after": bool(arrays["contact"][tail].any()) if tau < n else False,
                "min_ee_object_distance_after": (round(float(np.linalg.norm(
                    arrays["obj"][tail] - arrays["ee"][tail], axis=1).min()), 5) if tau < n else None),
                "classification": ("PLACED_AND_HELD" if hold >= STABLE_RUN else
                                    "HELD_BRIEF" if hold > 0 else "LOST_IMMEDIATELY")}
        counterfactual["registered_success"] += bool(receipt["success"])
        counterfactual["registered_recomputed"] += with_retreat
        counterfactual["without_retreat_conjunct"] += without_retreat
        counterfactual["ever_planar_supported_released"] += triple_any
        results["episodes"].append({
            "policy_run": eval_dir.name, "episode_key": episode_dir.name, "reset_seed": receipt["seed"],
            "steps": n, "receipt_success": bool(receipt["success"]), "receipt_lifted": bool(receipt["lifted"]),
            "first_lift_step": first_lift, "post_lift_conjunct_census": census,
            "sole_blocker_step_counts": sole_blocker,
            "recomputed_settled_with_retreat": with_retreat,
            "recomputed_settled_without_retreat_conjunct": without_retreat,
            "ever_planar_supported_released_post_lift": triple_any,
            "placement_persistence": persistence})

by_policy = defaultdict(lambda: {"episodes": 0, "registered": 0, "recomputed": 0, "without_retreat": 0})
for row in results["episodes"]:
    key = row["policy_run"].replace("d1_d1_", "d1_")
    aggregate = by_policy[key]
    aggregate["episodes"] += 1
    aggregate["registered"] += row["receipt_success"]
    aggregate["recomputed"] += row["recomputed_settled_with_retreat"]
    aggregate["without_retreat"] += row["recomputed_settled_without_retreat_conjunct"]
persistence_counts = {}
for row in results["episodes"]:
    classification = row["placement_persistence"]["classification"]
    persistence_counts[classification] = persistence_counts.get(classification, 0) + 1
results["aggregates"] = {"counterfactual_over_20_episodes": counterfactual,
                          "by_policy": {k: dict(v) for k, v in sorted(by_policy.items())},
                          "persistence_classes": dict(sorted(persistence_counts.items())),
                          "sole_blocker_retreat_episodes": sum(
                              1 for row in results["episodes"]
                              if row["sole_blocker_step_counts"].get("retreat", 0) > 0
                              and all(v == 0 for k, v in row["sole_blocker_step_counts"].items()
                                      if k != "retreat"))}
results["instrument_sha256"] = file_hash(Path(__file__))
OUT = LAB / "reports/d1_closure_20260929/OFFLINE_FOLLOWUP_ANALYSIS.json"
OUT.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
print("episodes", len(results["episodes"]))
print(json.dumps(results["aggregates"]["counterfactual_over_20_episodes"], indent=1))
print(json.dumps(results["aggregates"]["persistence_classes"], indent=1))
print("retreat as sole blocker in:", results["aggregates"]["sole_blocker_retreat_episodes"], "episodes")
print("wrote", OUT.name)
