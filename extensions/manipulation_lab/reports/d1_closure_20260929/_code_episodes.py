"""Deterministic implementation of reports/d1_closure_20260929/FAILURE_CODING_SPEC.md (version 1).

Reads the 20 home episodes of the five delivered D1 policies and writes EPISODE_FAILURES.csv.
No randomness, no clock, no vision. Reuses specs.SuccessTracker for the endpoint recomputation so the
coded endpoint is the registered predicate, not a reimplementation of it.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

LAB = Path("C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab")
import numpy as np                                                      # noqa: E402
import sys
sys.path.insert(0, str(LAB / "src"))
from manipulation_lab.specs import SuccessTracker, TaskSpec, Truth      # noqa: E402
from manipulation_lab.storage import file_hash, read_json               # noqa: E402

OUT = LAB / "reports/d1_closure_20260929/EPISODE_FAILURES.csv"
SUMMARY = LAB / "reports/d1_closure_20260929/_episode_summary.json"
STAGES = ["APPROACH_CONTACT", "GRASP", "LIFT", "TRANSPORT", "PLACEMENT_ATTEMPT", "PLACEMENT_SETTLED"]

policy_dirs = sorted(p for p in (LAB / "runs/evaluation").glob("*d1_pool*_home_20260928_001") if p.is_dir())
rows = []
for eval_dir in policy_dirs:
    manifest = read_json(eval_dir / "manifest.json")
    identity = manifest["identity"]
    spec = TaskSpec(**identity["spec"])
    run_rel = Path(str(identity["checkpoint_path"]))
    policy = run_rel.parents[1].name
    for episode_dir in sorted((eval_dir / "episodes").iterdir()):
        if not episode_dir.is_dir():
            continue
        receipt = read_json(episode_dir / "episode.json")
        trace = episode_dir / "trace.npz"
        base = {"policy_run": policy, "evaluation_run": eval_dir.name, "episode_key": episode_dir.name,
                "reset_seed": receipt["seed"], "index": receipt["index"],
                "receipt_success": receipt["success"], "receipt_lifted": receipt["lifted"],
                "receipt_termination": receipt["termination"], "receipt_steps": receipt["steps"],
                "recorded_error": (receipt.get("error") or "").replace("\n", " "),
                "receipt_clipped_actions": receipt.get("clipped_actions"),
                "receipt_sha256": file_hash(episode_dir / "episode.json")}
        if not trace.exists():
            rows.append({**base, "coding": "UNKNOWN_TRACE", "first_failure_stage": "UNKNOWN"})
            continue
        actual = file_hash(trace)
        with np.load(trace, allow_pickle=False) as blob:
            n = int(receipt["steps"])
            expected_state = (n + 1,)
            schema_ok = (blob["action"].shape == (n, 4)
                          and all(blob[k].shape == (expected_state[0], 7) for k in
                                  ("object_pose", "goal_pose", "ee_pose"))
                          and all(blob[k].shape == expected_state for k in
                                  ("linear_speed", "angular_speed", "fixed_contact", "moving_contact",
                                   "table_contact", "jaw_open"))
                          and np.allclose(blob["time"], np.arange(n + 1) / spec.control_hz, atol=1e-12))
            if not schema_ok:
                rows.append({**base, "coding": "UNKNOWN_SCHEMA", "first_failure_stage": "UNKNOWN"})
                continue
            obj = blob["object_pose"][:, :3].astype(float)
            goal = blob["goal_pose"][:, :3].astype(float)
            ee = blob["ee_pose"][:, :3].astype(float)
            lin = blob["linear_speed"].astype(float)
            ang = blob["angular_speed"].astype(float)
            fixed = blob["fixed_contact"].astype(bool)
            moving = blob["moving_contact"].astype(bool)
            table = blob["table_contact"].astype(bool)
            jaw = blob["jaw_open"].astype(bool)
            action = blob["action"].astype(float)
        tracker = SuccessTracker(spec)
        finite = np.all(np.isfinite(obj), axis=1) & np.all(np.isfinite(goal), axis=1) \
            & np.all(np.isfinite(ee), axis=1) & np.isfinite(lin) & np.isfinite(ang)
        contact = fixed | moving
        grasped = fixed & moving
        elevated = obj[:, 2] >= spec.cube_half_size + spec.lift_height
        lift_event = grasped & elevated & ~table & finite
        planar = np.hypot(obj[:, 0] - goal[:, 0], obj[:, 1] - goal[:, 1]) <= spec.place_tolerance
        supported = table & (np.abs(obj[:, 2] - spec.cube_half_size) < 0.004)
        released = jaw & ~fixed & ~moving
        retreat = np.linalg.norm(obj - ee, axis=1) >= spec.retreat_distance
        stable = (lin <= spec.max_linear_speed) & (ang <= spec.max_angular_speed)
        lifted_by = np.zeros(n + 1, dtype=bool)
        run = 0
        best_run = 0
        settled = False
        recomputed_success = False
        recomputed_lifted = False
        for i in range(1, n + 1):
            tracker.update(Truth(**{k: v[i] for k, v in {
                "object_pose": obj, "goal_pose": goal, "ee_pose": ee, "linear_speed": lin,
                "angular_speed": ang, "fixed_contact": fixed, "moving_contact": moving,
                "table_contact": table, "jaw_open": jaw}.items()}))
            lifted_by[i] = tracker.lifted
            ready = (lifted_by[i - 1] and planar[i] and supported[i] and released[i]
                     and retreat[i] and stable[i] and bool(finite[i]))
            run = run + 1 if ready else 0
            best_run = max(best_run, run)
            if run >= math.ceil(spec.stable_seconds * spec.control_hz):
                settled = True
        recomputed_lifted = bool(tracker.lifted)
        recomputed_success = bool(tracker.success)
        if recomputed_success != bool(receipt["success"]) or recomputed_lifted != bool(receipt["lifted"]):
            rows.append({**base, "coding": "RECEIPT_DISAGREES", "first_failure_stage": "UNKNOWN",
                         "recomputed_success": recomputed_success, "recomputed_lifted": recomputed_lifted})
            continue
        nonfinite_index = next((i for i in range(n + 1) if not finite[i]), None)
        first = lambda mask, floor=1: (int(np.argmax(mask[floor:]) + floor) if mask[floor:].any() else None)
        lift_index = first(lift_event)
        contact_index = first(contact)
        grasp_index = first(grasped)
        planar_after_lift = planar & (np.arange(n + 1) >= (lift_index or n + 1))
        transport_index = first(planar_after_lift)
        attempt_mask = released & supported & (np.arange(n + 1) >= (transport_index if transport_index else n + 1))
        attempt_index = first(attempt_mask)
        achieved = {
            "APPROACH_CONTACT": contact_index is not None,
            "GRASP": grasp_index is not None,
            "LIFT": lift_index is not None,
            "TRANSPORT": transport_index is not None,
            "PLACEMENT_ATTEMPT": attempt_index is not None,
            "PLACEMENT_SETTLED": settled}
        unachieved = [stage for stage in STAGES if not achieved[stage]]
        coding = "KNOWN"
        if nonfinite_index is not None and not achieved["PLACEMENT_SETTLED"]:
            coding = "UNKNOWN_NONFINITE"
        def longest_run(mask):
            best = current = 0
            for value in mask:
                current = current + 1 if value else 0
                best = max(best, current)
            return best
        obj_ee = np.linalg.norm(obj - ee, axis=1)
        planar_distance = np.hypot(obj[:, 0] - goal[:, 0], obj[:, 1] - goal[:, 1])
        after = slice(lift_index or 1, None)
        rows.append({**base,
            "coding": coding,
            "first_failure_stage": (unachieved[0] if unachieved else "NONE"),
            "competing_unachieved_stages": "|".join(unachieved),
            "contact_index": contact_index, "grasp_index": grasp_index, "lift_index": lift_index,
            "transport_index": transport_index, "placement_attempt_index": attempt_index,
            "max_grasp_run": longest_run(grasped[1:]),
            "ever_grasped_steps": int(grasped[1:].sum()),
            "min_object_ee_distance": round(float(obj_ee[1:].min()), 5),
            "min_planar_distance_after_lift": (round(float(planar_distance[after].min()), 5)
                                                if lift_index else None),
            "final_object_goal_planar": round(float(planar_distance[n]), 5),
            "final_object_z": round(float(obj[n][2]), 5),
            "ever_supported_after_lift": bool(supported[after].any()) if lift_index else False,
            "ever_released_after_lift": bool(released[after].any()) if lift_index else False,
            "best_ready_run": best_run,
            "settled_steps_required": math.ceil(spec.stable_seconds * spec.control_hz),
            "recomputed_success": recomputed_success, "recomputed_lifted": recomputed_lifted,
            "nonfinite_state_index": nonfinite_index,
            "action_clipped_count": int(np.sum(np.abs(action) > 1.0)),
            "trace_sha256": actual, "trace_checksum_matches": actual == receipt["trace_sha256"],
            "trace_bytes": trace.stat().st_size})

columns = sorted({key for row in rows for key in row}, key=str)
with OUT.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for row in sorted(rows, key=lambda r: (r["policy_run"], r["episode_key"])):
        writer.writerow(row)
digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
SUMMARY.write_text(json.dumps({"rows": len(rows), "csv_sha256": digest,
                                "first_failure_stage_counts": {stage: sum(1 for r in rows
                                                                          if r.get("first_failure_stage") == stage)
                                                                for stage in STAGES + ["NONE", "UNKNOWN"]},
                                "coding_counts": {c: sum(1 for r in rows if r["coding"] == c)
                                                   for c in sorted({r["coding"] for r in rows})},
                                "checksum_mismatches": [r["episode_key"] for r in rows
                                                        if r.get("trace_checksum_matches") is False],
                                "receipt_disagreements": [r for r in rows if r["coding"] == "RECEIPT_DISAGREES"]},
                               indent=1), encoding="utf-8")
print("episodes coded:", len(rows), "csv sha256:", digest[:16])
print(json.dumps(json.loads(SUMMARY.read_text(encoding="utf-8")), indent=1))
