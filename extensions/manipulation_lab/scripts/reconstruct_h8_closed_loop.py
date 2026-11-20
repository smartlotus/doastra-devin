"""Closed-loop event reconstruction for the H8 delivered models' home traces.

Rebuilds per-episode events from raw traces using the ORIGINAL task-spec gates
(specs.SuccessTracker semantics): grasped = fixed&moving contact; lifted gate =
grasped AND z >= half+lift_height AND off table (latched); planar tolerance
0.018; supported = table contact with |z-half|<0.004; released = jaw_open and
no contact; retreat >= 0.045; stable = speed limits for ceil(0.5*10)=5 steps.
Read-only CPU analysis over the eight existing home traces.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = {"half": 0.012, "lift_height": 0.03, "place_tolerance": 0.018,
        "retreat_distance": 0.045, "stable_seconds": 0.5, "control_hz": 10,
        "max_linear_speed": 0.025, "max_angular_speed": 0.5}
STABLE_STEPS = math.ceil(SPEC["stable_seconds"] * SPEC["control_hz"])
OUT = ROOT / "reports/h8_adjudication_20260926/adj_001"


def reconstruct(trace_path):
    with np.load(trace_path, allow_pickle=False) as blob:
        obj = blob["object_pose"][:, :3].astype(np.float64)
        ee = blob["ee_pose"][:, :3].astype(np.float64)
        jaw = blob["jaw_open"].astype(np.float64)
        fixed = blob["fixed_contact"].astype(np.float64)
        moving = blob["moving_contact"].astype(np.float64)
        table = blob["table_contact"].astype(np.float64)
        goal = blob["goal_pose"][0, :3].astype(np.float64)
        speed = np.stack([blob["linear_speed"], blob["angular_speed"]], axis=1).astype(np.float64) \
            if "linear_speed" in blob and "angular_speed" in blob else None
    grasped = (fixed > 0.5) & (moving > 0.5)
    elevated = obj[:, 2] >= SPEC["half"] + SPEC["lift_height"]
    lifted_gate = grasped & elevated & (table < 0.5)
    lifted_latch = np.logical_not(np.logical_not(lifted_gate).cumsum().astype(bool)) & lifted_gate.cumsum().astype(bool)
    lifted_latch = np.zeros(len(obj), dtype=bool)
    seen_lift = False
    for i in range(len(obj)):
        seen_lift = seen_lift or bool(lifted_gate[i])
        lifted_latch[i] = seen_lift
    first_contact = int(np.argmax(grasped)) if grasped.any() else None
    first_lift = int(np.argmax(lifted_latch)) if lifted_latch.any() else None
    planar = np.hypot(obj[:, 0] - goal[0], obj[:, 1] - goal[1])
    planar_ok = planar <= SPEC["place_tolerance"]
    released = (jaw > 0.5) & (fixed < 0.5) & (moving < 0.5)
    first_release = None
    if first_lift is not None:
        after = range(first_lift, len(obj))
        for i in after:
            if released[i]:
                first_release = i
                break
    supported = (table > 0.5) & (np.abs(obj[:, 2] - SPEC["half"]) < 0.004)
    retreat = np.array([math.dist(obj[i], ee[i]) >= SPEC["retreat_distance"] for i in range(len(obj))])
    stable_ok = None
    if speed is not None:
        stable_ok = (speed[:, 0] <= SPEC["max_linear_speed"]) & (speed[:, 1] <= SPEC["max_angular_speed"])
    stable_tail = 0
    if stable_ok is not None:
        for i in range(len(obj) - 1, -1, -1):
            if stable_ok[i] and planar_ok[i] and supported[i] and released[i] and retreat[i] and lifted_latch[i]:
                stable_tail += 1
            else:
                break
    return {"grasped": grasped, "lifted_latch": lifted_latch, "planar": planar,
            "planar_ok": planar_ok, "released": released, "supported": supported,
            "retreat": retreat, "stable_tail": stable_tail, "goal": goal,
            "first_contact": first_contact, "first_lift": first_lift,
            "first_release": first_release, "jaw": jaw, "obj": obj, "table": table,
            "elevated": elevated}


def classify(events):
    if events["first_contact"] is None:
        return "never_grasped"
    if events["first_lift"] is None:
        return "contact_but_never_lifted"
    if not events["planar_ok"].any() and events["first_release"] is None:
        return "slipped_while_closed"
    if events["first_release"] is not None and not events["planar_ok"][events["first_release"]]:
        return "released_off_target"
    if not events["released"].any():
        return "at_goal_still_holding"
    if events["stable_tail"] < STABLE_STEPS:
        return "placed_but_unstable"
    return "success_chain_complete"


def main():
    rows = []
    for seed in (879221, 879251):
        run = ROOT / f"runs/evaluation/m1_rst_seed{seed}_home_20260925_001/episodes"
        for episode in sorted(run.iterdir()):
            receipt = json.loads((episode / "episode.json").read_text())
            trace = episode / "trace.npz"
            if not trace.exists():
                rows.append({"seed": seed, "episode": episode.name, "status": "unknown",
                             "reason": "trace missing"})
                continue
            ev = reconstruct(trace)
            goal = ev["goal"]
            release_err = (None if ev["first_release"] is None else
                           round(float(ev["planar"][ev["first_release"]]), 4))
            final_err = round(float(ev["planar"][-1]), 4)
            category = classify(ev)
            rows.append({
                "seed": seed, "episode": episode.name, "status": "reconstructed",
                "recorded_lifted": bool(receipt.get("lifted", False)),
                "recorded_success": bool(receipt.get("success", False)),
                "first_contact_frame": ev["first_contact"],
                "first_lifted_gate_frame": ev["first_lift"],
                "first_release_frame": ev["first_release"],
                "release_goal_planar_error_m": release_err,
                "final_goal_planar_error_m": final_err,
                "ever_planar_within_tolerance": bool(ev["planar_ok"].any()),
                "stable_tail_steps": ev["stable_tail"],
                "stable_required": STABLE_STEPS,
                "failure_category": category,
            })
    OUT = OUT_DIR if (OUT_DIR := Path(__file__).resolve().parents[1] / "reports/h8_adjudication_20260926/adj_001") else None
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "CLOSED_LOOP_EVENTS.csv"
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(csv_path)
    for row in rows:
        print({k: v for k, v in row.items() if k not in ("status",)})


if __name__ == "__main__":
    main()
