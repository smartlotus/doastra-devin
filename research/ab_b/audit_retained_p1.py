"""Recompute AB-B's historical motivation from committed P1/DDIM25 trajectories.

Read-only over the two named closed runs; no policy, simulation, or dataset writes.
All 100 physical roots are exposed background, excluded from fresh AB-B splits.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path

import numpy as np


SOURCES = {
    "fte_6101": "runs/p1_closeout_20261008/evaluation/fte_6101/units/evaluation",
    "fte_6102": "runs/p1_closeout_20261008/evaluation/fte_6102/units/evaluation",
    "ddim25": "runs/paper_sampler_20261012/units/evaluation",
}
POSITION_M = 0.015
YAW_DEG = 5.0
HORIZON = 1000


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def read_arm(path: Path, arm: str) -> tuple[dict, str]:
    rows = {}
    inventory = hashlib.sha256()
    for receipt in sorted(path.glob("*.json")):
        row_bytes = receipt.read_bytes()
        unit = json.loads(row_bytes)
        row = unit["row"]
        seed = row["reset_seed"]
        check(unit["key"] == f"{arm}|home|{seed}" and row["model"] == arm, f"{receipt}: unit identity")
        check(hashlib.sha256(unit["key"].encode()).hexdigest() == receipt.stem, f"{receipt}: key digest")
        check(seed not in rows and row["valid"] and not row["initial_success"], f"{receipt}: eligibility/duplicate")
        check(row["condition"] == "home" and row["mode"] == "h6", f"{receipt}: protocol")
        raw = receipt.with_suffix(".npz").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        check(digest == unit["arrays_sha256"], f"{receipt}: array checksum")
        inventory.update(hashlib.sha256(row_bytes).digest())
        inventory.update(bytes.fromhex(digest))
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            position = z["dxy"]
            yaw = np.abs(z["yaw_error_deg"])
            steps = row["steps"]
            check(0 < steps <= HORIZON and position.shape == yaw.shape == (steps + 1,), f"{receipt}: horizon/shape")
            check(z["action_xy"].shape == (steps, 2), f"{receipt}: executed action count")
            check(np.isfinite(position).all() and (position >= 0).all() and np.isfinite(yaw).all(),
                  f"{receipt}: invalid pose")
            at_position, at_yaw = position <= POSITION_M, yaw <= YAW_DEG
            hits = np.flatnonzero(at_position & at_yaw)
            first = int(hits[0]) if hits.size else None
            check(first != 0 and bool(hits.size) == row["success"] and first == row["first_success_step"],
                  f"{receipt}: native outcome")
            check((first == steps) if row["success"] else (steps == HORIZON), f"{receipt}: native termination")
            state = row["initial_state_sha256"]
            check(len(state) == 64 and len(bytes.fromhex(state)) == 32, f"{receipt}: physical pairing hash")
            phase = ("success" if row["success"] else "both_different_times" if at_position.any() and at_yaw.any()
                     else "position_only" if at_position.any() else "yaw_only" if at_yaw.any() else "neither")
            rows[seed] = (state, row["success"], phase, steps, first)
    check(len(rows) == 100 and len({r[0] for r in rows.values()}) == 100, f"{path}: 100 distinct physical roots required")
    return rows, inventory.hexdigest()


def audit(root: Path) -> dict:
    arms, manifests = {}, {}
    for arm, rel in SOURCES.items():
        arms[arm], manifests[arm] = read_arm(root / rel, arm)
    teacher = arms["ddim25"]
    paired = {}
    for name in ("fte_6101", "fte_6102"):
        student = arms[name]
        check({i: r[0] for i, r in student.items()} == {i: r[0] for i, r in teacher.items()},
              f"{name}: physical pairing mismatch")
        teacher_only = [r for seed, r in student.items() if teacher[seed][1] and not r[1]]
        paired[name] = {
            "ddim25_only": len(teacher_only),
            "fte_only": sum(r[1] and not teacher[seed][1] for seed, r in student.items()),
            "both": sum(r[1] and teacher[seed][1] for seed, r in student.items()),
            "neither": sum(not r[1] and not teacher[seed][1] for seed, r in student.items()),
            "fte_trace_attainment_on_ddim25_only_roots": dict(sorted(Counter(r[2] for r in teacher_only).items())),
        }
    return {
        "status": "HISTORICAL_TRACE_RECOMPUTATION_PASS",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": SOURCES,
        "ordered_receipt_and_array_sha256": manifests,
        "cohort": "P1 100 retained home roots / DEVELOPMENT_EXPOSED / fixed endpoints",
        "original_episodes_verified": sum(map(len, arms.values())),
        "per_arm": {
            name: {
                "trace_attainment": dict(sorted(Counter(r[2] for r in rows.values()).items())),
                "controls_from_original_runs": sum(r[3] for r in rows.values()),
                "success_before_or_at_120": sum(r[4] is not None and r[4] <= 120 for r in rows.values()),
                "success_before_or_at_360": sum(r[4] is not None and r[4] <= 360 for r in rows.values()),
            }
            for name, rows in arms.items()
        },
        "paired": paired,
        "new_controls": 0,
        "new_policy_queries": 0,
        "new_training_updates": 0,
        "limits": ["Trace outcomes and saved pairing hashes only; no fresh policy qualification.",
                   "Component attainment is descriptive, not causal or a substitute for joint success.",
                   "Post-step contact bit is not used; archived inputs cannot establish new midcut restore parity."],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.project_root.resolve(strict=True)), indent=2))


if __name__ == "__main__":
    main()
