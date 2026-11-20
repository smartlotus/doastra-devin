"""Bounded original-scene renderer and file-backed continuation rehearsal."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .native_state import capture, integration, load, restore, save
from .serving import prepare_history


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def guard_assets(project, contract):
    for relative, expected in contract["files"].items():
        path = (project / relative).resolve(strict=True)
        if not path.is_relative_to(project) or digest(path) != expected:
            raise ValueError(f"frozen source or input drift: {relative}")


def run(project, output, contract):
    started = time.monotonic()
    wall_deadline = datetime.fromisoformat(contract["wall_deadline_utc"])
    counts = dict(resets=0, renders=0, controls=0, restores=0, physics_steps=0, teacher_queries=0, student_queries=0)

    def guard():
        if ((project / "STOP").exists() or (output / "STOP").exists()
                or time.monotonic() - started > contract["max_active_seconds"]
                or datetime.now(timezone.utc) > wall_deadline):
            raise RuntimeError("STOP or frozen wall-time limit")
        if shutil.disk_usage(output).free < contract["min_free_bytes"]:
            raise RuntimeError("engineering evidence reserve fell below its frozen floor")

    guard()
    guard_assets(project, contract)
    sys.path.insert(0, str(project / contract["wrapper_dir"]))
    import mujoco
    import gymnasium
    from env_gym_ee import PushT

    if mujoco.__version__ != contract["mujoco_version"] or gymnasium.__version__ != contract["gymnasium_version"]:
        raise ValueError("environment versions differ from the rehearsal")

    def environment():
        guard()
        env = PushT(project / contract["scene"], max_steps=1000)
        if env.model.opt.timestep != 0.002:
            env.close()
            raise ValueError("original SO100 substep duration drift")
        return env

    def step(env, history, action):
        guard()
        if counts["controls"] >= contract["max_controls"]:
            raise RuntimeError("control budget exhausted")
        counts["controls"] += 1  # Reserve before executing.
        counts["physics_steps"] += 50
        counts["renders"] += 1
        frame, _, term, trunc, info = env.step(action)
        if term != (info["dxy"] <= 0.015 and abs(info["dyaw"]) <= 5):
            raise ValueError("native success predicate drift")
        if term or trunc:
            raise RuntimeError("fixed engineering sequence unexpectedly became terminal")
        history[:] = [history[-1], frame]
        _, view = prepare_history(*history, previous_step=env.current_step - 1, current_step=env.current_step)
        actual = env.data.mocap_pos[env.mocap_id, :2].astype(np.float32)
        if not np.array_equal(actual, action):
            raise ValueError("physical mocap XY differs from served action")
        return {
            "control": env.current_step,
            "absolute_xy_m": actual.tolist(),
            "integration_sha256": sha256(integration(env, mujoco).tobytes()).hexdigest(),
            "history_sha256": view,
            "dxy_m": info["dxy"],
            "yaw_deg": info["dyaw"],
            "terminal": bool(term or trunc),
        }

    def restore_file(env, path, checksum):
        guard()
        counts["restores"] += 1
        counts["renders"] += 1
        return restore(env, mujoco, load(path, checksum), binding=contract["identity"])

    prefix = np.asarray(contract["capture_prefix_xy_m"], dtype=np.float32)
    actions = np.asarray(contract["branch_xy_m"], dtype=np.float32)
    lower, upper = map(np.asarray, contract["absolute_xy_bounds_m"])
    if (prefix.shape != (6, 2) or actions.shape != (12, 2)
            or any(not np.isfinite(v).all() or (v < lower).any() or (v > upper).any() for v in (prefix, actions))
            or contract["max_controls"] != 30):
        raise ValueError("fixed 6 + 2x12 control matrix or envelope drift")
    empty = np.empty((0, 2), dtype=np.float32)
    cut_path, mid_path = output / "CUT_AT_006.npz", output / "STOP_AT_009.npz"
    env = environment()
    try:
        counts["resets"] += 1
        counts["renders"] += 1
        frame, _ = env.reset(seed=contract["engineering_reset_seed"])
        if (any(np.std(frame[name]) < 5 for name in ("cam_top", "cam_side"))
                or np.array_equal(frame["cam_top"], frame["cam_side"])):
            raise ValueError("original cameras are blank or duplicated")
        history = [frame, frame]
        for action in prefix:
            step(env, history, action)
        cut = capture(env, mujoco, history, empty, binding=contract["identity"],
                      query_rng=None, counters=counts.copy())
        # Reserve room for the compact result after both complete checkpoints.
        budget = contract["max_retained_bytes"] - 65536
        cut_sha = save(cut_path, cut, max_bytes=budget)
        reference = [step(env, history, action) for action in actions]
        history, pending, _ = restore_file(env, cut_path, cut_sha)
        if pending.size:
            raise ValueError("cut is not an H6 boundary")
        observed = [step(env, history, action) for action in actions[:3]]
        stopped = capture(env, mujoco, history, actions[3:6], binding=contract["identity"],
                          query_rng=None, counters=counts.copy())
        mid_sha = save(mid_path, stopped, max_bytes=budget - cut_path.stat().st_size)
        before = counts.copy()
    finally:
        env.close()

    env = environment()
    try:
        history, pending, checkpoint = restore_file(env, mid_path, mid_sha)
        if checkpoint["counters"] != before or not np.array_equal(pending, actions[3:6]):
            raise ValueError("mid-H6 queue or already charged work changed")
        for action in np.concatenate((pending, actions[6:])):
            observed.append(step(env, history, action))
    finally:
        env.close()
    if observed != reference:
        raise ValueError("file-backed continuation differs from uninterrupted reference")
    return {
        "status": "ORIGINAL_SO100_FIXED_CONTROL_NATIVE_RESTORE_PASS",
        "identity": contract["identity"],
        "environment": {"mujoco": mujoco.__version__, "gymnasium": gymnasium.__version__,
                        "python": sys.version.split()[0]},
        "counts": counts,
        "active_seconds": time.monotonic() - started,
        "cut": {"step": 6, "sha256": cut_sha},
        "reopen": {"step": 9, "sha256": mid_sha, "pending_actions": 3, "prior_counts": before},
        "matched_branch_controls": len(reference),
        "snapshot_bytes": cut_path.stat().st_size + mid_path.stat().st_size,
        "output_budget_bytes": contract["max_retained_bytes"],
        "trace": reference,
        "policy_rng_qualified": False,
        "external_stop_request_qualified": False,
        "native_B01_qualified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve(strict=True)
    contract = json.loads(args.contract.read_bytes())
    output = args.output.resolve()
    if not output.is_relative_to(project / ".runtime" / "ab_b_local_20261110"):
        raise ValueError("engineering evidence must stay in the B runtime")
    if contract["stage"] != "B01_FIXED_ACTION_ENGINEERING" or contract["execution_enabled"] is not True:
        raise ValueError("requires an admitted engineering contract")
    output.mkdir(exist_ok=False)
    result = run(project, output, contract)
    payload = (json.dumps(result, indent=2) + "\n").encode()
    if result["snapshot_bytes"] + len(payload) > contract["max_retained_bytes"]:
        raise RuntimeError("result would exceed remaining artifact budget")
    with (output / "RESULT.json").open("xb") as fh:
        fh.write(payload)
    print(json.dumps({k: v for k, v in result.items() if k != "trace"}, indent=2))


if __name__ == "__main__":
    main()
