"""Check one real non-reset PushT observation transition for A02 alignment."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "reports/ab_a/A02"
RESET_SEED = 46005
ACTION = (0.25, 0.0)


def _sha_frame(frame) -> str:
    digest = hashlib.sha256()
    for name in ("cam_top", "cam_side"):
        digest.update(frame[name].tobytes(order="C"))
    for name in ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"):
        digest.update(float(frame[name]).hex().encode("ascii"))
    return digest.hexdigest()


def run(record: dict) -> None:
    os.environ["MUJOCO_GL"] = "glfw"
    sys.path.insert(0, str(ROOT))
    from research.ab_a.proposals import ObservationWindow, PolicyFrame
    from research.ab_a.runtime_probe import prepare_local_imports, read_json, verify_file

    source = read_json(OUTPUT / "LOCAL_PUSHT_INPUTS.json")
    for row in source["files"]:
        verify_file(ROOT / row["local_path"], row["sha256"])
    scene_row = next(row for row in source["files"] if row["path"].endswith("/human_env.xml"))
    record.update(scene_sha256=scene_row["sha256"], source_files_verified=len(source["files"]))
    prepare_local_imports()
    sys.path.insert(0, str(ROOT / "src"))

    import numpy as np
    from env_gym_ee import PushT

    env = PushT(ROOT / scene_row["local_path"])
    try:
        reset_observation, _ = env.reset(seed=RESET_SEED)
        record["resets"] = 1
        reset_frame = PolicyFrame.capture(0, reset_observation)
        next_observation, _, terminated, truncated, info = env.step(np.asarray(ACTION, dtype=np.float32))
        record["native_controls"] = 1
        next_frame = PolicyFrame.capture(1, next_observation)
        window = ObservationWindow(reset_frame, next_frame)
        if window.current.control != env.current_step:
            raise ValueError("Policy control and native control diverged")
        if window.previous.control != window.current.control - 1:
            raise ValueError("Non-reset observation window is not adjacent")
        record.update(
            reset_frame_sha256=_sha_frame(reset_observation),
            next_frame_sha256=_sha_frame(next_observation),
            observation_window_sha256=window.observation_sha256,
            current_control=env.current_step,
            action=list(ACTION),
            terminated=bool(terminated),
            truncated=bool(truncated),
            success=bool(info.get("success", False)),
            dxy=float(info["dxy"]),
            dyaw=float(info["dyaw"]),
        )
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT) or output.exists():
        parser.error("Output must be a new file under reports/ab_a/A02")
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        parser.error("Use python -I -B")
    record = {
        "schema": "ab-a-a02-native-continuation-probe-v1",
        "observed_at": datetime.now().astimezone().isoformat(),
        "scope": "ENGINEERING_ONLY_NON_RESET_ONE_CONTROL_NO_MODEL",
        "reset_seed": RESET_SEED,
        "model_constructions": 0,
        "model_queries": 0,
        "native_controls": 0,
        "resets": 0,
        "optimizer_steps": 0,
        "action_units": "absolute_xy",
    }
    try:
        run(record)
        record["status"] = "NATIVE_NON_RESET_ALIGNMENT_PASS"
    except Exception as error:
        record.update(status="NATIVE_NON_RESET_ALIGNMENT_FAILED", error=str(error), traceback=traceback.format_exc())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(record["status"])
    return 0 if record["status"] == "NATIVE_NON_RESET_ALIGNMENT_PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
