"""Check the existing PushT native codec at one training-source reset."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "reports/ab_a/A02"
TRAIN_SPLIT = ROOT / "runs/fte_bridge_20261007/FTE_SPLIT.json"
TRAIN_SPLIT_SHA = "07d4456aeab24700d4ab1ec0dd8373d6cf88df5083db9272d538ab88491f065b"
RESET_SEED = 46005


def check_restore(record):
    os.environ["MUJOCO_GL"] = "glfw"
    sys.path.insert(0, str(ROOT))
    from research.ab_a.runtime_probe import prepare_local_imports, read_json, verify_file

    source = read_json(OUTPUT / "LOCAL_PUSHT_INPUTS.json")
    members = source["files"]
    for row in members:
        verify_file(ROOT / row["local_path"], row["sha256"])
    verify_file(TRAIN_SPLIT, TRAIN_SPLIT_SHA)
    if not any(
        row["reset_seed"] == RESET_SEED and row["condition"] == "home"
        for row in read_json(TRAIN_SPLIT)["train"]
    ):
        raise ValueError("Reset fixture is outside the pinned train split")
    scene, = (row for row in members if row["path"].endswith("/human_env.xml"))
    record.update(scene_sha256=scene["sha256"], source_files_verified=len(members))
    prepare_local_imports()
    sys.path.insert(0, str(ROOT / "src"))

    import mujoco
    import numpy as np
    from env_gym_ee import PushT
    from research.ab_a.bank import PlanBank
    from research.ab_a.fork_state import ForkState, capture_cut, restore_cut
    from research.ab_a.ledger import CounterLedger
    from research.ab_a.proposals import ObservationWindow, PolicyFrame
    from research.privileged_native_cut.native import capture, fingerprint, restore

    def charge():
        record["native_restore_attempts"] += 1

    env = PushT(ROOT / scene["local_path"])
    try:
        backend = SimpleNamespace(env=env, mj=mujoco)
        record["resets"] += 1
        obs, _ = env.reset(seed=RESET_SEED)
        frame = PolicyFrame.capture(0, obs)
        state = ForkState(
            ObservationWindow(frame, frame), PlanBank(), None, CounterLedger(),
            np.random.default_rng(7), np.random.default_rng(8),
        )
        cut = capture_cut(backend, state, capture_native=capture)
        expected = fingerprint(backend, [obs, obs])
        record["cut_observation_sha256"] = cut.observation_sha256
        record["cut_native_fingerprint"] = expected

        for _ in range(2):
            env.data.mocap_pos[env.mocap_id, 0] += 0.001
            env.model.body_pos[env.sign_body, 0] += 0.001
            env.np_random.random()
            if fingerprint(backend, [env._obs, env._obs]) == expected:
                raise ValueError("The reset mutation did not change the native fingerprint")
            restored = restore_cut(backend, cut, restore_native=restore, charge_restore=charge)
            actual = fingerprint(backend, [restored.window.previous.model_observation(), env._obs])
            if actual != expected:
                raise ValueError("Restored native fingerprint differs")
            record["native_restore_matches"] += 1
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT) or output.exists():
        parser.error("Output must be a new file under reports/ab_a/A02")
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        parser.error("Use python -I -B")
    record = {
        "schema": "ab-a-a02-reset-restore-probe-v1",
        "observed_at": datetime.now().astimezone().isoformat(),
        "scope": "ENGINEERING_ONLY_RESET_NO_CONTROLS",
        "train_split_sha256": TRAIN_SPLIT_SHA,
        "reset_seed": RESET_SEED,
        "model_constructions": 0,
        "model_queries": 0,
        "native_controls": 0,
        "resets": 0,
        "native_restore_attempts": 0,
        "native_restore_matches": 0,
    }
    try:
        check_restore(record)
        record["status"] = "RESET_RESTORE_PARITY_PASS"
    except Exception as error:
        record.update(status="RESET_RESTORE_PROBE_FAILED", error=str(error), traceback=traceback.format_exc())
    with output.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(record["status"])
    return 0 if record["status"] == "RESET_RESTORE_PARITY_PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
