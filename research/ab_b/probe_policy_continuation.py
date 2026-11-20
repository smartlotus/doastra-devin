"""Rehearse a real FTE6 closed-loop continuation on an engineering cut."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .native_policy import FTE6
from .native_state import capture, integration, load, restore, save
from .probe_native_so100 import guard_assets
from .serving import executed_absolute_xy, prepare_history


def run(root, contract, output):
    import torch
    import mujoco

    started = time.monotonic()
    torch.set_num_threads(2)
    guard_assets(root, contract)
    sys.path.insert(0, str(root / contract["wrapper_dir"]))
    from env_gym_ee import PushT

    if mujoco.__version__ != contract["mujoco_version"]:
        raise ValueError("native codec version differs")
    budget = dict(controls=0, physics_steps=0, fte_queries=0, restores=0, teacher_queries=0)
    cutoff = datetime.fromisoformat(contract["wall_deadline_utc"])

    def guard():
        if any(p.exists() for p in (root / "STOP", output / "STOP")):
            raise RuntimeError("scoped or project STOP")
        if time.monotonic() - started > contract["max_active_seconds"] or datetime.now(timezone.utc) > cutoff:
            raise RuntimeError("wall-clock budget reached")
        if shutil.disk_usage(output).free < contract["min_free_bytes"]:
            raise RuntimeError("engineering space reserve reached")

    def record(stage):
        with (output / "PROGRESS.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps({"stage": stage, **budget}, allow_nan=False) + "\n")

    guard()
    bundle = root / "data/standalone_fte_20261017"
    model = FTE6(bundle, bundle, contract["fte_bundle"], contract["fte_bundle"], contract["fte_seed"], "cpu")
    lo, hi = contract["absolute_xy_bounds_m"]
    original = load(root / contract["cut_file"], contract["cut_sha256"])
    empty = np.empty((0, 2), dtype=np.float32)

    def restore_counted(env, packet, identity):
        guard()
        budget["restores"] += 1
        record("restore_reserved")
        return restore(env, mujoco, packet, binding=identity)

    def advance(env, window, pending, count):
        output_rows = []
        for _ in range(count):
            guard()
            raw_id = None
            if not len(pending):
                if budget["fte_queries"] >= contract["max_fte_queries"]:
                    raise RuntimeError("FTE query cap")
                budget["fte_queries"] += 1
                record("FTE_query_reserved")
                block = model.chunk(window)
                pending = executed_absolute_xy("fte6", block, lower_m=lo, upper_m=hi)
                raw_id = sha256(block.tobytes()).hexdigest()
            if budget["controls"] >= contract["max_controls"]:
                raise RuntimeError("control cap")
            action, pending = pending[0], pending[1:]
            budget["controls"] += 1
            budget["physics_steps"] += 50
            record("control_reserved")
            new, _, term, trunc, info = env.step(action)
            if not np.array_equal(action, env.data.mocap_pos[env.mocap_id, :2].astype(np.float32)):
                raise ValueError("FTE output differs from mocap action")
            window, identity = prepare_history(window[-1], new, previous_step=env.current_step - 1,
                                               current_step=env.current_step)
            output_rows.append(dict(step=env.current_step, raw_chunk_sha256=raw_id,
                                    served_xy=action.tolist(), input_sha256=identity,
                                    native_sha256=sha256(integration(env, mujoco).tobytes()).hexdigest(),
                                    dxy_m=info["dxy"], yaw_deg=info["dyaw"], term=term, trunc=trunc))
            if term or trunc:
                pending = empty
                break
        return output_rows, window, pending

    env = PushT(root / contract["scene"], max_steps=1000)
    try:
        if env.model.opt.timestep != .002:
            raise ValueError("original SO100 physics timestep changed")
        window, pending, _ = restore_counted(env, original, contract["cut_identity"])
        expected, _, _ = advance(env, window, pending, 12)
        window, pending, _ = restore_counted(env, original, contract["cut_identity"])
        prefix, window, pending = advance(env, window, pending, 3)
        if len(prefix) != 3 or len(pending) != 3:
            raise RuntimeError("partial H6 queue fixture ended before the restart boundary")
        state = capture(env, mujoco, window, pending, binding=contract["identity"], query_rng=None, counters=budget.copy())
        before = budget.copy()
        path = output / "FTE_MID_H6.npz"
        checksum = save(path, state, max_bytes=contract["max_retained_bytes"] - 65536)
    finally:
        env.close()

    guard()
    env = PushT(root / contract["scene"], max_steps=1000)
    try:
        packet = load(path, checksum)
        window, pending, metadata = restore_counted(env, packet, contract["identity"])
        if metadata["counters"] != before:
            raise ValueError("cumulative checkpoint counters differ")
        suffix, _, _ = advance(env, window, pending, len(expected) - len(prefix))
    finally:
        env.close()
    if prefix + suffix != expected:
        raise ValueError("actual FTE6 continuation differs after native and pending queue restore")
    record("pair_complete")
    return dict(status="ORIGINAL_SO100_REAL_FTE6_CONTINUATION_PASS", identity=contract["identity"],
                fte_seed=contract["fte_seed"], device="cpu", matches=len(expected), counters=budget,
                cut_binding=contract["cut_identity"], pending_at_restart=3, checkpoint_sha256=checksum,
                checkpoint_bytes=path.stat().st_size, trace=expected,
                active_seconds=time.monotonic() - started, native_B01_qualified=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project-root", type=Path, required=True)
    cli.add_argument("--contract", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    root, output = args.project_root.resolve(strict=True), args.output.resolve()
    contract = json.loads(args.contract.read_bytes())
    if (not output.is_relative_to(root / ".runtime/ab_b_local_20261110")
            or contract["stage"] != "B01_FTE_CONTINUATION_ENGINEERING"
            or contract["execution_enabled"] is not True):
        cli.error("requires an admitted, isolated FTE6 engineering contract")
    output.mkdir(exist_ok=False)
    receipt = run(root, contract, output)
    payload = (json.dumps(receipt, indent=2) + "\n").encode()
    if len(payload) + sum(p.stat().st_size for p in output.iterdir()) > contract["max_retained_bytes"]:
        raise RuntimeError("engineering evidence over frozen output cap")
    with (output / "RESULT.json").open("xb") as stream:
        stream.write(payload)
    print(json.dumps({k: v for k, v in receipt.items() if k != "trace"}, indent=2))
