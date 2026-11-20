"""Fixed-action replay core supplied with an explicitly owned environment.

No backend constructor, reset, policy, search, file writer or launch entry here.
The future worker must own authorization, resource ledger, safe checkpoint and
native restore. This core keeps the visual/H6 timeline and verifies every step
against the bound successful reference.
"""
from __future__ import annotations
import copy
import numpy as np

from .qualification import frame_hash

JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")


class ReplayMismatch(ValueError):
    pass


def observation(frame):
    """Use the same explicit float32 joint encoding as query_data."""
    out = {}
    for name in ("cam_top", "cam_side"):
        value = np.asarray(frame[name])
        if value.dtype != np.uint8 or value.shape != (224, 224, 3):
            raise ReplayMismatch("invalid actual camera: " + name)
        out[name] = value.copy()
    joints = np.asarray([frame[name] for name in JOINTS], np.float32)
    if not np.isfinite(joints).all():
        raise ReplayMismatch("invalid actual joint observation")
    out["joint_state"] = joints
    return out


def new_capture(case, previous, current, integration, mocap):
    return dict(case_key=case["key"], cut_step=case["cut_step"], cursor=0,
                observations=[observation(previous), observation(current)],
                integration=[np.asarray(integration).copy()],
                mocap_xy=[np.asarray(mocap).copy()], actions=[], truth=[])


def materialize(capture, source_digest):
    obs = capture["observations"]
    cut, n = capture["cut_step"], capture["cursor"]
    data = {name: np.stack([o[name] for o in obs]) for name in ("cam_top", "cam_side", "joint_state")}
    data.update(action_xy=np.asarray(capture["actions"], np.float32).reshape(-1, 2),
                integration=np.asarray(capture["integration"]),
                mocap_xy=np.asarray(capture["mocap_xy"]),
                observation_steps=np.arange(cut - 1, cut + n + 1, dtype=np.int64),
                action_steps=np.arange(cut, cut + n, dtype=np.int64))
    receipt = dict(case_key=capture["case_key"], cut_step=cut, source_contract_digest=source_digest,
                   joint_encoding="query_data_float32",
                   previous_frame_source="bound_source_cut_previous_observation",
                   camera_hashes={name: [frame_hash(o[name]) for o in obs] for name in ("cam_top", "cam_side")})
    return receipt, data


def advance_chunk(env, capture, reference, *, integration, truth, reserve, commit,
                  parity_atol, truth_atol):
    """Replay at most six controls, charging before each physical step.

    commit receives a complete copy after at most six controls. A pause request
    is handled by the worker before the next chunk. Exceptions stop immediately;
    partial admitted work remains charged and is never silently retried.
    """
    actions = reference["action_xy"]
    cursor, cut = capture["cursor"], capture["cut_step"]
    if (env.current_step != cut + cursor or not 0 <= cursor <= len(actions)
        or len(capture["actions"]) != cursor or len(capture["observations"]) != cursor + 2
        or len(capture["integration"]) != cursor + 1):
        raise ReplayMismatch("capture/env/cursor identity mismatch")
    if actions.dtype != np.float32 or actions.ndim != 2 or actions.shape[1] != 2:
        raise ReplayMismatch("frozen finite float32 action sequence required")
    if not np.isfinite(actions).all():
        raise ReplayMismatch("nonfinite frozen sequence")
    if not np.allclose(integration(), reference["integration"][cursor], atol=parity_atol, rtol=0):
        raise ReplayMismatch("entry native does not match reference at cursor")
    take = min(6, len(actions) - cursor)
    for lane in range(cursor, cursor + take):
        action = actions[lane].copy()
        reserve()  # Include failed or interrupted attempts, before any mutation.
        frame, _, terminated, truncated, _ = env.step(action)
        native, physical = np.asarray(integration()).copy(), truth()
        if env.current_step != cut + lane + 1:
            raise ReplayMismatch("environment step differs")
        if not np.allclose(native, reference["integration"][lane + 1], atol=parity_atol, rtol=0):
            raise ReplayMismatch("replayed native transition differs")
        for name in ("block_xy", "target_xy", "joint_state", "dxy", "yaw_error_deg", "mocap_xy"):
            if not np.allclose(physical[name], reference[name][lane + 1], atol=truth_atol, rtol=0):
                raise ReplayMismatch("replayed physical truth differs: " + name)
        if not np.array_equal(np.asarray(physical["mocap_xy"]).astype(np.float32), action):
            raise ReplayMismatch("actual target differs from frozen command")
        hit = bool(physical["dxy"] <= .015 and physical["yaw_error_deg"] <= 5)
        if bool(terminated) != hit or bool(truncated):
            raise ReplayMismatch("termination differs from original successful trace")
        if hit != (lane == len(actions) - 1):
            raise ReplayMismatch("first success differs from bound reference")
        capture["observations"].append(observation(frame))
        capture["actions"].append(action)
        capture["integration"].append(native)
        capture["mocap_xy"].append(np.asarray(physical["mocap_xy"]).copy())
        capture["truth"].append({k: np.asarray(v).copy() for k, v in physical.items()})
        capture["cursor"] += 1
    commit(copy.deepcopy(capture))
    return capture["cursor"] == len(actions)
