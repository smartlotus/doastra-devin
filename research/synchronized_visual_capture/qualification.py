"""Offline recovery-window schema checks, without simulation or dataset admission."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def frame_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_saved_case(receipt, arrays, *, action_low, action_high):
    """Check synchronized windows, not stable-success demonstration quality.

    action i is applied at absolute cut+i. Its input is observations i:i+2
    indexed cut+i-1, cut+i. Keep the genuine pre-cut frame: n actions require
    n+2 observations and n+1 native endpoints.
    """
    checks = {}
    def shape(name, expected, dtype=None):
        value = arrays.get(name)
        ok = isinstance(value, np.ndarray) and value.shape == expected
        checks[name + "_shape"] = ok
        if dtype is not None:
            checks[name + "_dtype"] = ok and value.dtype == dtype
        checks[name + "_finite"] = bool(ok and np.issubdtype(value.dtype, np.number)
                                            and np.isfinite(value).all())
        return bool(ok and (dtype is None or value.dtype == dtype)
                    and checks[name + "_finite"])

    actions = arrays.get("action_xy")
    valid_actions = (isinstance(actions, np.ndarray) and actions.ndim == 2
                     and actions.shape[1:] == (2,))
    n = len(actions) if valid_actions else 0
    actions_ok = shape("action_xy", (n, 2), np.dtype("float32"))
    low, high = np.asarray(action_low), np.asarray(action_high)
    bounds_ok = (low.shape == high.shape == (2,) and np.isfinite(low).all()
                 and np.isfinite(high).all() and np.all(low < high))
    checks["action_bounds"] = bool(bounds_ok and actions_ok
                                   and np.all(actions >= low - 1e-7)
                                   and np.all(actions <= high + 1e-7))
    camera_ok = {}
    for name in ("cam_top", "cam_side"):
        camera_ok[name] = shape(name, (n + 2, 224, 224, 3), np.dtype("uint8"))
    shape("joint_state", (n + 2, 5), np.dtype("float32"))
    native_ok = shape("integration", (n + 1, 130))
    mocap_ok = shape("mocap_xy", (n + 1, 2))
    # Physical truth may be float64; the environment applies float32 commands.
    checks["mocap_action_alignment"] = bool(
        actions_ok and mocap_ok
        and np.array_equal(arrays["mocap_xy"][1:].astype(np.float32), actions))
    cut = receipt.get("cut_step")
    cut_ok = type(cut) is int and 1 <= cut <= 1000 - n
    checks["absolute_horizon"] = bool(cut_ok and n >= 6)
    for name, count, offset in (("observation_steps", n + 2, -1), ("action_steps", n, 0)):
        value = arrays.get(name)
        checks[name] = bool(cut_ok and isinstance(value, np.ndarray)
                            and np.issubdtype(value.dtype, np.integer)
                            and np.array_equal(value, np.arange(cut + offset, cut + offset + count)))
    hashes = receipt.get("camera_hashes")
    for name in ("cam_top", "cam_side"):
        values = hashes.get(name) if isinstance(hashes, dict) else None
        checks[name + "_hashes"] = bool(
            camera_ok[name] and isinstance(values, list) and len(values) == n + 2
            and all(h == frame_hash(arrays[name][i]) for i, h in enumerate(values)))
    checks["source_contract_present"] = bool(
        isinstance(receipt.get("source_contract_digest"), str)
        and len(receipt["source_contract_digest"]) == 64)
    checks["joint_encoding_rule"] = receipt.get("joint_encoding") == "query_data_float32"
    checks["genuine_previous_frame"] = (
        receipt.get("previous_frame_source") == "bound_source_cut_previous_observation")
    failed = [name for name, ok in checks.items() if not ok]
    window_ok = not failed
    return dict(
        status="PASS_SYNCHRONIZED_RECOVERY_WINDOWS" if window_ok else "FAIL_SYNCHRONIZED_RECOVERY_WINDOWS",
        case_key=receipt.get("case_key"), controls=n,
        candidate_h6_windows=max(0, n - 5), checks=checks, reasons=failed,
        observation_schema_qualified=window_ok,
        dataset_admitted=False,
        scope="Window schema/hash checks only. Requires source-bound replay, camera health and "
              "stable-success quality checks before dataset admission; frame hashes alone do not "
              "prove genuine acquisition or physics parity.",
    )


def h6_windows(arrays):
    """Yield legal raw input windows; do not encode or normalize labels here."""
    n = len(arrays["action_xy"])
    for i in range(max(0, n - 5)):
        yield dict(
            cam_top=arrays["cam_top"][i:i + 2].copy(),
            cam_side=arrays["cam_side"][i:i + 2].copy(),
            joint_state=arrays["joint_state"][i:i + 2].copy(),
            executed_h6=arrays["action_xy"][i:i + 6].copy(),
            absolute_step=int(arrays["action_steps"][i]),
        )
