"""Pure saved-array gate for synchronized Student636 visual demonstrations.

This module never creates a model, simulator, renderer, reset or run. It only
checks a saved case receipt and NPZ against the visual H6 input contract.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np


HEX64 = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_CAMERA_SHAPE = (224, 224, 3)
EXPECTED_JOINT_DIM = 5
HORIZON = 6


def _hash_bytes(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _failure(checks: dict[str, bool], reason: str) -> dict:
    return {"status": "FAIL", "checks": checks, "reasons": [reason]}


def validate_saved_case(receipt: dict, arrays: dict[str, np.ndarray], *, action_low, action_high) -> dict:
    """Return a structured qualification result without mutating inputs.

    A legal case stores one observation for each endpoint (n+1) and n executed
    actions. H6 windows use two consecutive observations and six future actions.
    """
    checks: dict[str, bool] = {}
    reasons: list[str] = []
    required = ("cam_top", "cam_side", "joint_state", "action_xy", "integration")
    for name in required:
        checks[f"{name}_present"] = name in arrays
        if name not in arrays:
            reasons.append(f"missing:{name}")
    actions = arrays.get("action_xy")
    if actions is None:
        return {"status": "FAIL_MISSING_VISUAL_INPUT", "checks": checks, "reasons": reasons}
    n = int(actions.shape[0]) if actions.ndim >= 1 else 0
    checks["action_shape"] = actions.ndim == 2 and actions.shape[1:] == (2,)
    checks["action_dtype_float32"] = actions.dtype == np.float32
    checks["action_finite"] = bool(np.isfinite(actions).all())
    low = np.asarray(action_low, dtype=np.float64)
    high = np.asarray(action_high, dtype=np.float64)
    checks["action_within_registered_box"] = bool(
        checks["action_shape"]
        and np.all(actions.astype(np.float64) >= low - 1e-7)
        and np.all(actions.astype(np.float64) <= high + 1e-7)
    )
    for name in ("cam_top", "cam_side"):
        value = arrays.get(name)
        checks[f"{name}_shape"] = value is not None and value.shape == (n + 1, *EXPECTED_CAMERA_SHAPE)
        checks[f"{name}_dtype_uint8"] = value is not None and value.dtype == np.uint8
        checks[f"{name}_finite"] = value is not None and bool(np.isfinite(value).all())
        if not checks[f"{name}_shape"]:
            reasons.append(f"{name}:expected(n+1,224,224,3)")
        if not checks[f"{name}_dtype_uint8"]:
            reasons.append(f"{name}:expected:uint8")
    joints = arrays.get("joint_state")
    checks["joint_shape"] = joints is not None and joints.shape == (n + 1, EXPECTED_JOINT_DIM)
    checks["joint_dtype_float32"] = joints is not None and joints.dtype == np.float32
    checks["joint_finite"] = joints is not None and bool(np.isfinite(joints).all())
    if not checks["joint_shape"]:
        reasons.append("joint_state:expected(n+1,5)")
    if not checks["joint_dtype_float32"]:
        reasons.append("joint_state:expected:float32")
    integration = arrays.get("integration")
    checks["integration_shape"] = integration is not None and integration.shape == (n + 1, 130)
    checks["integration_finite"] = integration is not None and bool(np.isfinite(integration).all())
    checks["mocap_action_alignment"] = (
        "mocap_xy" in arrays and arrays["mocap_xy"].shape == (n + 1, 2)
        and arrays["mocap_xy"].dtype == np.float32
        and np.array_equal(arrays["mocap_xy"][1:], actions)
    )
    hashes = receipt.get("camera_hashes")
    checks["camera_hash_receipts"] = (
        isinstance(hashes, dict)
        and len(hashes.get("cam_top", [])) == n + 1
        and len(hashes.get("cam_side", [])) == n + 1
        and all(HEX64.fullmatch(str(v)) for v in hashes["cam_top"] + hashes["cam_side"])
        and checks.get("cam_top_present", False)
        and checks.get("cam_side_present", False)
        and all(h == _hash_bytes(arrays["cam_top"][i]) for i, h in enumerate(hashes["cam_top"]))
        and all(h == _hash_bytes(arrays["cam_side"][i]) for i, h in enumerate(hashes["cam_side"]))
    )
    checks["h6_windows_available"] = n >= HORIZON
    if not checks["camera_hash_receipts"]:
        reasons.append("camera_hash_receipts:missing_or_mismatch")
    if not checks["mocap_action_alignment"]:
        reasons.append("mocap_xy:missing_or_not_executed_action")
    if not checks["integration_shape"]:
        reasons.append("integration:expected(n+1,130)")
    passed = all(checks.values())
    status = "PASS_DEMONSTRATION_QUALIFICATION" if passed else "FAIL_STUDENT_TRAINING_QUALIFICATION"
    return {
        "status": status,
        "case_key": receipt.get("case_key"),
        "controls": n,
        "h6_windows": max(0, n - HORIZON + 1),
        "checks": checks,
        "reasons": sorted(set(reasons)),
    }


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
