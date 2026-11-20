"""Q1 teacher-state qualification: replay known prefix and teacher-only six-control positive control.

This module intentionally has no policy/model calls and never executes student arms.
The real run requires a frozen contract and the explicit Q1 confirmation token.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from research.skill_recovery import common
from research.teacher_state_effect import branch

ROOT = common.ROOT
PLAN = ROOT / "plans/20261014_teacher_state_effect"
REPORT = ROOT / "reports/teacher_state_effect_20261014"
RUN_DEFAULT = ROOT / "runs/teacher_state_effect_20261014"
CONTRACT = PLAN / "CONTRACT_R6.json"
INPUTS = PLAN / "SAVED_INPUTS.npz"
INPUT_PROOF = REPORT / "INPUT_PREPARATION.json"
CAP_HOURS = 0.25
CUT = 636
TEACHER_END = 642
RESET_SEED = 20300005
TOLERANCES = {
    "block_xy": 1e-6,
    "target_xy": 1e-6,
    "ee_xy": 1e-6,
    "joint_state": 1e-6,
    "dxy": 1e-7,
    "yaw_error_deg": 1e-5,
    "signed_yaw_error_deg": 1e-5,
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def truth(backend, observation):
    value = backend.truth(observation)
    angle = (float(value["block_yaw"]) - float(value["target_yaw"]) + np.pi) % (2 * np.pi) - np.pi
    return {**value, "signed_yaw_error_deg": float(np.degrees(angle))}


def assert_close(label, actual, expected, tolerance):
    a = np.asarray(actual)
    e = np.asarray(expected)
    if a.shape != e.shape:
        raise ValueError(f"{label} shape mismatch: {a.shape} != {e.shape}")
    if not np.allclose(a, e, rtol=0.0, atol=tolerance, equal_nan=False):
        delta = float(np.max(np.abs(a.astype(np.float64) - e.astype(np.float64))))
        raise ValueError(f"{label} tolerance failure: max_abs={delta} tolerance={tolerance}")


def load_contract(run):
    if not CONTRACT.is_file():
        raise SystemExit(f"missing frozen Q1 contract: {CONTRACT}")
    contract = read_json(CONTRACT)
    if contract.get("status") != "FROZEN_Q1_TEACHER_ONLY":
        raise SystemExit("Q1 contract is not frozen for teacher-only qualification")
    if contract.get("launch_authorized") is not True:
        raise SystemExit("Q1 contract launch_authorized is false")
    if contract.get("student_arms_enabled") is not False:
        raise SystemExit("student arms must remain disabled for Q1")
    if contract.get("case", {}).get("reset_seed") != RESET_SEED:
        raise SystemExit("unexpected Q1 reset identity")
    if int(contract.get("case", {}).get("cut_step", -1)) != 600:
        raise SystemExit("unexpected Q1 cut identity")
    sources = contract.get("source_hashes", {})
    for relative, expected in sources.items():
        actual = sha256_file(ROOT / relative)
        if actual != expected:
            raise SystemExit(f"Q1 source drift: {relative}")
    return contract


def input_data():
    proof = read_json(INPUT_PROOF)
    if proof.get("status") != "PASS_SAVED_INPUTS_ONLY":
        raise SystemExit("saved input preparation is not PASS_SAVED_INPUTS_ONLY")
    with np.load(INPUTS, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    if arrays["prefix_action_xy"].shape != (CUT, 2):
        raise SystemExit("prefix action shape mismatch")
    if arrays["proposals_physical_xy"].shape != (5, 6, 2):
        raise SystemExit("proposal shape mismatch")
    return proof, arrays


def check_cut_physical(backend, q, observation):
    fields = {
        "qpos": "physical__qpos",
        "qvel": "physical__qvel",
        "ctrl": "physical__ctrl",
        "mocap_pos": "physical__mocap_pos",
        "mocap_quat": "physical__mocap_quat",
        "qacc_warmstart": "physical__qacc_warmstart",
    }
    for backend_name, q_name in fields.items():
        if not hasattr(backend.env.data, backend_name):
            raise ValueError(f"backend field missing at cut: {backend_name}")
        actual = np.asarray(getattr(backend.env.data, backend_name))
        expected = np.asarray(q[q_name])
        assert_close("cut_" + backend_name, actual, expected, 1e-6)
    assert_close("cut_time", np.asarray(backend.env.data.time), np.asarray(q["physical__time"]), 1e-7)
    if int(backend.env.current_step) != int(np.asarray(q["physical__wrapper_step"]).item()):
        raise ValueError("wrapper step mismatch at cut")
    model_target = np.asarray(backend.env.model.body_pos[backend.env.sign_body])
    assert_close("cut_target_body_position", model_target, np.asarray(q["physical__target_body_position"]), 1e-6)
    for key in ("cam_top", "cam_side", "joint_state"):
        if key == "joint_state" and key not in observation:
            actual = np.asarray([observation[name] for name in backend.env.act_names])
        else:
            actual = np.asarray(observation[key])
        expected = np.asarray(q[key])
        # The archive stores a two-frame query window; RealBackend exposes the
        # current frame as the post-step observation. Compare that frame only.
        if expected.ndim == actual.ndim + 1 and expected.shape[1:] == actual.shape:
            expected = expected[-1]
        tolerance = 0.0 if key.startswith("cam_") else TOLERANCES["joint_state"]
        assert_close("cut_" + key, actual, expected, tolerance)


def qualify(run):
    run = Path(run).resolve()
    run.relative_to(ROOT.resolve())
    if (run / "RESULT.json").exists():
        raise SystemExit("completed or attempted Q1 run retained; do not overwrite")
    contract = load_contract(run)
    proof, arrays = input_data()
    run.mkdir(parents=True, exist_ok=False)
    common.write_json(run / "MANIFEST.json", {
        "schema": "teacher-state-effect-q1-v1",
        "run": str(run.relative_to(ROOT)),
        "contract_sha256": sha256_file(CONTRACT),
        "input_preparation_sha256": sha256_file(INPUT_PROOF),
        "saved_inputs_sha256": sha256_file(INPUTS),
        "student_arms_enabled": False,
        "launch_authorized": True,
        "authorization_source": contract["authorization_source"],
    })
    from research.angular_supervision.runtime import Budget
    from research.prospective_pair.native import dedicated_backends
    with common.worker_session(run, stage="Q1 teacher state reconstruction and positive control", device="cuda:0"):
        budget = Budget(run, float(contract["budget"]["cap_hours"]))
        backend = None
        result = {
            "status": "RUNNING",
            "run": str(run.relative_to(ROOT)),
            "contract_sha256": sha256_file(CONTRACT),
            "new_training": 0,
            "new_teacher_queries": 0,
            "new_reset_ids": 0,
            "student_branches_executed": 0,
            "qualification": "Q1_TEACHER_ONLY",
        }
        try:
            with dedicated_backends() as gpu_receipts:
                from spatial.backend import RealBackend
                backend = RealBackend("cuda:0")
                backend.env.max_steps = 1000
                observation = backend.reset(common.condition_for_cell("home"), RESET_SEED)
                states = []
                # Replay the archived 600-step source prefix.
                for index, action in enumerate(arrays["prefix_action_xy"][:CUT]):
                    observation, _, terminated, truncated, _ = backend.env.step(np.asarray(action, dtype=np.float32))
                    if terminated or truncated:
                        raise ValueError(f"prefix terminated at control {index + 1}")
                    if (index + 1) % 6 == 0:
                        budget.tick()
                query_path = Path(proof["teacher_query_file"])
                with np.load(query_path, allow_pickle=False) as query:
                    q = {key: query[key].copy() for key in query.files}
                check_cut_physical(backend, q, observation)
                cut_truth = truth(backend, observation)
                expected = {key: arrays["expected_teacher__" + key][CUT] for key in (
                    "block_xy", "target_xy", "ee_xy", "joint_state", "dxy",
                    "yaw_error_deg", "signed_yaw_error_deg")}
                for key, tolerance in TOLERANCES.items():
                    assert_close("cut_truth_" + key, cut_truth[key], expected[key], tolerance)
                # Replay the archived teacher prefix from 600 to 636.
                for index, action in enumerate(arrays["prefix_action_xy"][CUT:CUT + 36]):
                    observation, _, terminated, truncated, _ = backend.env.step(np.asarray(action, dtype=np.float32))
                    if terminated or truncated:
                        raise ValueError(f"teacher prefix terminated at control {CUT - 36 + index + 1}")
                    budget.tick()
                post_prefix = truth(backend, observation)
                for key, tolerance in TOLERANCES.items():
                    expected_key = arrays["expected_teacher__" + key][CUT]
                    assert_close("state636_" + key, post_prefix[key], expected_key, tolerance)
                saved = branch.snapshot(backend)
                teacher_row, teacher_arrays = branch.execute_branch(
                    backend, saved, arrays["proposals_physical_xy"][0], budget.tick)
                expected_slice = slice(CUT, TEACHER_END + 1)
                for key, tolerance in TOLERANCES.items():
                    if key not in teacher_arrays:
                        raise ValueError("teacher branch missing " + key)
                    assert_close(
                        "teacher_replay_" + key,
                        teacher_arrays[key],
                        arrays["expected_teacher__" + key][expected_slice],
                        tolerance,
                    )
                result.update({
                    "status": "PASS_Q1_TEACHER_REPLAY",
                    "gpu_receipts": gpu_receipts,
                    "teacher_row": teacher_row,
                    "teacher_controls": int(teacher_row["controls"]),
                    "prefix_controls": CUT,
                    "teacher_prefix_controls": 36,
                    "teacher_trace_arrays": {
                        key: f"teacher__{key}" for key in teacher_arrays if key in (
                            "integration", "action_xy", "block_xy", "target_xy", "ee_xy",
                            "dxy", "yaw_error_deg", "signed_yaw_error_deg", "mocap_xy")}
                })
                common.atomic_npz(run / "TEACHER_Q1_TRACE.npz",
                    **{f"teacher__{key}": value for key, value in teacher_arrays.items()},
                    cut_expected_block_xy=arrays["expected_teacher__block_xy"][CUT:TEACHER_END + 1],
                    cut_expected_ee_xy=arrays["expected_teacher__ee_xy"][CUT:TEACHER_END + 1])
                common.write_json(run / "RESULT.json", result)
                common.write_json(run / "PIPELINE_STATE.json", {
                    "status": "COMPLETE",
                    "phase": "Q1_TEACHER_POSITIVE_CONTROL",
                    "student_branches_executed": 0,
                    "new_simulations": 1,
                    "new_reset_ids": 0,
                    "teacher_replay": "PASS",
                })
        except BaseException as exc:
            result.update({"status": "FAILED_Q1_TECHNICAL", "error": str(exc)})
            if not (run / "RESULT.json").exists():
                common.write_json(run / "RESULT.json", result)
            common.write_json(run / "PIPELINE_STATE.json", {
                "status": "FAILED",
                "phase": "Q1_TEACHER_POSITIVE_CONTROL",
                "student_branches_executed": 0,
                "error": str(exc),
            })
            raise
        finally:
            if backend is not None:
                from research.perception_lifecycle.probe import bound_release
                bound_release(backend)


def status(run):
    path = Path(run)
    for file in ("PIPELINE_STATE.json", "RESULT.json", "heartbeat.json"):
        target = path / file
        if target.exists():
            print(target.read_text(encoding="utf-8"))
    if not any((path / file).exists() for file in ("PIPELINE_STATE.json", "RESULT.json", "heartbeat.json")):
        print("Q1 run not started")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("launch", "status"))
    parser.add_argument("--run", default=str(RUN_DEFAULT))
    parser.add_argument("--confirm", default="")
    args = parser.parse_args()
    if args.action == "status":
        status(args.run)
        return
    if args.confirm != "Q1_TEACHER_STATE_20261014":
        raise SystemExit("explicit Q1 confirmation token required")
    qualify(args.run)


if __name__ == "__main__":
    main()

