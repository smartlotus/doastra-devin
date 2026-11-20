"""Run one registered paired-policy episode with a bounded native operation ledger."""
from functools import partial
from hashlib import file_digest
import json
import os
import time

import numpy as np

from .native_state import integration
from .pilot_policies import deliver, intervention_step
from .qualification import array_sha, commit, physical_reset_sha
from .seal_roots_worker import physical_digest
from .serving import CAMERAS, executed_absolute_xy, prepare_history


def query(policy, history, ledger, label, *, alternative=False):
    ledger.reserve(label, fte_queries=1, native_policy_queries=1)
    try:
        chosen = policy.chunk(history)
    except ValueError as error:
        if not alternative or str(error) != "invalid physical FTE6 output":
            raise
        chosen = None
    ledger.finish()
    return chosen


def json_block(block):
    if block is None:
        return None
    return [[float(value) if np.isfinite(value) else None for value in lane] for lane in block]


def canonical_reset(env, spec):
    sign = env.sign_body
    if env.model.body_parentid[sign] != 0:
        raise ValueError("The sealed target pose is relative to world")
    fields = dict(qpos=env.data.qpos, target_body_position=env.model.body_pos[sign],
                  target_body_quaternion=env.model.body_quat[sign])
    scene = spec["so100_files"]["environment/model/human_env.xml"]["sha256"]
    return physical_digest(fields, env.t_qpos_adr, scene, np)


def episode(env, mj, pose_match, ledger, root, arm, model_seed, head, sibling, expected_image_sha=None):
    tag = f"{root['id']}_{model_seed}_{arm}"
    trace_path = ledger.output / (tag + "_TRACE.jsonl")
    planned = intervention_step(arm, root["reset_seed"])
    initial_budget = ledger.counts.copy()
    started = time.monotonic()
    step = 0
    status = "TECHNICAL_UNKNOWN"
    exposure = "NO_INTERVENTION" if planned is None else "NOT_REACHED"
    initial = None
    technical_error = None
    lower, upper = ledger.spec["action_bounds_m"]
    validate = partial(executed_absolute_xy, "fte6", lower_m=lower, upper_m=upper)
    with trace_path.open("x", encoding="utf-8") as trace:
        def record(row):
            trace.write(json.dumps(row, allow_nan=False) + "\n")
            trace.flush()

        try:
            ledger.reserve(tag + " reset", resets=1)
            frame, _ = env.reset(seed=root["reset_seed"])
            identity = physical_reset_sha(env)
            canonical = canonical_reset(env, ledger.spec)
            if identity != root["native_vector_sha256"] or canonical != root["physical_reset_sha256"]:
                raise ValueError("Native initial state differs from the independently sealed root")
            if any(np.std(frame[name]) < 5 for name in CAMERAS) or np.array_equal(frame["cam_top"], frame["cam_side"]):
                raise ValueError("Native initial cameras differ")
            history, initial = prepare_history(frame, frame, previous_step=0, current_step=0)
            if expected_image_sha is not None and initial != expected_image_sha:
                raise ValueError("Paired initial raw observations differ from the baseline")
            term, distance, yaw = pose_match(env.model, env.data, "T_sign_anchor", "T_block_anchor",
                                            pos_tol=.015, yaw_tol_deg=5.0)
            observed = initial
            record(dict(kind="reset", step=0, physical_root_sha256=identity, canonical_root_sha256=canonical,
                        observation_sha256=observed,
                        integration_sha256=array_sha(integration(env, mj)), dxy_m=float(distance),
                        yaw_deg=float(yaw), initially_successful=bool(term)))
            ledger.finish()
            if term:
                status = "SUCCESS"
            while not term and step < 1000:
                if step % 6 == 0:
                    incumbent = query(head, history, ledger, tag + " original proposal")
                    selected = incumbent
                    if step == planned:
                        proposal = query(sibling, history, ledger, tag + " sibling proposal", alternative=True)
                        selected, candidate, exposure = deliver(arm, incumbent, proposal, validate)
                        amplitudes = np.linalg.norm(selected.astype(np.float64) - incumbent.astype(np.float64), axis=1)
                        record(dict(kind="intervention", step=step, exposure=exposure, original_m=json_block(incumbent),
                                    sibling_m=json_block(proposal), proposed_m=json_block(candidate),
                                    delivered_displacement_m=amplitudes.tolist()))
                    record(dict(kind="query", step=step, selected_m=selected.tolist(),
                                selected_sha256=array_sha(selected), observation_sha256=observed))
                action = selected[step % 6]
                if not np.all((action >= lower) & (action <= upper)):
                    record(dict(kind="envelope_refusal", step=step+1, action=action.tolist()))
                    status = "ACTION_OUT_OF_ENVELOPE"
                    break
                ledger.reserve(tag + " control", controls=1, physics_steps=50)
                frame, _, term, trunc, values = env.step(action)
                step += 1
                if env.current_step != step or not np.array_equal(action, env.data.mocap_pos[env.mocap_id, :2].astype(np.float32)):
                    raise ValueError("Native delivered command or phase differs")
                distance, yaw = float(values["dxy"]), float(values["dyaw"])
                if bool(term) != (distance <= .015 and abs(yaw) <= 5.) or (bool(trunc) != (step == 1000)):
                    raise ValueError("Original joint pose predicate or horizon differs")
                history, observed = prepare_history(history[-1], frame, previous_step=step-1, current_step=step)
                record(dict(kind="control", step=step, action=action.tolist(), dxy_m=distance, yaw_deg=yaw,
                            success=bool(term), truncated=bool(trunc), observation_sha256=observed,
                            integration_sha256=array_sha(integration(env, mj))))
                ledger.finish()
                if term or trunc:
                    status = "SUCCESS" if term else "TIMEOUT"
                    break
        except Exception as error:
            status = "TECHNICAL_UNKNOWN"
            technical_error = type(error).__name__
            record(dict(kind="technical", step=step, type=technical_error, pending=ledger.pending))
        record(dict(kind="terminal", step=step, status=status))
        os.fsync(trace.fileno())
    with trace_path.open("rb") as trace:
        digest = file_digest(trace, "sha256").hexdigest()
    result = dict(root=root["id"], seed=model_seed, arm=arm, status=status, controls=step,
                  assigned_step=planned, exposure=exposure, initial_observation_sha256=initial,
                  technical_error=technical_error, pending=ledger.pending,
                  charges={key: ledger.counts[key]-initial_budget[key] for key in initial_budget},
                  seconds=time.monotonic()-started, trace=dict(bytes=trace_path.stat().st_size, sha256=digest))
    commit(ledger.output / (tag + "_RESULT.json"), result)
    return result
