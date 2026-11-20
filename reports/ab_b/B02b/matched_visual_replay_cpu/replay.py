"""Action-only observation readout of two previously opened formal002 trajectories."""
from __future__ import annotations

import gzip
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import tarfile
import time

import numpy as np

if __package__ == "ab_b":
    from .native_state import integration
    from .serving import prepare_history
else:
    from research.ab_b.native_state import integration
    from research.ab_b.serving import prepare_history


SOURCE_ID = "48bb66ce027bf1c167c5a168ca7b7e5a13a21fd60083eadc31d28f39957b21c3"
SOURCE_ARCHIVE_SHA = "ffced522573f95c057a157c0f3189bb5a41dd2f8523f74e31260f7775c552f96"
SOURCE_ARCHIVE_BYTES = 6_574_080
ENDPOINT = "parent-s1"
ROOTS = (("ncal-r06", 955113006, "SUCCESS", 81), ("ncal-r01", 955113001, "TIMEOUT", 1000))
BOUNDS = [[0.075, -0.17], [0.39, 0.17]]
CAP = 120
HORIZON = 1000
SUBSTEPS = 50
H6 = 6


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def _check_proof(raw, pin, name):
    _require(_proof(raw) == {k: pin[k] for k in ("bytes", "sha256")}, f"source bytes differ: {name}")


def _array_sha(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _physical_reset_sha(env):
    # Byte layout from the original qualification.physical_reset_sha.
    fields = ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat", "qacc_warmstart")
    values = {name: np.asarray(getattr(env.data, name)) for name in fields}
    values.update(time=np.asarray(env.data.time, dtype=np.float64),
                  target_body_position=env.model.body_pos[env.sign_body],
                  wrapper_step=np.asarray(env.current_step, dtype=np.int64))
    hasher = sha256()
    for key, value in sorted(values.items()):
        for field in (key, str(value.dtype), repr(value.shape)):
            hasher.update(field.encode())
        hasher.update(np.ascontiguousarray(value).tobytes())
    return hasher.hexdigest()


def _member_roster(raw, pin):
    _check_proof(raw, pin, "complete tar")
    pins = {member["path"]: member for member in pin["members"]}
    _require(len(pins) == len(pin["members"]), "duplicate member in frozen inventory")
    members = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        for member in archive:
            name = member.name
            _require(member.isfile() and PurePosixPath(name).name == name and "\\" not in name
                     and name in pins and name not in members, f"unexpected archive member: {name}")
            _require(member.size == pins[name]["bytes"], f"archive member size differs: {name}")
            with archive.extractfile(member) as stream:
                content = stream.read()
            _check_proof(content, pins[name], name)
            members[name] = content
    _require(members.keys() == pins.keys(), "incomplete archive member roster")
    return members


def _stream(members, name, compressed, raw_pin):
    _check_proof(members[name], compressed, name)
    raw = gzip.decompress(members[name])
    _check_proof(raw, raw_pin, f"{name} decoded")
    return [json.loads(line) for line in raw.splitlines()]


def _action(value, bounds):
    action = np.asarray(value, dtype=np.float32)
    _require(action.shape == (2,) and np.isfinite(action).all()
             and action.tolist() == value, "TRACE action is not exact finite float32 XY")
    lower, upper = bounds
    _require(np.all((action >= lower) & (action <= upper)), "TRACE action is outside the frozen envelope")
    return action


def _trajectory(members, source, planned, row, bounds):
    root_id = planned["root_id"]
    tag = f'{source["endpoint_id"]}__{root_id}'
    original_controls, original_status = planned["source_controls"], planned["source_status"]
    physical = planned["physical_root_sha256"]
    _require(row["root_id"] == tag and row["reset_seed"] == planned["reset_seed"]
             and row["status"] == original_status and row["controls"] == original_controls
             and row["physical_root_sha256"] == physical, f"source row differs: {root_id}")
    trace_name, observer_name = f"{tag}_fte6_TRACE.jsonl.gz", f"{tag}_PHYSICS.jsonl.gz"
    observer = row["observer"]
    _require(row["trace_file"] == trace_name and observer["file"] == observer_name,
             f"source trace naming differs: {root_id}")
    trace = _stream(members, trace_name, row["compressed_trace"],
                    dict(bytes=row["trace_bytes"], sha256=row["trace_sha256"]))
    physics = _stream(members, observer_name, observer["compressed"],
                      dict(bytes=observer["raw_bytes"], sha256=observer["raw_sha256"]))
    states = [event for event in trace if event["kind"] in ("reset", "control")]
    queries = [event for event in trace if event["kind"] == "query"]
    _require(len(trace) == len(states) + len(queries) + 1
             and trace[0] is states[0] and trace[-1] == dict(kind="terminal", status=original_status),
             f"source TRACE event inventory differs: {root_id}")
    _require(len(physics) == len(states) == original_controls + 1 and
             [query["step"] for query in queries] == list(range(0, original_controls, H6)) and
             len(queries) == row["queries"], f"source control/query inventory differs: {root_id}")
    _require(states[0]["physical_root_sha256"] == physical and states[0]["initially_successful"] is False,
             f"source reset differs: {root_id}")
    for step, (state, observed) in enumerate(zip(states, physics, strict=True)):
        kind = "control" if step else "reset"
        _require(state["kind"] == observed["kind"] == kind and state["step"] == observed["step"] == step
                 and observed["before_state_sha256"] == observed["after_state_sha256"] == state["integration_sha256"]
                 and math.isfinite(observed["time"]), f"source PHYSICS link differs: {root_id}/{step}")
        if step:
            _require(state["success"] is (step == original_controls and original_status == "SUCCESS")
                     and state["truncated"] is (step == HORIZON),
                     f"source terminal boundary differs: {root_id}/{step}")
    _require(all(query["observation_sha256"] == states[query["step"]]["observation_sha256"]
                 for query in queries), f"source query history boundary differs: {root_id}")
    end = min(original_controls, planned["max_controls"])
    actions = [_action(state["action"], bounds) for state in states[1:end + 1]]
    return states[:end + 1], physics[:end + 1], actions


def _inputs(spec, raw):
    source, planned = spec["source"], spec["roots"]
    _require(source["contract_id"] == SOURCE_ID and source["shard"] == 1
             and source["endpoint_id"] == ENDPOINT, "unexpected source contract, shard or endpoint")
    _require(source["archive"]["sha256"] == SOURCE_ARCHIVE_SHA
             and source["archive"]["bytes"] == SOURCE_ARCHIVE_BYTES, "unexpected source archive pin")
    _require([(r["root_id"], r["reset_seed"], r["source_status"], r["source_controls"]) for r in planned]
             == list(ROOTS) and all(r["max_controls"] == CAP for r in planned),
             "replay root order or control limits differ")
    _require(spec["action_bounds_m"] == BOUNDS, "action envelope differs from source")
    bounds = tuple(map(np.asarray, BOUNDS))
    members = _member_roster(raw, source["archive"])
    detail_name = "SHARD_RESULT.json"
    _require(source["matrix_detail"]["path"] == detail_name, "unexpected source detail path")
    _check_proof(members[detail_name], source["matrix_detail"], detail_name)
    detail = json.loads(members[detail_name])
    _require(detail["contract_id"] == source["contract_id"] and detail["shard"] == source["shard"]
             and detail["mode"] == "formal" and detail["status"] == "COMPLETE"
             and detail["failure"] is detail["pending"] is None, "source shard identity or status differs")
    rows = {r["evaluation_root_id"]: r for r in detail["evaluations"]}
    _require(len(rows) == len(detail["evaluations"]) == 6 and
             rows.keys() == detail["physical_roots"].keys() == {f"ncal-r{i:02d}" for i in range(1, 7)} and
             all(r["endpoint_id"] == ENDPOINT for r in rows.values()), "source shard roster differs")
    for root in planned:
        _require(detail["physical_roots"][root["root_id"]] == root["physical_root_sha256"],
                 f'physical root pin differs: {root["root_id"]}')
    trajectories = [_trajectory(members, source, root, rows[root["root_id"]], bounds) for root in planned]
    return json.loads(members["PHYSICS_MODEL_MAP.json"]), trajectories


class BoundaryMismatch(ValueError):
    def __init__(self, step, field, expected, observed):
        self.details = dict(step=step, field=field, expected=expected, observed=observed)
        super().__init__(f"replay differs at t={step}, {field}")


def _match(step, field, expected, observed):
    if expected != observed:
        raise BoundaryMismatch(step, field, expected, observed)


def _mapping(env, mj, archived):
    for kind, enumeration in (("body", mj.mjtObj.mjOBJ_BODY), ("site", mj.mjtObj.mjOBJ_SITE)):
        count = int(getattr(env.model, "n" + kind))
        names = [mj.mj_id2name(env.model, enumeration, i) for i in range(count)]
        _require(count == archived["n" + kind] and names == archived[kind + "_names"],
                 f"live {kind} mapping differs")
    body = [archived["body_names"].index(name) for name in ("T_block", "T_sign")]
    sites = [archived["site_names"].index(name) for name in ("T_block_anchor", "T_sign_anchor")]
    _require([int(env.model.site_bodyid[i]) for i in sites] == body ==
             [archived["site_bodyid"][i] for i in sites], "live target site/body binding differs")
    _require(int(env.sign_body) == body[1], "live reset goal body binding differs")
    return body, sites


def _geometry(record, body, sites):
    return {
        "block_body_xy_m": list(record["body_xpos"][body[0]][:2]),
        "goal_body_xy_m": list(record["body_xpos"][body[1]][:2]),
        "block_anchor_xy_m": list(record["site_xpos"][sites[0]][:2]),
        "goal_anchor_xy_m": list(record["site_xpos"][sites[1]][:2]),
    }


def _centroids(image):
    # Full-frame historical visual_transport_cpu/analyze_002.py thresholds.
    r, g, b = (image[:, :, i].astype(np.float32) for i in range(3))
    masks = dict(green=(g >= 60) & (g >= 1.3*r) & (g >= 1.2*b),
                 yellow=(r >= 100) & (g >= 100) & (b <= .7*np.minimum(r, g)) & (r >= .7*g) & (r <= 1.4*g))
    result = {}
    for color, mask in masks.items():
        ys, xs = np.nonzero(mask)
        count = len(xs)
        result[color] = dict(count=count, available=25 <= count <= 10000,
                             xy=[float(xs.mean()), float(ys.mean())] if count else None)
    return result


def _window(end, frames, actions):
    start = end - H6
    left, right = frames[start], frames[end]
    past = np.asarray(actions[start:end], dtype=np.float64)
    features = [1., *past[0], *past[-1], *past.mean(axis=0),
                *(past[3:].mean(axis=0)-past[:3].mean(axis=0))]
    delta = {}
    for point in ("body", "anchor"):
        key = f"block_{point}_xy_m"
        delta[point] = (np.asarray(right[key]) - left[key]).tolist()
    body_dist = lambda f: math.dist(f["block_body_xy_m"], f["goal_body_xy_m"])
    return dict(start=start, end=end, frame_steps=[start, end - 1, end],
                action_features=features, action_sha256=_array_sha(np.asarray(actions[start:end])),
                true_dxy_m=[left["dxy_m"], right["dxy_m"]],
                true_progress_m=left["dxy_m"] - right["dxy_m"],
                block_anchor_displacement_m=delta["anchor"], block_body_displacement_m=delta["body"],
                body_origin_progress_m=body_dist(left) - body_dist(right))


def _boundary(env, mj, observation_sha, step, expected, observed, geometry):
    _match(step, "step", expected["step"], int(env.current_step))
    _match(step, "time", observed["time"], float(env.data.time))
    _match(step, "integration_sha256", expected["integration_sha256"], _array_sha(integration(env, mj)))
    raw = dict(body_xpos=env.data.xpos.tolist(), site_xpos=env.data.site_xpos.tolist())
    live = _geometry(raw, *geometry)
    for field, value in _geometry(observed, *geometry).items():
        _match(step, field, value, live[field])
    _match(step, "observation_sha256", expected["observation_sha256"], observation_sha)
    return live


def _guard(should_stop, deadline):
    if should_stop is not None and should_stop():
        raise InterruptedError("STOP observed before next native operation")
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("worker deadline reached before next native operation")


def _run_root(env, mj, trajectory, geometry, pose_match, output, counts, guard, persist):
    trace, physics, actions = trajectory
    last = len(actions)
    keep = {0, last}
    for end in range(H6, last + 1, H6):
        keep.update((end - H6, end - 1, end))
    frames = {}
    matched_boundaries = sha256()
    previous = None
    for step, (state, observed) in enumerate(zip(trace, physics, strict=True)):
        output["next_step"] = step
        guard()
        if step == 0:
            counts["resets_attempted"] += 1
            persist()
            frame, _ = env.reset(seed=output["reset_seed"])
            counts["resets"] += 1
            _match(step, "physical_root_sha256", state["physical_root_sha256"], _physical_reset_sha(env))
            term, dxy, yaw = pose_match(env.model, env.data, "T_sign_anchor", "T_block_anchor",
                                        pos_tol=.015, yaw_tol_deg=5.0)
            _match(step, "initially_successful", state["initially_successful"], bool(term))
            trunc = False
        else:
            _match(step, "pre_control_step", step - 1, int(env.current_step))
            _match(step, "pre_control_time", physics[step - 1]["time"], float(env.data.time))
            action = actions[step - 1]
            counts["controls_attempted"] += 1
            counts["physics_steps_reserved"] += SUBSTEPS
            persist()
            frame, _, term, trunc, info = env.step(action.copy())
            counts["controls"] += 1
            counts["physics_steps"] += SUBSTEPS
            _match(step, "success", state["success"], bool(term))
            _match(step, "truncated", state["truncated"], bool(trunc))
            mocap = np.asarray(env.data.mocap_pos[env.mocap_id, :2], dtype=np.float32)
            _match(step, "executed_xy_float32_sha256", _array_sha(action), _array_sha(mocap))
            dxy, yaw = info["dxy"], info["dyaw"]
        _match(step, "dxy_m", state["dxy_m"], float(dxy))
        _match(step, "yaw_deg", state["yaw_deg"], float(yaw))
        history, observation_sha = prepare_history(frame if step == 0 else previous, frame,
                                                   previous_step=max(0, step - 1), current_step=step)
        coordinates = _boundary(env, mj, observation_sha, step, state, observed, geometry)
        if step:
            counts["physics_steps_verified"] += SUBSTEPS
        output["last_matched_step"] = step
        matched_boundaries.update(bytes.fromhex(state["integration_sha256"]))
        matched_boundaries.update(bytes.fromhex(state["observation_sha256"]))
        output["matched_boundary_sha256"] = matched_boundaries.hexdigest()
        previous = history[1]
        if step in keep:
            image = previous["cam_top"]
            frames[step] = dict(step=step, time=observed["time"], rgb_sha256=_array_sha(image),
                                success=bool(term), truncated=bool(trunc), dxy_m=float(dxy), yaw_deg=float(yaw),
                                **coordinates, **_centroids(image))
        output["next_step"] = step + 1
        persist()
    output.update(status="MATCHED", next_step=None, end_step=last,
                  termination="SOURCE_SUCCESS" if trace[-1]["success"] else "PREFIX_CAP",
                  frames=list(frames.values()),
                  windows=[_window(t, frames, actions) for t in range(H6, last + 1, H6)])


def replay(env, mj, spec, original_archive_bytes, *, should_stop=None, deadline=None, pose_match=None, ledger_path=None):
    """Return a JSON-ready receipt. The caller owns environment creation and durable output."""
    started = time.monotonic()
    result = dict(schema="ab-b-matched-visual-replay-v1", contract_id=spec.get("contract_id"),
                  status="SOURCE_INVALID", source_archive=_proof(original_archive_bytes),
                  source=None, roots=[], failure=None,
                  counts=dict(resets_attempted=0, resets=0, controls_attempted=0, controls=0, physics_steps=0,
                              physics_steps_reserved=0, physics_steps_verified=0,
                              policy_queries=0, teacher_queries=0, fit_calls=0))

    def guard():
        _guard(should_stop, deadline)

    def persist():
        if ledger_path is None:
            return
        path = Path(ledger_path)
        ledger = {key: result[key] for key in ("contract_id", "status", "counts", "failure", "source_archive")}
        ledger["elapsed_seconds"] = time.monotonic() - started
        ledger["roots"] = [{key: row[key] for key in ("root_id", "status", "next_step", "last_matched_step")}
                           for row in result["roots"]]
        pending = path.with_suffix(".pending")
        with pending.open("wb") as stream:
            stream.write(json.dumps(ledger, allow_nan=False).encode())
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(path)

    current = None
    try:
        persist()
        mapping, trajectories = _inputs(spec, original_archive_bytes)
        source = spec["source"]
        result["source"] = {**source, "member_verification": "FULL_BYTE_SHA256_PASS"}
        result["status"] = "IN_PROGRESS"
        result["roots"] = [dict(**root, status="NOT_RUN", next_step=None, last_matched_step=None,
                                matched_boundary_sha256=None, frames=[], windows=[]) for root in spec["roots"]]
        guard()
        _require(env.model.opt.timestep == .002 and env.max_steps == HORIZON,
                 "live native timestep or horizon differs")
        geometry = _mapping(env, mj, mapping)
        if pose_match is None:
            from helper import check_xy_pose_match
            pose_match = check_xy_pose_match
        for current, trajectory in zip(result["roots"], trajectories, strict=True):
            current.update(status="IN_PROGRESS", next_step=0)
            _run_root(env, mj, trajectory, geometry, pose_match, current, result["counts"], guard, persist)
            persist()
        result["status"] = "COMPLETE"
    except Exception as error:
        if isinstance(error, BoundaryMismatch):
            result["status"] = "MISMATCH"
        elif isinstance(error, (TimeoutError, InterruptedError)):
            result["status"] = "PAUSED"
        elif result["status"] == "IN_PROGRESS":
            result["status"] = "TECHNICAL_FAILURE"
        failure = dict(type=type(error).__name__, message=str(error))
        if current is not None:
            current["status"] = result["status"]
            failure.update(root_id=current["root_id"], step=current["next_step"])
        if isinstance(error, BoundaryMismatch):
            failure.update(error.details)
        result["failure"] = failure
    result["elapsed_seconds"] = time.monotonic() - started
    persist()
    return result
