"""Replay one archived teacher H6 block, then return control to original FTE6101."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import io
import json
import math
import os
from pathlib import Path
import sys
import tarfile

import numpy as np

from .b02a_worker import (
    ReplayMismatch, ScreenLedger, checked_actions, compare_reference, diagnostic_advance,
    digest, trace_line,
)
from .native_policy import FTE6
from .native_state import integration, restore
from .qualification import array_sha, commit, physical_reset_sha, read
from .serving import prepare_history


SCHEMA = "ab-b-fixed-block-correction-frozen-v1"
SOURCE_CONTRACT = "719a61bdda7e91cae410911e37113521b3cc3aaa5e31d23b6f394b37b90e2f30"
SOURCE_SHA = "a84f1e04d1a1683a2ef72f1ce6e2d7263056505eb2362045f8864d2e4ad88e97"
SOURCE_BYTES = 25047040
ROOTS = (
    ("b02ag-r02", 940021202, 234, "SUCCESS", 531),
    ("b02ag-r19", 940021219, 120, "SUCCESS", 718),
    ("b02ag-r20", 940021220, 120, "SUCCESS", 899),
    ("b02ag-r21", 940021221, 534, "TIMEOUT", 1000),
)
LIMITS = dict(controls=3016, physics_steps=150800, fte_queries=500, resets=4, restores=8,
              teacher_queries=0, teacher_nfe=0, teacher_preparation_nfe=0, optimizer_updates=0)
CONTROL_FIELDS = ("kind", "step", "action", "success", "truncated", "dxy_m", "yaw_deg",
                  "observation_sha256", "integration_sha256")
QUERY_FIELDS = ("kind", "step", "seed", "raw", "raw_sha256", "served_sha256",
                "observation_sha256", "eligible_lanes")
KNOWN = {"SUCCESS", "TIMEOUT", "ACTION_OUT_OF_ENVELOPE"}


class InvalidEvidence(ValueError):
    """An exact identity or parity comparison invalidated the attempted contrast."""


def require(condition, message):
    if not condition:
        raise InvalidEvidence(message)


def validate_spec(spec, shard, deadline):
    require(spec["schema"] == SCHEMA and spec["mode"] == "fixed_block_correction"
            and spec["execution_enabled"] is True and spec["contract_id"] != SOURCE_CONTRACT,
            "a new frozen fixed-block correction is required")
    require(shard == 1 and len(spec["shards"]) == 1 and math.isfinite(deadline),
            "the correction requires one shard and a finite deadline")
    require(spec["fte_seed"] == 6101 and spec["teacher_backend"] == "cuda_graph_unet"
            and spec["accelerator"] == "Tesla T4" and spec["render_vendor"] == "Mesa"
            and spec["action_bounds_m"] == [[.075, -.17], [.39, .17]],
            "original FTE and native action/render identity differs")
    limits = spec["shards"][0]["limits"]
    require(all(limits.get(key, 0) == value for key, value in LIMITS.items())
            and limits.get("captures", 0) == 0, "fixed-block budget differs")
    require(len(spec["roots"]) == len(ROOTS), "original four-root denominator differs")
    for root, (name, seed, cut, _, _) in zip(spec["roots"], ROOTS, strict=True):
        require((root["root_id"], root["reset_seed"], root["cut_after_executed_control"],
                 root["remaining_controls_per_branch"]) == (name, seed, cut, 1000 - cut),
                "original root clocks or seed differs")
    source = spec["recovery_source"]
    archive = source["archive"]
    require(source["contract_id"] == SOURCE_CONTRACT
            and (archive["bytes"], archive["sha256"]) == (SOURCE_BYTES, SOURCE_SHA),
            "original accepted recovery archive differs")


def archive_members(input_root, archive):
    name = archive["name"]
    require(isinstance(name, str) and name == Path(name).name and name.endswith(".tar"),
            "invalid recovery archive filename")
    proven = [path for path in input_root.rglob(name)
              if path.is_file() and path.stat().st_size == archive["bytes"]
              and digest(path) == archive["sha256"]]
    require(len(proven) == 1, "expected exactly one mounted byte-identical recovery archive")
    with proven[0].open("rb") as stream:
        require(os.fstat(stream.fileno()).st_size == archive["bytes"]
                and file_digest(stream, "sha256").hexdigest() == archive["sha256"],
                "mounted archive changed before reading")
        stream.seek(0)
        return read_archive(stream, archive)


def read_archive(stream, archive):
    expected = {item["path"]: item for item in archive["members"]}
    inventory = {"LEDGER.json", "SHARD_RESULT.json", "TERMINAL.json"}
    inventory |= {f"{name}_{suffix}" for name, *_ in ROOTS
                  for suffix in ("CUT.npz", "DIAGNOSTIC.json", "DIAGNOSTIC_TRACE.jsonl")}
    require(set(expected) == inventory and len(expected) == len(archive["members"]),
            "frozen recovery member inventory differs")
    contents = {}
    with tarfile.open(fileobj=stream, mode="r:") as tar:
        for member in tar:
            path = member.name
            require(member.isfile() and path in expected and path not in contents,
                    "unexpected recovery member")
            pin = expected[path]
            require(member.size == pin["bytes"], f"recovery member length differs: {path}")
            with tar.extractfile(member) as stream:
                body = stream.read()
            require(len(body) == pin["bytes"] and sha256(body).hexdigest() == pin["sha256"],
                    f"recovery member content differs: {path}")
            contents[path] = body
    require(contents.keys() == expected.keys(), "recovery members are missing")
    return contents


def archived_root(members, root, result, teacher_status, teacher_step):
    name = root["root_id"]
    cut = root["cut_after_executed_control"]
    npz_name = f"{name}_CUT.npz"
    trace_name = f"{name}_DIAGNOSTIC_TRACE.jsonl"
    require(json.loads(members[f"{name}_DIAGNOSTIC.json"]) == result
            and result["root_id"] == name and result["cut_after_executed_control"] == cut
            and result["physical_root_sha256"] == root["physical_root_sha256"]
            and result["fte_replay_status"] == "EXACT_ARCHIVED_REPLAY"
            and result["teacher_status"] == teacher_status and result["teacher_last_control"] == teacher_step
            and result["pending"] is None and result["failure"] is None
            and result["cut_sha256"] == sha256(members[npz_name]).hexdigest()
            and result["trace_sha256"] == sha256(members[trace_name]).hexdigest(),
            f"archived result links differ for {name}")
    events = [json.loads(line) for line in members[trace_name].splitlines()]
    fte_branch, teacher_branch = [row for row in events if row["kind"] == "branch"]
    fte_terminal, teacher_terminal = [row for row in events if row["kind"] == "terminal"]
    require(fte_terminal == dict(kind="terminal", arm="fte6", step=1000, status="TIMEOUT")
            and teacher_terminal == dict(kind="terminal", arm="ddim25", step=teacher_step, status=teacher_status)
            and events[-1] == teacher_terminal and events[0]["kind"] == "reset"
            and events[0]["physical_root_sha256"] == root["physical_root_sha256"],
            f"archived trace reset or terminal differs for {name}")
    ft_index, tt_index = events.index(fte_terminal), events.index(teacher_terminal)
    fb_index, tb_index = events.index(fte_branch), events.index(teacher_branch)
    require(0 < fb_index < ft_index and ft_index + 1 == tb_index < tt_index,
            f"archived trace branch order differs for {name}")
    fte_controls = [row for row in events[:ft_index] if row["kind"] == "control"]
    require([row["step"] for row in fte_controls] == list(range(1, 1001))
            and fte_controls[-1]["truncated"] and not fte_controls[-1]["success"],
            f"archived FTE timeout trace differs for {name}")
    anchor = fte_controls[cut - 1]
    fte_prefix = events[fb_index + 1:fb_index + 8]
    teacher_prefix = events[tb_index + 1:tb_index + 8]
    for arm, branch, prefix in (("fte6", fte_branch, fte_prefix), ("ddim25", teacher_branch, teacher_prefix)):
        require(branch == dict(kind="branch", arm=arm, step=cut, cut_sha256=result["cut_sha256"],
                               input_sha256=result["cut_input_sha256"])
                and [row["kind"] for row in prefix] == ["query"] + ["control"] * 6
                and [row["step"] for row in prefix] == list(range(cut, cut + 7))
                and prefix[0]["observation_sha256"] == anchor["observation_sha256"]
                and prefix[0]["eligible_lanes"] == 6
                and all(not row["success"] and not row["truncated"] for row in prefix[1:]),
                f"archived {arm} six-control prefix differs for {name}")
    with np.load(io.BytesIO(members[npz_name]), allow_pickle=False) as packet:
        packet = {key: packet[key] for key in packet.files}
    meta = json.loads(packet["metadata"].item())
    require(meta["schema"] == "ab-b-so100-native-cut-v1" and meta["binding"] == SOURCE_CONTRACT
            and meta["step"] == cut and meta["horizon"] == 1000
            and meta["query_rng"] == root["teacher_query_seed"]
            and meta["input_sha256"] == result["cut_input_sha256"] == anchor["observation_sha256"]
            and array_sha(packet["mjdata"]) == meta["native_sha256"]
            and array_sha(packet["integration"]) == anchor["integration_sha256"]
            and packet["pending"].shape == (0, 2) and packet["pending"].dtype == np.float32
            and not anchor["success"] and not anchor["truncated"],
            f"original native cut is not the archived nonterminal H6 boundary for {name}")
    return dict(result=result, reset=events[0], anchor=anchor, packet=packet,
                fte_prefix=fte_prefix, teacher_prefix=teacher_prefix)


def recovery_inputs(spec):
    members = archive_members(Path("/kaggle/input"), spec["recovery_source"]["archive"])
    return original_inputs(spec, members)


def original_inputs(spec, members):
    terminal = json.loads(members["TERMINAL.json"])
    compact = json.loads(members["SHARD_RESULT.json"])
    ledger = json.loads(members["LEDGER.json"])
    require(compact["contract_id"] == terminal["contract_id"] == ledger["contract_id"] == SOURCE_CONTRACT
            and compact["shard"] == terminal["shard"] == 1
            and terminal["diagnostic_type"] == "student_state_correction"
            and terminal["planned_root_ids"] == [root[0] for root in ROOTS]
            and terminal["started_uncommitted_roots"] == terminal["not_run_roots"] == []
            and terminal["failure"] is None and terminal["automatic_replay"] is False
            and compact["episodes"] == terminal["episodes"] and len(compact["episodes"]) == len(ROOTS)
            and compact["counts"] == terminal["counts"] == ledger["counts"]
            and compact["pending"] is terminal["pending"] is ledger["pending"] is None,
            "archive does not identify the accepted original complete four-root diagnostic")
    archives = []
    for root, row, frozen, (_, _, _, teacher_status, teacher_step) in zip(
            spec["roots"], compact["episodes"], spec["original_cells"], ROOTS, strict=True):
        require(all(row[key] == value for key, value in frozen.items()), "frozen root links differ")
        archives.append(archived_root(members, root, row, teacher_status, teacher_step))
    return archives


class PhaseTrace:
    """Annotate the shared native trace writer and remember the last live state."""

    def __init__(self, stream, phase):
        self.stream = stream
        self.phase = phase
        self.last_query = None
        self.last_control = None
        self.refusal = None

    def write(self, line):
        row = json.loads(line)
        row["phase"] = self.phase
        if row["kind"] == "control":
            self.last_control = row
        elif row["kind"] == "query":
            self.last_query = row
        elif row["kind"] == "envelope_refusal":
            self.refusal = row
        self.stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")

    def flush(self):
        self.stream.flush()


def restore_cut(env, mj, ledger, root, archived, trace):
    name = root["root_id"]
    ledger.reserve(f"{name} {trace.phase} restore", restores=1)
    window, pending, metadata = restore(env, mj, archived["packet"], binding=SOURCE_CONTRACT)
    ledger.finish()
    anchor = archived["anchor"]
    state_sha = array_sha(integration(env, mj))
    require(not len(pending) and env.current_step == anchor["step"] and env.max_steps == 1000
            and metadata["input_sha256"] == anchor["observation_sha256"]
            and state_sha == anchor["integration_sha256"],
            "live restore differs from the archived cut")
    trace_line(trace, dict(kind="restore", step=env.current_step, cut_sha256=archived["result"]["cut_sha256"],
                           input_sha256=metadata["input_sha256"], integration_sha256=state_sha,
                           native_sha256=metadata["native_sha256"], pending_lanes=len(pending)))
    return window


def teacher_prefix(env, mj, ledger, root, window, prefix, trace):
    query = prefix[0]
    cut = root["cut_after_executed_control"]
    raw = np.asarray(query["raw"], dtype=np.float32)
    actions = checked_actions("ddim25", raw)
    _, observation = prepare_history(*window, previous_step=cut - 1, current_step=cut)
    lower, upper = map(np.asarray, ledger.spec["action_bounds_m"])
    require(array_sha(raw) == query["raw_sha256"] and array_sha(actions) == query["served_sha256"]
            and observation == query["observation_sha256"]
            and np.all((actions >= lower) & (actions <= upper)),
            "archived teacher payload does not match the cut and action envelope")
    require(actions.tolist() == [event["action"] for event in prefix[1:]],
            "stored teacher lanes differ from original executed actions")
    trace_line(trace, query | {"kind": "stored_teacher_query"})
    for action, expected in zip(actions, prefix[1:], strict=True):
        step = expected["step"]
        ledger.reserve(f"{root['root_id']} teacher_prefix control {step}", controls=1, physics_steps=50)
        frame, _, term, trunc, info = env.step(action)
        require(env.current_step == step and term == (info["dxy"] <= .015 and abs(info["dyaw"]) <= 5)
                and np.array_equal(action, env.data.mocap_pos[env.mocap_id, :2].astype(np.float32)),
                "live teacher-prefix control semantics differ")
        window, observation = prepare_history(window[-1], frame, previous_step=step - 1, current_step=step)
        actual = dict(kind="control", step=step, action=action.tolist(), success=bool(term),
                      truncated=bool(trunc), dxy_m=info["dxy"], yaw_deg=info["dyaw"],
                      observation_sha256=observation, integration_sha256=array_sha(integration(env, mj)))
        trace_line(trace, actual)
        ledger.finish()
        compare_reference(actual, expected, CONTROL_FIELDS)
    return window


def root_row(root):
    return dict(root_id=root["root_id"], reset_seed=root["reset_seed"], physical_root_sha256=None,
                cut_after_executed_control=root["cut_after_executed_control"],
                cut_sha256=None, cut_input_sha256=None, cut_integration_sha256=None, cut_native_sha256=None,
                archived_fte_status=None, archived_teacher_status=None, archived_teacher_last_control=None,
                fte_qualification_status="NOT_RUN", teacher_prefix_status="NOT_RUN",
                status="NOT_RUN", terminal=None, trace_path=None, trace_sha256=None, trace_bytes=None,
                counts_before=None, counts_after=None, pending=None, failure=None)


def failure_details(error, phase):
    result = dict(type=type(error).__name__, phase=phase)
    if isinstance(error, ReplayMismatch):
        result["first_difference"] = error.details
    elif isinstance(error, InvalidEvidence):
        result["message"] = str(error)
    return result


def correction(env, mj, pose_match, ledger, student, root, archived, row):
    name = root["root_id"]
    path = ledger.output / f"{name}_CORRECTION_TRACE.jsonl"
    row.update(counts_before=ledger.counts.copy())
    phase = "reset"
    try:
        ledger.guard()
        with path.open("x", encoding="utf-8") as trace:
            row["trace_path"] = path.name
            ledger.reserve(f"{name} reset", resets=1)
            frame, _ = env.reset(seed=root["reset_seed"])
            _, observation = prepare_history(frame, frame, previous_step=0, current_step=0)
            ok, dxy, yaw = pose_match(env.model, env.data, "T_sign_anchor", "T_block_anchor",
                                       pos_tol=.015, yaw_tol_deg=5.)
            reset = dict(kind="reset", step=0, physical_root_sha256=physical_reset_sha(env),
                         observation_sha256=observation, integration_sha256=array_sha(integration(env, mj)),
                         dxy_m=float(dxy), yaw_deg=float(yaw), initially_successful=bool(ok))
            row["physical_root_sha256"] = reset["physical_root_sha256"]
            trace_line(PhaseTrace(trace, phase), reset)
            ledger.finish()
            compare_reference(reset, archived["reset"], tuple(reset))

            cut = root["cut_after_executed_control"]
            stop = cut + 6
            phase = "fte_qualification"
            row["fte_qualification_status"] = "STARTED"
            query, *controls = archived["fte_prefix"]
            qualify = PhaseTrace(trace, phase)
            window = restore_cut(env, mj, ledger, root, archived, qualify)
            reference = dict(queries={str(cut): query},
                             controls={control["step"] - 1: control for control in controls})
            _, pending, status = diagnostic_advance(
                env, mj, ledger, student, None, "fte6", window, stop, qualify, reference)
            require(status == "CUT_REACHED" and env.current_step == stop and not len(pending),
                    "original FTE first six controls did not reach the archived boundary")
            compare_reference(qualify.last_query, query, QUERY_FIELDS)
            row["fte_qualification_status"] = "PASS"

            phase = "teacher_prefix"
            row["teacher_prefix_status"] = "STARTED"
            intervention = PhaseTrace(trace, phase)
            window = restore_cut(env, mj, ledger, root, archived, intervention)
            window = teacher_prefix(env, mj, ledger, root, window, archived["teacher_prefix"], intervention)
            require(env.current_step == stop, "teacher handback clock differs")
            row["teacher_prefix_status"] = "PASS"

            phase = "fte_suffix"
            suffix = PhaseTrace(trace, phase)
            _, _, status = diagnostic_advance(env, mj, ledger, student, None, "fte6", window, 1000, suffix)
            require(status in KNOWN and (status != "TIMEOUT" or env.current_step == 1000),
                    "fixed-FTE suffix did not reach an original terminal")
            terminal = dict(step=env.current_step, status=status,
                            last_control=suffix.last_control or intervention.last_control, refusal=suffix.refusal)
            trace_line(PhaseTrace(trace, "terminal"), dict(kind="terminal", **terminal))
            os.fsync(trace.fileno())
            row.update(status=status, terminal=terminal)
    except Exception as error:
        attempted = ledger.counts != row["counts_before"] or ledger.pending is not None
        category = "INVALID" if isinstance(error, (InvalidEvidence, ReplayMismatch)) else "TECHNICAL_UNKNOWN"
        if attempted:
            row["status"] = category
        row["failure"] = failure_details(error, phase)
        for key in ("fte_qualification_status", "teacher_prefix_status"):
            if row[key] == "STARTED":
                row[key] = category
    if row["trace_path"] is not None:
        try:
            row.update(trace_sha256=digest(path), trace_bytes=path.stat().st_size)
        except OSError as error:
            row["status"] = "TECHNICAL_UNKNOWN"
            row["failure"] = row["failure"] or failure_details(error, "trace_digest")
    row.update(counts_after=ledger.counts.copy(), pending=ledger.pending)
    commit(ledger.output / f"{name}_CORRECTION.json", row)


def runtime(spec, env_source, scene, teacher_root, heads_root):
    import mujoco
    import torch

    require(torch.cuda.is_available() and torch.cuda.get_device_name(0) == spec["accelerator"],
            "the original qualified CUDA device is required")
    require(mujoco.__version__ == "3.3.7" and os.environ.get("MUJOCO_GL") == "egl"
            and os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES"), "the original qualified Mesa EGL is required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, str(env_source))
    from env_gym_ee import PushT
    from helper import check_xy_pose_match

    student = FTE6(teacher_root, heads_root, spec["teacher_files"], spec["head_files"], 6101, "cuda:0",
                   teacher_encoder_tensor_sha=spec["encoder_tensor_sha256"])
    return PushT(scene, max_steps=1000), mujoco, check_xy_pose_match, student


def run(spec, shard_id, output, env_source, scene, teacher_root, heads_root, absolute_deadline):
    validate_spec(spec, shard_id, absolute_deadline)
    ledger = ScreenLedger(output, shard_id, spec, absolute_deadline)
    rows = [root_row(root) for root in spec["roots"]]
    env = None
    failure = None
    phase = "archive"
    try:
        ledger.guard()
        archived_roots = recovery_inputs(spec)
        for row, archived in zip(rows, archived_roots, strict=True):
            original = archived["result"]
            row.update(cut_sha256=original["cut_sha256"], cut_input_sha256=original["cut_input_sha256"],
                       cut_integration_sha256=archived["anchor"]["integration_sha256"],
                       cut_native_sha256=json.loads(archived["packet"]["metadata"].item())["native_sha256"],
                       archived_fte_status="TIMEOUT", archived_teacher_status=original["teacher_status"],
                       archived_teacher_last_control=original["teacher_last_control"])
        phase = "runtime"
        ledger.guard()
        env, mj, pose_match, student = runtime(spec, env_source, scene, teacher_root, heads_root)
        require(env.model.opt.timestep == .002 and env.max_steps == 1000, "SO100 timestep or horizon differs")
        phase = "correction"
        for root, archived, row in zip(spec["roots"], archived_roots, rows, strict=True):
            correction(env, mj, pose_match, ledger, student, root, archived, row)
            if row["failure"] is not None:
                failure = row["failure"] | {"root_id": row["root_id"]}
                break
    except Exception as error:
        failure = failure_details(error, phase)
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as error:
                failure = failure or failure_details(error, "runtime_close")
    status = ("COMPLETE" if failure is None and ledger.pending is None
              and all(row["status"] in KNOWN for row in rows) else "INCOMPLETE")
    result = dict(contract_id=spec["contract_id"], shard=shard_id, status=status,
                  correction_rows=rows, episodes=[], samples=[], counts=ledger.counts, pending=ledger.pending,
                  failure=failure, automatic_replay=False, observed_utc=datetime.now(timezone.utc).isoformat())
    commit(output / "SHARD_RESULT.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("shard", type=int, choices=(1,))
    parser.add_argument("output", type=Path)
    parser.add_argument("env_source", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("heads", type=Path)
    parser.add_argument("deadline_monotonic", type=float)
    args = parser.parse_args()
    spec = read(args.spec)
    validate_spec(spec, args.shard, args.deadline_monotonic)
    args.output.mkdir(exist_ok=False)
    result = run(spec, args.shard, args.output, args.env_source, args.scene, args.teacher, args.heads,
                 args.deadline_monotonic)
    print(json.dumps({k: v for k, v in result.items() if k not in {"episodes", "samples"}}, indent=2))
