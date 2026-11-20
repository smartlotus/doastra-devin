"""Bounded B02a SO100 teacher-versus-student rollouts and fixed-cut draws."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .native_policy import DDIM25, FTE6, QuerySeeds
from .native_state import capture, integration, load, restore, save
from .qualification import array_sha, commit, physical_reset_sha, read
from .serving import CAMERAS, prepare_history


class WorkStopped(RuntimeError):
    pass


class ScreenLedger:
    def __init__(self, output, shard, spec, deadline):
        self.output, self.spec, self.deadline = output, spec, deadline
        self.limits = spec["shards"][shard - 1]["limits"]
        self.counts = dict(controls=0, physics_steps=0, teacher_queries=0, teacher_nfe=0,
                           fte_queries=0, resets=0, optimizer_updates=0)
        if spec.get("teacher_backend") == "cuda_graph_unet":
            self.counts["teacher_preparation_nfe"] = 0
        for name in ("captures", "restores"):
            if name in self.limits:
                self.counts[name] = 0
        self.path = output / "LEDGER.json"
        self.pending = None
        if self.path.exists():
            raise FileExistsError("reconcile the existing B02a shard, do not replay it")
        self.write()

    def write(self):
        commit(self.path, {"contract_id": self.spec["contract_id"], "counts": self.counts,
                           "pending": self.pending})

    def guard(self):
        if (time.monotonic() >= self.deadline or (self.output / "STOP.json").exists()
                or shutil.disk_usage(self.output).free < self.spec["min_free_bytes"]):
            raise WorkStopped("B02a wall/STOP/space boundary")

    def reserve(self, label, **increments):
        self.guard()
        if self.pending is not None:
            raise ValueError("unknown reservation cannot be replayed")
        if any(self.counts[name] + amount > self.limits[name] for name, amount in increments.items()):
            raise WorkStopped("B02a shard work cap")
        for name, amount in increments.items():
            self.counts[name] += amount
        self.pending = label
        self.write()

    def finish(self):
        self.pending = None
        self.write()


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def trace_line(stream, row):
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()


def checked_actions(arm, raw):
    expected = (16, 2) if arm == "ddim25" else (6, 2)
    if raw.shape != expected or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError("malformed original physical output")
    return raw[1:7] if arm == "ddim25" else raw


def reserve_teacher(ledger, teacher, label):
    """Reserve capture work before the first call, retaining unknown attempts."""
    preparation = getattr(teacher, "preparation_nfe", 0)
    charges = dict(teacher_queries=1, teacher_nfe=25 + preparation)
    if "teacher_preparation_nfe" in ledger.counts:
        charges["teacher_preparation_nfe"] = preparation
    elif preparation:
        raise ValueError("Graph preparation cannot enter the legacy ledger")
    ledger.reserve(label, **charges)


def query_draws(env, mj, ledger, root, window, observation, physical_root, teacher):
    step = env.current_step
    if step != root["draw_at_step"] or step % 6:
        raise ValueError("unregistered FTE H6 cut")
    initial = array_sha(integration(env, mj))
    lower, upper = map(np.asarray, ledger.spec["action_bounds_m"])
    result = dict(root_id=root["id"], status="TECHNICAL_UNKNOWN", step=step,
                  physical_root_sha256=physical_root, observation_sha256=observation,
                  integration_sha256=initial, draws=[])
    path = ledger.output / f"{root['id']}_SAMPLES.json"
    commit(path, result)
    for seed in root["sample_seeds"]:
        reserve_teacher(ledger, teacher, f"{root['id']} cut draw {seed}")
        start = time.monotonic()
        raw = teacher.raw_chunk(window, seed)
        served = checked_actions("ddim25", raw)
        result["draws"].append(dict(seed=seed, raw=raw.tolist(), raw_sha256=array_sha(raw),
                                    served_sha256=array_sha(served), legal=bool(np.all((served >= lower) & (served <= upper))),
                                    elapsed_seconds=time.monotonic() - start))
        commit(path, result)
        ledger.finish()
    if array_sha(integration(env, mj)) != initial:
        raise ValueError("query-only sample altered physics")
    result["status"] = "COMPLETE"
    commit(path, result)
    return result


def episode(env, mj, pose_match, ledger, root, arm, policy, teacher, paired_hash):
    tag = f"{root['id']}_{arm}"
    output = ledger.output / f"{tag}_TRACE.jsonl"
    started = time.monotonic()
    counts_before = ledger.counts.copy()
    physical = None
    samples = None
    n = queries = 0
    status = "TECHNICAL_UNKNOWN"
    with output.open("x", encoding="utf-8") as trace:
        try:
            ledger.reserve(f"{tag} reset", resets=1)
            frame, _ = env.reset(seed=root["reset_seed"])
            physical = physical_reset_sha(env)
            if physical in ledger.spec["forbidden_reset_sha256"] or (paired_hash is not None and physical != paired_hash):
                raise ValueError("opened or mismatched physical initial state")
            if any(np.std(frame[name]) < 5 for name in CAMERAS) or np.array_equal(frame["cam_top"], frame["cam_side"]):
                raise ValueError("native camera geometry unavailable")
            window, observation = prepare_history(frame, frame, previous_step=0, current_step=0)
            success, dxy, yaw = pose_match(env.model, env.data, "T_sign_anchor", "T_block_anchor",
                                           pos_tol=.015, yaw_tol_deg=5.0)
            trace_line(trace, dict(kind="reset", step=0, physical_root_sha256=physical, observation_sha256=observation,
                                   integration_sha256=array_sha(integration(env, mj)),
                                   dxy_m=float(dxy), yaw_deg=float(yaw), initially_successful=bool(success)))
            ledger.finish()
            if success:
                status = "INELIGIBLE_INITIAL"
            else:
                rng = QuerySeeds(root["query_seed"]) if arm == "ddim25" else None
                pending = np.empty((0, 2), dtype=np.float32)
                lo, hi = map(np.asarray, ledger.spec["action_bounds_m"])
                for step in range(1, 1001):
                    if not len(pending):
                        label = f"{tag} query {step - 1}"
                        if arm == "ddim25":
                            reserve_teacher(ledger, policy, label)
                        else:
                            ledger.reserve(label, fte_queries=1)
                        start = time.monotonic()
                        seed = rng.next() if rng is not None else None
                        raw = policy.raw_chunk(window, seed) if rng is not None else policy.chunk(window)
                        served = checked_actions(arm, raw)
                        pending = served[:min(6, 1001 - step)]
                        queries += 1
                        trace_line(trace, dict(kind="query", step=step - 1, seed=seed, raw=raw.tolist(),
                                               raw_sha256=array_sha(raw), served_sha256=array_sha(served),
                                               eligible_lanes=len(pending), observation_sha256=observation,
                                               elapsed_seconds=time.monotonic() - start))
                        ledger.finish()
                    action, pending = pending[0], pending[1:]
                    if not np.all((action >= lo) & (action <= hi)):
                        trace_line(trace, dict(kind="envelope_refusal", step=step, physical_xy_m=action.tolist()))
                        status = "ACTION_OUT_OF_ENVELOPE"
                        break
                    ledger.reserve(f"{tag} control {step}", controls=1, physics_steps=50)
                    frame, _, term, trunc, info = env.step(action)
                    n += 1
                    if term != (info["dxy"] <= .015 and abs(info["dyaw"]) <= 5.0):
                        raise ValueError("original native success predicate drift")
                    if not np.array_equal(action, env.data.mocap_pos[env.mocap_id, :2].astype(np.float32)):
                        raise ValueError("mocap target differs from executed physical lane")
                    window, observation = prepare_history(window[-1], frame, previous_step=step - 1, current_step=step)
                    trace_line(trace, dict(kind="control", step=step, action=action.tolist(), success=bool(term),
                                           truncated=bool(trunc), dxy_m=info["dxy"], yaw_deg=info["dyaw"],
                                           observation_sha256=observation, integration_sha256=array_sha(integration(env, mj))))
                    ledger.finish()
                    if term or trunc:
                        if trunc and step != 1000:
                            raise ValueError("native absolute horizon drift")
                        status = "SUCCESS" if term else "TIMEOUT"
                        break
                    if arm == "fte6" and root["draw_at_step"] == step:
                        samples = query_draws(env, mj, ledger, root, window, observation, physical, teacher)
                if status == "TECHNICAL_UNKNOWN":
                    raise ValueError("terminated loop without a native decision")
            trace_line(trace, dict(kind="terminal", status=status))
        except Exception as exc:
            status = "TECHNICAL_UNKNOWN"
            trace_line(trace, dict(kind="technical", type=type(exc).__name__, operation=ledger.pending))
        os.fsync(trace.fileno())
    if arm == "fte6" and root["draw_at_step"] is not None and samples is None:
        saved = ledger.output / f"{root['id']}_SAMPLES.json"
        samples = read(saved) if saved.exists() else dict(
            root_id=root["id"], status="TECHNICAL_UNKNOWN" if status == "TECHNICAL_UNKNOWN" else "CUT_UNAVAILABLE",
            step=root["draw_at_step"], physical_root_sha256=physical,
            observation_sha256=None, integration_sha256=None, draws=[])
    row = dict(root_id=root["id"], arm=arm, status=status, physical_root_sha256=physical,
               controls=n, queries=queries, nfe=25 * queries if arm == "ddim25" else 0,
               trace_sha256=digest(output), trace_bytes=output.stat().st_size,
               attempts={k: ledger.counts[k] - counts_before[k] for k in ledger.counts},
               elapsed_seconds=time.monotonic() - started)
    if "teacher_preparation_nfe" in ledger.counts:
        row["teacher_preparation_nfe"] = ledger.counts["teacher_preparation_nfe"] - counts_before["teacher_preparation_nfe"]
    commit(ledger.output / f"{tag}_RESULT.json", row)
    return row, samples


class ReplayMismatch(ValueError):
    def __init__(self, kind, step, field, expected, actual):
        self.details = dict(kind=kind, step=step, field=field, expected=expected, actual=actual)
        super().__init__(f"archived {kind} differs at control {step}, field {field}")


def compare_reference(actual, expected, fields):
    for field in fields:
        if actual[field] != expected[field]:
            raise ReplayMismatch(actual["kind"], actual["step"], field, expected[field], actual[field])


def diagnostic_advance(env, mj, ledger, policy, rng, arm, window, stop_step, trace, reference=None):
    pending = np.empty((0, 2), dtype=np.float32)
    lo, hi = map(np.asarray, ledger.spec["action_bounds_m"])
    status = "CUT_REACHED"
    for step in range(env.current_step + 1, stop_step + 1):
        ledger.guard()
        if not len(pending):
            teacher = arm == "ddim25"
            label = f"{arm} diagnostic query {step - 1}"
            if teacher:
                reserve_teacher(ledger, policy, label)
            else:
                ledger.reserve(label, fte_queries=1)
            seed = rng.next() if teacher else None
            raw = policy.raw_chunk(window, seed) if teacher else policy.chunk(window)
            served = checked_actions(arm, raw)
            pending = served[:min(6, 1001 - step)]
            _, observation = prepare_history(*window, previous_step=max(0, step - 2), current_step=step - 1)
            row = dict(kind="query", step=step - 1, seed=seed, raw=raw.tolist(),
                       raw_sha256=array_sha(raw), served_sha256=array_sha(served),
                       observation_sha256=observation, eligible_lanes=len(pending))
            trace_line(trace, row)
            ledger.finish()
            if reference is not None:
                compare_reference(row, reference["queries"][str(step - 1)],
                                  ("raw_sha256", "served_sha256", "observation_sha256", "eligible_lanes"))
        action, pending = pending[0], pending[1:]
        if not np.all((action >= lo) & (action <= hi)):
            trace_line(trace, dict(kind="envelope_refusal", step=step, physical_xy_m=action.tolist()))
            status = "ACTION_OUT_OF_ENVELOPE"
            break
        ledger.reserve(f"{arm} diagnostic control {step}", controls=1, physics_steps=50)
        frame, _, term, trunc, info = env.step(action)
        if term != (info["dxy"] <= .015 and abs(info["dyaw"]) <= 5.0):
            raise ValueError("diagnostic native success predicate mismatch")
        if not np.array_equal(action, env.data.mocap_pos[env.mocap_id, :2].astype(np.float32)):
            raise ValueError("diagnostic native action differs from served lane")
        window, observation = prepare_history(window[-1], frame, previous_step=step - 1, current_step=step)
        row = dict(kind="control", step=step, action=action.tolist(), success=bool(term),
                   truncated=bool(trunc), dxy_m=info["dxy"], yaw_deg=info["dyaw"],
                   observation_sha256=observation, integration_sha256=array_sha(integration(env, mj)))
        trace_line(trace, row)
        ledger.finish()
        if reference is not None:
            compare_reference(row, reference["controls"][step - 1],
                              ("action", "success", "truncated", "dxy_m", "yaw_deg",
                               "observation_sha256", "integration_sha256"))
        if term or trunc:
            if trunc and step != 1000:
                raise ValueError("diagnostic horizon drift")
            status = "SUCCESS" if term else "TIMEOUT"
            break
    return window, pending, status


def student_state_episodes(env, mj, pose_match, ledger, student, teacher):
    import base64
    import zlib

    from hashlib import sha256

    raw_references = zlib.decompress(base64.b64decode(ledger.spec["reference_rows_zlib_base64"]))
    if sha256(raw_references).hexdigest() != ledger.spec["reference_rows_sha256"]:
        raise ValueError("diagnostic reference row identity differs")
    references = json.loads(raw_references)
    rows = []
    for root in ledger.spec["roots"]:
        result = dict(root_id=root["root_id"], cut_after_executed_control=root["cut_after_executed_control"],
                      fte_replay_status="NOT_RUN", teacher_status="NOT_RUN", failure=None)
        path = ledger.output / f"{root['root_id']}_DIAGNOSTIC_TRACE.jsonl"
        reference = references[root["root_id"]]
        trace_created = False
        try:
            with path.open("x", encoding="utf8") as trace:
                trace_created = True
                ledger.reserve(f"{root['root_id']} reset", resets=1)
                frame, _ = env.reset(seed=root["reset_seed"])
                window, observation = prepare_history(frame, frame, previous_step=0, current_step=0)
                success, dxy, yaw = pose_match(env.model, env.data, "T_sign_anchor", "T_block_anchor",
                                               pos_tol=.015, yaw_tol_deg=5.)
                row = dict(kind="reset", step=0, physical_root_sha256=physical_reset_sha(env),
                           observation_sha256=observation, integration_sha256=array_sha(integration(env, mj)),
                           dxy_m=float(dxy), yaw_deg=float(yaw), initially_successful=bool(success))
                trace_line(trace, row)
                ledger.finish()
                compare_reference(row, reference["reset"], tuple(key for key in row if key != "kind"))
                window, pending, status = diagnostic_advance(
                    env, mj, ledger, student, None, "fte6", window, root["cut_after_executed_control"], trace, reference)
                if status != "CUT_REACHED" or len(pending):
                    raise ValueError("diagnostic cut is terminal or inside an H6 queue")
                rng = QuerySeeds(root["teacher_query_seed"])
                ledger.reserve(f"{root['root_id']} capture", captures=1)
                packet = capture(env, mj, window, pending, binding=ledger.spec["contract_id"],
                                 query_rng=rng.snapshot(), counters=ledger.counts.copy())
                cut_path = ledger.output / f"{root['root_id']}_CUT.npz"
                cut_sha = save(cut_path, packet, max_bytes=ledger.spec["snapshot_cap_bytes"])
                ledger.finish()
                result.update(cut_sha256=cut_sha, physical_root_sha256=row["physical_root_sha256"],
                              cut_input_sha256=json.loads(packet["metadata"].item())["input_sha256"])
                for arm, policy in (("fte6", student), ("ddim25", teacher)):
                    ledger.reserve(f"{root['root_id']} {arm} restore", restores=1)
                    window, pending, metadata = restore(env, mj, load(cut_path, cut_sha),
                                                        binding=ledger.spec["contract_id"])
                    ledger.finish()
                    if len(pending) or env.current_step != root["cut_after_executed_control"]:
                        raise ValueError("restored diagnostic cut has a different clock or action queue")
                    rng.restore(metadata["query_rng"])
                    trace_line(trace, dict(kind="branch", arm=arm, step=env.current_step,
                                           cut_sha256=cut_sha, input_sha256=metadata["input_sha256"]))
                    window, pending, status = diagnostic_advance(
                        env, mj, ledger, policy, rng, arm, window, 1000, trace,
                        reference if arm == "fte6" else None)
                    trace_line(trace, dict(kind="terminal", arm=arm, step=env.current_step, status=status))
                    if arm == "fte6":
                        if status != "TIMEOUT":
                            raise ValueError("FTE diagnostic replay changed the original terminal result")
                        result["fte_replay_status"] = "EXACT_ARCHIVED_REPLAY"
                    else:
                        result.update(teacher_status=status, teacher_last_control=env.current_step)
                    commit(ledger.output / f"{root['root_id']}_DIAGNOSTIC.json", result)
                os.fsync(trace.fileno())
        except Exception as error:
            result["failure"] = dict(type=type(error).__name__)
            if isinstance(error, ReplayMismatch):
                result["failure"]["first_difference"] = error.details
            if result["fte_replay_status"] != "EXACT_ARCHIVED_REPLAY":
                result["fte_replay_status"] = "TECHNICAL_UNKNOWN"
            else:
                result["teacher_status"] = "TECHNICAL_UNKNOWN"
        result["trace_sha256"] = None
        if trace_created:
            try:
                result["trace_sha256"] = digest(path)
            except OSError as error:
                result["trace_digest_error"] = type(error).__name__
                if result["failure"] is None:
                    result["failure"] = dict(type=type(error).__name__, phase="trace_digest")
        result.update(counts_after=ledger.counts.copy(), pending=ledger.pending)
        commit(ledger.output / f"{root['root_id']}_DIAGNOSTIC.json", result)
        rows.append(result)
        if result["failure"] is not None:
            break
    return rows


def run(spec, shard_id, output, env_source, scene, teacher_root, heads_root, absolute_deadline):
    import mujoco
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != spec["accelerator"]:
        raise ValueError("the B01-qualified CUDA backend is required")
    if mujoco.__version__ != "3.3.7" or os.environ.get("MUJOCO_GL") != "egl":
        raise ValueError("the B01-qualified original EGL backend is required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, str(env_source))
    from env_gym_ee import PushT
    from helper import check_xy_pose_match

    ledger = ScreenLedger(output, shard_id, spec, absolute_deadline)
    ledger.guard()
    backend = DDIM25
    if spec.get("teacher_backend") == "cuda_graph_unet":
        from .native_policy import DDIM25Graph
        if spec.get("render_vendor") != "Mesa" or not os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES"):
            raise ValueError("Graph screen requires its qualified Mesa ICD")
        backend = DDIM25Graph
    teacher = backend(teacher_root, heads_root, spec["teacher_files"], spec["head_files"], "cuda:0")
    student = FTE6(teacher_root, heads_root, spec["teacher_files"], spec["head_files"], spec["fte_seed"], "cuda:0",
                   teacher_encoder_tensor_sha=spec["encoder_tensor_sha256"])
    rows, samples = [], []
    env = PushT(scene, max_steps=1000)
    try:
        if env.model.opt.timestep != .002:
            raise ValueError("SO100 timestep drift")
        physical_seen = set()
        if spec.get("diagnostic_type") == "student_state_correction":
            rows = student_state_episodes(env, mujoco, check_xy_pose_match, ledger, student, teacher)
            screen_roots = []
        else:
            screen_roots = [r for r in spec["roots"] if r["shard"] == shard_id]
        for root in screen_roots:
            paired = None
            for arm in root["arm_order"]:
                row, draws = episode(env, mujoco, check_xy_pose_match, ledger, root, arm,
                                     teacher if arm == "ddim25" else student, teacher, paired)
                rows.append(row)
                if draws is not None:
                    samples.append(draws)
                if row["status"] == "TECHNICAL_UNKNOWN":
                    break
                if paired is None:
                    paired = row["physical_root_sha256"]
                    if paired in physical_seen:
                        raise ValueError("duplicate physical root")
                    physical_seen.add(paired)
            if row["status"] == "TECHNICAL_UNKNOWN":
                break  # Preserve the exact partial attempt and untouched cells.
    finally:
        env.close()
    result = dict(contract_id=spec["contract_id"], shard=shard_id, episodes=rows, samples=samples,
                  counts=ledger.counts, pending=ledger.pending, automatic_replay=False,
                  observed_utc=datetime.now(timezone.utc).isoformat())
    commit(output / "SHARD_RESULT.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("shard", type=int, choices=range(1, 7))
    parser.add_argument("output", type=Path)
    parser.add_argument("env_source", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("heads", type=Path)
    parser.add_argument("deadline_monotonic", type=float)
    args = parser.parse_args()
    spec = read(args.spec)
    schema = "ab-b-b02a-graph-frozen-v1" if spec.get("teacher_backend") == "cuda_graph_unet" else "ab-b-b02a-frozen-v1"
    if spec.get("diagnostic_type") == "student_state_correction":
        schema = "ab-b-student-state-frozen-v1"
    if spec["schema"] != schema or spec["execution_enabled"] is not True:
        parser.error("B02a needs an admitted frozen contract")
    args.output.mkdir(exist_ok=False)
    result = run(spec, args.shard, args.output, args.env_source, args.scene, args.teacher, args.heads,
                 args.deadline_monotonic)
    print(json.dumps({k: v for k, v in result.items() if k not in {"episodes", "samples"}}, indent=2))
