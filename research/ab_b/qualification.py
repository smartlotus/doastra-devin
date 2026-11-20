"""Eight bound SO100 cuts, exact H6 continuation, and cross-process STOP."""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .native_policy import DDIM25, FTE6, QuerySeeds
from .native_state import capture, integration, load, restore, save
from .serving import CAMERAS, executed_absolute_xy, prepare_history


EMPTY = np.empty((0, 2), dtype=np.float32)
PAUSED = 75


def read(path):
    return json.loads(path.read_bytes())


def commit(path, value):
    tmp = path.with_suffix(".part")
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def array_sha(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def physical_reset_sha(env):
    # Same identity as original retained P1, so exposed-root exclusions are comparable.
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


class Ledger:
    def __init__(self, root, spec, resume):
        self.root, self.spec = root, spec
        self.path = root / "BUDGET.json"
        if resume:
            self.counts = read(self.path)
            if self.counts["run_id"] != spec["run_id"] or self.counts["pending"] is not None:
                raise ValueError("unknown or foreign work cannot resume")
        else:
            if self.path.exists():
                raise FileExistsError("qualification already has a writer or committed prefix")
            self.counts = dict(run_id=spec["run_id"], controls=84, physics_steps=4200,
                               resets=0, renders=0, restores=0, teacher_queries=0, teacher_nfe=0,
                               fte_queries=0, optimizer_updates=0, pending=None)
            commit(self.path, self.counts)

    def guard(self):
        if time.monotonic() > self.spec["deadline_monotonic"]:
            raise TimeoutError("active qualification deadline")
        if shutil.disk_usage(self.root).free < self.spec["min_free_bytes"]:
            raise RuntimeError("qualification disk reserve")
        if (self.root / "STOP.json").exists():
            raise RuntimeError("scoped STOP before the next reserved operation")

    def reserve(self, operation, **charges):
        self.guard()
        if self.counts["pending"] is not None:
            raise RuntimeError("unreconciled previous operation")
        for key, increment in charges.items():
            if self.counts[key] + increment > self.spec["limits"][key]:
                raise RuntimeError(f"budget exhausted for {key}")
        for key, increment in charges.items():
            self.counts[key] += increment
        self.counts["pending"] = operation
        commit(self.path, self.counts)

    def completed(self):
        self.counts["pending"] = None
        commit(self.path, self.counts)

    def save_native(self, path, packet):
        used = sum(p.stat().st_size for p in self.root.iterdir() if p.is_file())
        # Reserve room for trace JSON and final receipts before allocating a checkpoint.
        return save(path, packet, max_bytes=self.spec["evidence_cap_bytes"] - used - 4 * 1024**2)


def advance(env, mj, ledger, policy, rng, arm, window, pending, steps, prefix=None):
    rows = [] if prefix is None else list(prefix)
    lower, upper = ledger.spec["action_bounds_m"]
    for _ in range(steps):
        ledger.guard()
        query = None
        if not len(pending):
            is_teacher = arm == "ddim25"
            charges = {"teacher_queries": 1, "teacher_nfe": 25} if is_teacher else {"fte_queries": 1}
            ledger.reserve(f"{arm} query at {env.current_step}", **charges)
            seed = rng.next() if is_teacher else None
            raw = policy.raw_chunk(window, seed) if is_teacher else policy.chunk(window)
            pending = executed_absolute_xy(arm, raw, lower_m=lower, upper_m=upper)
            query = {"seed": seed, "raw": raw.tolist(), "raw_sha256": array_sha(raw),
                     "served_sha256": array_sha(pending), "step": env.current_step}
            ledger.completed()
        action, pending = pending[0], pending[1:]
        ledger.reserve(f"control {env.current_step + 1}", controls=1, physics_steps=50, renders=1)
        frame, _, term, trunc, info = env.step(action)
        if term != (info["dxy"] <= .015 and abs(info["dyaw"]) <= 5.0):
            raise ValueError("native SO100 terminal predicate mismatch")
        if not np.array_equal(env.data.mocap_pos[env.mocap_id, :2].astype(np.float32), action):
            raise ValueError("native mocap target differs from the actual H6 lane")
        window, view = prepare_history(window[-1], frame, previous_step=env.current_step - 1,
                                       current_step=env.current_step)
        rows.append(dict(step=env.current_step, observation_sha256=view, integration_sha256=array_sha(integration(env, mj)),
                         action=action.tolist(), query=query, dxy_m=info["dxy"], yaw_deg=info["dyaw"],
                         success=bool(term), truncated=bool(trunc)))
        ledger.completed()
        if term or trunc:
            pending = EMPTY
            break
    return rows, window, pending


def capture_cut(env, mj, ledger, case, seen):
    ledger.reserve("reset", resets=1, renders=1)
    frame, _ = env.reset(seed=case["reset_seed"])
    root_sha = physical_reset_sha(env)
    if root_sha in seen or root_sha in ledger.spec["forbidden_reset_sha256"]:
        raise ValueError("engineering reset collides with an opened physical root")
    for name in CAMERAS:
        if np.std(frame[name]) < 5:
            raise ValueError("blank camera at SO100 root")
    if np.array_equal(frame["cam_top"], frame["cam_side"]):
        raise ValueError("SO100 cameras are duplicates")
    ledger.completed()
    seen.add(root_sha)
    history = [frame, frame]
    action = np.asarray(ledger.spec["capture_xy_m"], dtype=np.float32)
    for _ in range(6):
        ledger.reserve("capture control", controls=1, physics_steps=50, renders=1)
        observation, _, term, trunc, _ = env.step(action)
        if term or trunc:
            raise ValueError("registered cut became terminal during capture")
        history = [history[-1], observation]
        ledger.completed()
    cut = capture(env, mj, history, EMPTY, binding=ledger.spec["run_id"],
                  query_rng=case["query_seed"], counters=ledger.counts.copy())
    path = ledger.root / f"CASE_{case['id']}_CUT.npz"
    checksum = ledger.save_native(path, cut)
    return path, checksum, root_sha


def restore_counted(env, mj, ledger, path, checksum, rng):
    ledger.reserve("native restore and fresh render", restores=1, renders=1)
    window, pending, metadata = restore(env, mj, load(path, checksum), binding=ledger.spec["run_id"])
    if rng is not None:
        rng.restore(metadata["query_rng"])
    ledger.completed()
    return window, pending, metadata


def stop_on_boundary(env, mj, ledger, case, rng, window, pending, prefix):
    root, spec = ledger.root, ledger.spec
    if len(prefix) != 3 or len(pending) != 3:
        raise ValueError("pause probe did not reach the registered partial H6 boundary")
    commit(root / "PAUSE_READY.json", {"run_id": spec["run_id"], "case": case["id"], "step": env.current_step})
    request = root / "STOP.json"
    deadline = min(spec["deadline_monotonic"], time.monotonic() + 45)
    while not request.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("independent controller did not issue STOP")
        time.sleep(.25)
    stop = read(request)
    if stop["run_id"] != spec["run_id"] or stop["case"] != case["id"] or stop["step"] != env.current_step:
        raise ValueError("foreign STOP request")
    mid = capture(env, mj, window, pending, binding=spec["run_id"], query_rng=rng.snapshot(),
                  counters=ledger.counts.copy())
    path = root / "PAUSED_NATIVE.npz"
    checksum = ledger.save_native(path, mid)
    commit(root / "PAUSED.json", dict(run_id=spec["run_id"], case=case["id"], step=env.current_step,
                                     checkpoint_sha256=checksum, pending_actions=3, prefix=prefix,
                                     counts=ledger.counts.copy(), request=stop, worker_pid=os.getpid()))
    return PAUSED


def main(spec, run_dir, env_source, scene, teacher, heads, resume):
    import torch
    import mujoco

    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != spec["accelerator"]:
        raise RuntimeError("the frozen T4 runtime is required")
    if mujoco.__version__ != "3.3.7" or os.environ.get("MUJOCO_GL") != "egl":
        raise RuntimeError("the frozen native rendering backend is required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, str(env_source))
    from env_gym_ee import PushT

    ledger = Ledger(run_dir, spec, resume)
    results, seen = [], set()
    policy, policy_key = None, None
    for case in spec["cases"]:
        ledger.guard()
        key = case["fte_seed"] if case["arm"] == "fte6" else "ddim25"
        if policy_key != key:
            policy = None
            gc.collect()
            torch.cuda.empty_cache()
            if key == "ddim25":
                policy = DDIM25(teacher, heads, spec["teacher_files"], spec["head_files"], "cuda:0")
            else:
                policy = FTE6(teacher, heads, spec["teacher_files"], spec["head_files"], key, "cuda:0",
                              teacher_encoder_tensor_sha=spec["encoder_tensor_sha256"])
            policy_key = key
        env = PushT(scene, max_steps=1000)
        try:
            if env.model.opt.timestep != .002:
                raise ValueError("original SO100 substep duration changed")
            rng = QuerySeeds(case["query_seed"]) if case["arm"] == "ddim25" else None
            if case["id"] == 1 and resume:
                paused = read(run_dir / "PAUSED.json")
                reference = read(run_dir / "CASE_1_REFERENCE.json")
                if paused["counts"] != ledger.counts or paused["worker_pid"] == os.getpid():
                    raise ValueError("resume counters or child identity changed")
                window, pending, meta = restore_counted(env, mujoco, ledger, run_dir / "PAUSED_NATIVE.npz",
                                                        paused["checkpoint_sha256"], rng)
                if meta["counters"] != paused["counts"] or len(pending) != paused["pending_actions"]:
                    raise ValueError("partial H6 and counters do not match STOP boundary")
                root_sha, cut_sha = reference["physical_root_sha256"], reference["cut_sha256"]
                seen.add(root_sha)
                expected = reference["trace"]
                observed, _, _ = advance(env, mujoco, ledger, policy, rng, case["arm"], window, pending,
                                         spec["branch_controls"] - len(paused["prefix"]), paused["prefix"])
            else:
                cut, cut_sha, root_sha = capture_cut(env, mujoco, ledger, case, seen)
                window, pending, _ = restore_counted(env, mujoco, ledger, cut, cut_sha, rng)
                expected, _, _ = advance(env, mujoco, ledger, policy, rng, case["arm"], window, pending,
                                         spec["branch_controls"])
                commit(run_dir / f"CASE_{case['id']}_REFERENCE.json",
                       dict(physical_root_sha256=root_sha, cut_sha256=cut_sha, trace=expected))
                window, pending, _ = restore_counted(env, mujoco, ledger, cut, cut_sha, rng)
                if case["id"] == 1:
                    prefix, window, pending = advance(env, mujoco, ledger, policy, rng, case["arm"], window, pending, 3)
                    return stop_on_boundary(env, mujoco, ledger, case, rng, window, pending, prefix)
                observed, _, _ = advance(env, mujoco, ledger, policy, rng, case["arm"], window, pending,
                                         spec["branch_controls"])
            commit(run_dir / f"CASE_{case['id']}_OBSERVED.json", {"trace": observed})
            if expected != observed:
                raise ValueError(f"same-runtime action, observation, terminal or native parity failed for case {case['id']}")
            queries = sum(row["query"] is not None for row in expected)
            if queries < 1 or (case["id"] == 1 and queries < 2):
                raise ValueError("qualification did not exercise enough post-restore queries")
            results.append(dict(case=case["id"], policy=case["arm"], fte_seed=case["fte_seed"],
                                physical_root_sha256=root_sha, cut_sha256=cut_sha,
                                compared_controls=len(expected), queries_each_branch=queries,
                                external_stop_resume=case["id"] == 1))
        finally:
            env.close()
    if len(results) != 8 or len(seen) != 8:
        raise ValueError("not all registered roots are accounted for")
    commit(run_dir / "MATRIX.json", dict(status="B01_EIGHT_CUT_NATIVE_PARITY_PASS", counts=ledger.counts,
                                         cases=results, torch=str(torch.__version__),
                                         accelerator=torch.cuda.get_device_name(0), renderer="egl"))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("env_source", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("heads", type=Path)
    parser.add_argument("phase", choices=("start", "resume"))
    args = parser.parse_args()
    raise SystemExit(main(read(args.spec), args.run_dir, args.env_source, args.scene,
                          args.teacher, args.heads, args.phase == "resume"))
