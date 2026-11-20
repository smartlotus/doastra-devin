"""Finite native loader/observer rehearsal and frozen-endpoint calibration."""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .b02a_worker import ScreenLedger, WorkStopped, episode, trace_line
from .native_state import integration
from .qualification import array_sha, commit, physical_reset_sha, read
from .serving import prepare_history
from .native_loader import require, validate_roster, load_model, no_elapsed, cached_parity


class NativeLedger(ScreenLedger):
    def __init__(self, *args):
        super().__init__(*args)
        self.counts["native_policy_queries"] = 0
        self.write()

    def reserve(self, label, **increments):
        if increments.get("fte_queries") and not label.startswith("historical batch1"):
            increments["native_policy_queries"] = increments["fte_queries"]
        super().reserve(label, **increments)


def model_mapping(env, mj):
    m = env.model
    result = {key: int(getattr(m, key)) for key in ("nq", "nv", "nbody", "njnt", "ngeom", "nsite")}
    for kind, count, enumeration in (("body", m.nbody, mj.mjtObj.mjOBJ_BODY),
                                      ("joint", m.njnt, mj.mjtObj.mjOBJ_JOINT),
                                      ("geom", m.ngeom, mj.mjtObj.mjOBJ_GEOM),
                                      ("site", m.nsite, mj.mjtObj.mjOBJ_SITE)):
        result[kind+"_names"] = [mj.mj_id2name(m, enumeration, i) for i in range(count)]
    for key in ("jnt_type", "jnt_bodyid", "jnt_qposadr", "jnt_dofadr", "geom_bodyid", "site_bodyid"):
        result[key] = np.asarray(getattr(m, key)).astype(int).tolist()
    return result


def physical_record(env, mj, kind):
    """Copy diagnostics only; no forward/step/render/sensor computation."""
    before = array_sha(integration(env, mj))
    d = env.data
    row = dict(kind=kind, step=int(env.current_step), time=float(d.time),
               before_state_sha256=before, qpos=np.asarray(d.qpos).copy().tolist(),
               qvel=np.asarray(d.qvel).copy().tolist(), body_xpos=np.asarray(d.xpos).copy().tolist(),
               body_xquat=np.asarray(d.xquat).copy().tolist(), site_xpos=np.asarray(d.site_xpos).copy().tolist(),
               contacts=[dict(geom1=int(c.geom1), geom2=int(c.geom2), dist=float(c.dist),
                              pos=np.asarray(c.pos).copy().tolist(), frame=np.asarray(c.frame).copy().tolist())
                         for c in d.contact[:d.ncon]])
    row["after_state_sha256"] = array_sha(integration(env, mj))
    require(row["before_state_sha256"] == row["after_state_sha256"], "diagnostic reader changed native integration")
    return row


class ObservedEnv:
    def __init__(self, env, mj, stream):
        self.env, self.mj, self.stream = env, mj, stream

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *args, **kwargs):
        result = self.env.reset(*args, **kwargs)
        trace_line(self.stream, physical_record(self.env, self.mj, "reset"))
        return result

    def step(self, action):
        result = self.env.step(action)
        trace_line(self.stream, physical_record(self.env, self.mj, "control"))
        return result


def compressed(path):
    from .bottleneck_cloud import file_proof
    target = path.with_suffix(path.suffix+".gz")
    with path.open("rb") as source, gzip.open(target, "xb") as destination:
        shutil.copyfileobj(source, destination)
    return dict(file=target.name, raw_bytes=path.stat().st_size,
                raw_sha256=file_proof(path)["sha256"], compressed=file_proof(target))


def sentinel(env, mj, ledger, spec, output, enabled):
    before = ledger.counts.copy()
    name = "SENTINEL_ON" if enabled else "SENTINEL_OFF"
    observer = output / (name+"_PHYSICS.jsonl")
    action = np.asarray(spec["sentinel_action_m"], dtype=np.float32)
    lo, hi = map(np.asarray, spec["action_bounds_m"])
    require(action.shape == (2,) and np.isfinite(action).all() and np.all((action >= lo) & (action <= hi)),
            "sentinel action is not a fixed legal XY target")
    steps = []
    with observer.open("x", encoding="utf8") as stream:
        runner = ObservedEnv(env, mj, stream) if enabled else env
        ledger.reserve(name+" reset", resets=1)
        frame, _ = runner.reset(seed=spec["engineering_reset_seed"])
        from OpenGL import GL
        device = {key: GL.glGetString(value).decode("utf8") for key, value in
                  (("vendor", GL.GL_VENDOR), ("renderer", GL.GL_RENDERER), ("version", GL.GL_VERSION))}
        require(spec["render_vendor"] in device["vendor"], "native render vendor differs")
        physical = physical_reset_sha(env)
        require(physical == spec["engineering_physical_root_sha256"], "engineering root identity differs")
        ledger.finish()
        window, _ = prepare_history(frame, frame, previous_step=0, current_step=0)
        for step in range(1, 13):
            ledger.reserve(name+" control", controls=1, physics_steps=50)
            frame, _, term, trunc, info = runner.step(action.copy())
            require(term == (info["dxy"] <= .015 and abs(info["dyaw"]) <= 5.) and not trunc,
                    "sentinel native success/horizon differs")
            window, obs = prepare_history(window[-1], frame, previous_step=step-1, current_step=step)
            steps.append(dict(step=step, action=action.tolist(), observation_sha256=obs,
                              integration_sha256=array_sha(integration(env, mj)), success=bool(term)))
            ledger.finish()
    result = dict(status="COMPLETE", observer_enabled=enabled, physical_root_sha256=physical, steps=steps, renderer=device,
                  controls=12, attempts={k: ledger.counts[k]-before[k] for k in before})
    if enabled:
        result["observer"] = compressed(observer)
    commit(output / (name+".json"), result)
    return result


def prefix(env, mj, pose_match, model, endpoint, ledger, spec, output):
    before = ledger.counts.copy()
    result = dict(endpoint_id=endpoint["id"], controls=0, queries=0, status="TECHNICAL_UNKNOWN",
                  classification="ERROR", error=None, steps=[])
    observer = output / (endpoint["id"]+"_PREFIX_PHYSICS.jsonl")
    try:
        with observer.open("x", encoding="utf8") as stream:
            runner = ObservedEnv(env, mj, stream)
            ledger.reserve(endpoint["id"]+" engineering reset", resets=1)
            frame, _ = runner.reset(seed=spec["engineering_reset_seed"])
            physical = physical_reset_sha(env)
            require(physical == spec["engineering_physical_root_sha256"], "policy engineering root differs")
            result["physical_root_sha256"] = physical
            ledger.finish()
            window, obs = prepare_history(frame, frame, previous_step=0, current_step=0)
            success, _, _ = pose_match(env.model, env.data, "T_sign_anchor", "T_block_anchor", pos_tol=.015, yaw_tol_deg=5.)
            result["status"] = "INELIGIBLE_INITIAL" if success else "PREFIX_LIMIT"
            lo, hi = map(np.asarray, spec["action_bounds_m"])
            pending = []
            if not success:
                for step in range(1, 13):
                    if not len(pending):
                        ledger.reserve(endpoint["id"]+" prefix query", fte_queries=1)
                        pending = model.chunk(window)
                        require(pending.dtype == np.float32 and pending.shape == (6, 2) and np.isfinite(pending).all(),
                                "malformed fixed endpoint physical output")
                        result["queries"] += 1
                        result["steps"].append(dict(kind="query", step=step-1, observation_sha256=obs,
                                                    raw=pending.tolist(), raw_sha256=array_sha(pending)))
                        ledger.finish()
                    action, pending = pending[0], pending[1:]
                    if not np.all((action >= lo) & (action <= hi)):
                        result["status"] = "ACTION_OUT_OF_ENVELOPE"
                        result["steps"].append(dict(kind="envelope_refusal", step=step, physical_xy_m=action.tolist()))
                        break
                    ledger.reserve(endpoint["id"]+" prefix control", controls=1, physics_steps=50)
                    frame, _, term, trunc, info = runner.step(action)
                    require(term == (info["dxy"] <= .015 and abs(info["dyaw"]) <= 5.) and not trunc
                            and np.array_equal(action, env.data.mocap_pos[env.mocap_id, :2].astype(np.float32)),
                            "prefix native action/success/horizon differs")
                    window, obs = prepare_history(window[-1], frame, previous_step=step-1, current_step=step)
                    result["controls"] += 1
                    result["steps"].append(dict(kind="control", step=step, action=action.tolist(), success=bool(term),
                                                observation_sha256=obs, integration_sha256=array_sha(integration(env, mj))))
                    ledger.finish()
                    if term:
                        result["status"] = "SUCCESS"
                        break
            result["classification"] = "POLICY_OUTCOME"
    except Exception as error:
        result.update(status="TECHNICAL_UNKNOWN", classification="ERROR",
                      error=dict(type=type(error).__name__, message=str(error)))
    if observer.exists():
        result["observer"] = compressed(observer)
    result["attempts"] = {k: ledger.counts[k]-before[k] for k in before}
    commit(output / (endpoint["id"]+"_PREFIX.json"), result)
    return result


def run(spec, output, env_source, scene, teacher, heads, deadline):
    import mujoco
    import torch
    from .native_policy import FTE6
    from .bottleneck_cloud import file_proof, extract_data, resident_formal_cache, offline_fit
    sys.path.insert(0, str(env_source))
    from env_gym_ee import PushT
    from helper import check_xy_pose_match
    shard = spec.get("active_shard", 1)
    ledger = NativeLedger(output, shard, spec, deadline)
    models = validate_roster(spec["models_manifest"], spec["input_manifest_sha256"])
    selected = spec["shards"][shard-1]["endpoint_ids"]
    require(len(selected) == (4 if spec["mode"] == "qualification" else 1)
            and set(selected) <= {m["id"] for m in models}, "native endpoint shard differs")
    result = dict(contract_id=spec["contract_id"], shard=shard, mode=spec["mode"], status="INCOMPLETE",
                  episodes=[], samples=[], models=[], fits=[], parities=[], sentinels=[], prefixes=[],
                  evaluations=[], physical_roots={}, failure=None, automatic_replay=False)

    def persist():
        result.update(counts=ledger.counts.copy(), pending=ledger.pending)
        commit(output / "SHARD_RESULT.json", result)
        return result

    env = None
    persist()
    try:
        require(torch.cuda.is_available() and torch.cuda.get_device_name(0) == "Tesla T4", "accepted T4 required")
        require(mujoco.__version__ == "3.3.7", "accepted MuJoCo version required")
        library = Path(mujoco.__file__).parent / "libmujoco.so.3.3.7"
        require(file_proof(library)["sha256"] == spec["mujoco_library_sha256"]
                and os.environ.get("MUJOCO_GL") == "egl", "native library/EGL identity differs")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        ledger.guard()
        reference = FTE6(teacher, heads, spec["teacher_files"], spec["head_files"], 6101, "cuda:0",
                         teacher_encoder_tensor_sha=spec["encoder_tensor_sha256"])
        candidates = [p for p in Path("/kaggle/input").rglob("AB_B_BOTTLENECK_INPUT.json")
                      if file_proof(p)["sha256"] == spec["input_manifest_sha256"]]
        require(len(candidates) == 1, "historical input identity differs")
        manifest_path, = candidates
        manifest = read(manifest_path)
        stats_path = manifest_path.parent / "ACTION_STATS.json"
        require(file_proof(stats_path) == manifest["action_stats"], "normalization input pin differs")
        stats = read(stats_path)["action"]
        minimum = np.asarray(stats["min"], dtype=np.float32)
        require(np.array_equal(minimum, reference.minimum)
                and np.array_equal(np.asarray(stats["max"], dtype=np.float32)-minimum, reference.span),
                "native and cached action normalization differs")
        hook = reference.model.rgb_encoder.backbone.register_forward_pre_hook(lambda *_: ledger.guard())
        try:
            data, train, diagnostic, frames, extracted = extract_data(reference, manifest, manifest_path.parent, output, deadline)
        finally:
            hook.remove()
        expected = spec["expected_feature_extraction"]
        require(all(extracted[k] == expected[k] for k in ("tensor_shapes", "tensor_sha256", "train_windows",
                    "diagnostic_windows", "learner_fields", "teacher_queries", "new_controls"))
                and sha256(json.dumps(list(zip(extracted["roots"], extracted["anchors"])), separators=(",", ":")).encode()).hexdigest()
                == expected["roots_anchors_sha256"], "historical feature order/bytes differs")
        data = resident_formal_cache(data, reference.device, output, deadline)
        env = PushT(scene, max_steps=1000)
        require(env.model.opt.timestep == .002 and env.max_steps == 1000, "native clock/horizon differs")
        mapping = model_mapping(env, mujoco)
        commit(output / "PHYSICS_MODEL_MAP.json", mapping)
        if spec["mode"] == "qualification":
            result["sentinels"] = [sentinel(env, mujoco, ledger, spec, output, enabled) for enabled in (False, True)]
            require(result["sentinels"][0]["steps"] == result["sentinels"][1]["steps"],
                    "observer off/on sentinel execution differs")
            persist()
        for source in spec["models_manifest"]["sources"]:
            for endpoint in source["models"]:
                if endpoint["id"] not in selected:
                    continue
                ledger.guard()
                model, loaded = load_model(reference, source, endpoint, "/kaggle/input", output, ledger.guard)
                result["models"].append(loaded)
                fit = offline_fit(model, data, train, ledger.guard, batch_size=16)
                require(no_elapsed(fit) == no_elapsed(endpoint["final_fit"]), "restored full historical fit differs")
                result["fits"].append(dict(endpoint_id=endpoint["id"], fit=fit))
                result["parities"].append(dict(endpoint_id=endpoint["id"], **cached_parity(model, data, frames, ledger)))
                persist()
                if spec["mode"] == "qualification":
                    row = prefix(env, mujoco, check_xy_pose_match, model, endpoint, ledger, spec, output)
                    result["prefixes"].append(row)
                    persist()
                    require(row["classification"] == "POLICY_OUTCOME", "loader/policy prefix failed technically")
                else:
                    expected_roots = spec.get("expected_paired_roots", {})
                    for root in spec["evaluation_roots"]:
                        ledger.guard()
                        execution = dict(id=endpoint["id"]+"__"+root["id"], reset_seed=root["reset_seed"], draw_at_step=None)
                        observer = output / (execution["id"]+"_PHYSICS.jsonl")
                        with observer.open("x", encoding="utf8") as stream:
                            runner = ObservedEnv(env, mujoco, stream)
                            row, _ = episode(runner, mujoco, check_xy_pose_match, ledger, execution, "fte6", model,
                                             None, expected_roots.get(root["id"]))
                        trace = output / (execution["id"]+"_fte6_TRACE.jsonl")
                        trace_proof = compressed(trace)
                        row.update(endpoint_id=endpoint["id"], evaluation_root_id=root["id"], reset_seed=root["reset_seed"],
                                   observer=compressed(observer), trace_file=trace_proof["file"], compressed_trace=trace_proof["compressed"])
                        result["evaluations"].append(row)
                        physical = row["physical_root_sha256"]
                        if physical is not None:
                            require(physical not in result["physical_roots"].values(), "different roots share physical state")
                            result["physical_roots"][root["id"]] = physical
                        persist()
                        require(row["status"] != "TECHNICAL_UNKNOWN", "formal native technical boundary")
                del model
                torch.cuda.empty_cache()
        ledger.guard()
        result["status"] = "NATIVE_LOADER_OBSERVER_QUALIFICATION_PASS" if spec["mode"] == "qualification" else "COMPLETE"
    except Exception as error:
        result["status"] = "PAUSED" if isinstance(error, (TimeoutError, WorkStopped)) else "TECHNICAL_UNKNOWN"
        result["failure"] = dict(type=type(error).__name__, message=str(error))
    finally:
        if env is not None:
            env.close()
    return persist()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("spec", "output", "env_source", "scene", "teacher", "heads"):
        cli.add_argument(name, type=Path)
    cli.add_argument("deadline", type=float)
    args = cli.parse_args()
    spec = read(args.spec)
    require(spec["execution_enabled"] is True and spec["mode"] in ("qualification", "formal"), "frozen native scope required")
    args.output.mkdir(exist_ok=False)
    result = run(spec, args.output, args.env_source, args.scene, args.teacher, args.heads, args.deadline)
    print(json.dumps(dict(status=result["status"], counts=result["counts"])), flush=True)
