"""Bounded development episodes, including step-level pause/resume evidence."""
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import time
import zipfile

from .specs import TaskSpec
from .storage import ROOT, atomic_write, canonical, digest, file_hash, identity, inside, read_json, verify_assets, write_json
from .runtime import Blocked, RunLock, archive_dead_worker_lock, preflight, should_stop, stop_path
from .telemetry import progress, durable_elapsed


def packed(arrays):
    import numpy as np
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def append_state(history, env, observation):
    truth = asdict(env.truth())
    for key, value in truth.items():
        history.setdefault(key, []).append(value)
    history.setdefault("time", []).append(env.step_count / env.spec.control_hz)
    for key, value in observation.items():
        history.setdefault(key, []).append(value.copy())


def save_progress(path, env, expert, history, elapsed):
    import numpy as np
    state_type = env.mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(env.mj.mj_stateSize(env.model, state_type))
    env.mj.mj_getState(env.model, env.data, state, state_type)
    meta = {"step": env.step_count, "seed": env.seed, "target": env.target.tolist(),
            "goal": env.model.body_pos[env.goal_body].tolist(), "tracker": env.tracker.state(),
            "expert": {"phase": expert.phase, "ticks": expert.ticks,
                       "grasp_xy": None if expert.grasp_xy is None else expert.grasp_xy.tolist()},
            "elapsed": elapsed}
    arrays = {"h_" + k: np.asarray(v) for k, v in history.items()}
    arrays.update(simulator_state=state, metadata=np.asarray(canonical(meta)))
    atomic_write(path, packed(arrays), replace=True)


def restore_progress(path, env, expert):
    import numpy as np
    with np.load(path, allow_pickle=False) as blob:
        meta = json.loads(str(blob["metadata"]))
        env.reset(meta["seed"])
        env.model.body_pos[env.goal_body] = meta["goal"]
        env.mj.mj_setState(env.model, env.data, blob["simulator_state"], env.mj.mjtState.mjSTATE_INTEGRATION)
        env.mj.mj_forward(env.model, env.data)
        env.step_count = meta["step"]
        env.target = np.array(meta["target"])
        for key, value in meta["tracker"].items():
            setattr(env.tracker, key, value)
        for key, value in meta["expert"].items():
            setattr(expert, key, np.array(value) if key == "grasp_xy" and value is not None else value)
        history = {k[2:]: list(blob[k]) for k in blob.files if k.startswith("h_")}
    return history, meta["elapsed"]


def reset_for_profile(env, seed, profile):
    """Use a frozen expert-only x displacement without changing the task contract."""
    if profile == "default":
        return env.reset(seed)
    import numpy as np
    rng = np.random.default_rng(seed)
    if profile == "c3_x_offset_v1":
        object_xy = np.asarray([0.24, 0.]) + rng.uniform(-0.008, 0.008, 2)
        original_goal_xy = np.asarray([0.24, 0.065]) + rng.uniform(-0.008, 0.008, 2)
        sign = 1 if seed % 2 == 0 else -1
        goal_xy = np.asarray([object_xy[0] + sign * 0.030, original_goal_xy[1]])
        return env.reset(seed, object_xy=object_xy, goal_xy=goal_xy)
    if profile == "m1_transport_v1":
        # Single factor vs c3_x_offset_v1: only the signed x displacement grows,
        # and only toward -x. Run _001 measured the +x carrying boundary: every
        # goal_x >= 0.2816 failed mid-transport (IK residual) and _002 showed the
        # boundary is radial (sqrt(gx^2+gy^2) ~ 0.2865, goal_y-dependent), so +x
        # keeps the proven c3 value 0.030 while -x (10/10 successful up to 0.060)
        # carries the enlargement. Object xy, goal y and the draw order stay
        # identical to the c3 profile for the same seed.
        object_xy = np.asarray([0.24, 0.]) + rng.uniform(-0.008, 0.008, 2)
        original_goal_xy = np.asarray([0.24, 0.065]) + rng.uniform(-0.008, 0.008, 2)
        sign = 1 if seed % 2 == 0 else -1
        d = 0.030 if sign == 1 else rng.uniform(0.050, 0.060)
        goal_xy = np.asarray([object_xy[0] + sign * d, original_goal_xy[1]])
        return env.reset(seed, object_xy=object_xy, goal_xy=goal_xy)
    raise ValueError("Unknown expert reset profile")


def verify_episode(directory, manifest):
    import numpy as np
    receipt = read_json(directory / "episode.json")
    if receipt["identity"] != manifest["identity_hash"]:
        raise ValueError("Episode identity drift")
    trace = directory / "trace.npz"
    if file_hash(trace) != receipt["trace_sha256"]:
        raise ValueError("Trace checksum mismatch")
    with np.load(trace, allow_pickle=False) as blob:
        n = receipt["steps"]
        from .specs import SuccessTracker, Truth
        expected = {"action", "phase", "time", "observation.state", *Truth.__dataclass_fields__}
        diagnostics = set()
        horizon = manifest['identity'].get('execution_action_steps')
        if horizon is not None:
            diagnostics = {'query_offset', 'select_action_seconds'}
            expected.update(diagnostics)
        if 'placement_feedback' in manifest['identity']:
            diagnostics.update({'proposed_action', 'feedback_ee_xy', 'feedback_override', 'feedback_release_candidate'})
            expected.update(diagnostics)
        optional = set()
        if manifest['identity'].get('attempt_provenance'):
            # Per-attempt arrays are per accepted step; rejected_action is a one-row record and only appears when a step was refused.
            diagnostics.update({'raw_policy_action', 'accepted_target_margin_mm'})
            expected.update(diagnostics)
            optional = {'rejected_action'}
        elif {'raw_policy_action', 'accepted_target_margin_mm', 'rejected_action'} & set(blob.files):
            raise ValueError("Trace schema mismatch")
        if manifest['identity'].get('terminal_residual'):
            # One applied residual delta per accepted step; its absence must mean the arm had no head.
            diagnostics.update({'residual_delta'})
            expected.update(diagnostics)
        elif 'residual_delta' in blob.files:
            raise ValueError("Trace schema mismatch")
        if manifest["identity"]["render"]:
            expected.update({"observation.images.cam_top", "observation.images.cam_side"})
        if set(blob.files) - optional != expected:
            raise ValueError("Trace schema mismatch")
        if blob["action"].shape != (n, 4):
            raise ValueError("Action shape mismatch")
        if 'residual_delta' in blob.files:
            bound = float(manifest['identity']['terminal_residual']['contract']['delta_max'])
            if blob['residual_delta'].shape != (n, 3):
                raise ValueError("Residual delta shape mismatch")
            if (np.abs(blob['residual_delta']) > bound + 1e-9).any():
                raise ValueError("Residual delta exceeds the frozen bound")
        if (np.abs(blob["action"]) > 1).any():
            raise ValueError("Action outside normalized range")
        if blob["observation.state"].shape != (n + 1, 6):
            raise ValueError("Observation/action alignment mismatch")
        for k in blob.files:
            if k == 'rejected_action':
                if blob[k].shape != (1, 4):
                    raise ValueError("Rejected action record shape mismatch")
                continue
            if len(blob[k]) != (n if k in {"action", "phase", *diagnostics} else n + 1):
                raise ValueError(f"Trace time alignment mismatch: {k}")
            if k == "phase":
                continue
            if not np.isfinite(blob[k]).all():
                raise ValueError(f"Nonfinite trace field: {k}")
        if horizon is not None:
            np.testing.assert_array_equal(blob['query_offset'], np.arange(n) % horizon)
            if (blob['select_action_seconds'] < 0).any():
                raise ValueError('Invalid inference duration')
            cost = receipt['inference']
            extra_queries = cost['uncommitted_chunk_queries']
            extra_seconds = cost['uncommitted_select_action_seconds']
            if type(extra_queries) is not int or extra_queries not in (0, 1) or not np.isfinite(extra_seconds) or extra_seconds < 0:
                raise ValueError('Invalid uncommitted inference cost')
            if receipt['error'] is None and (extra_queries or extra_seconds > 1e-12):
                raise ValueError('Unexpected uncommitted inference cost')
            if cost['execution_steps'] != horizon or cost['chunk_queries'] != int((blob['query_offset'] == 0).sum()) + extra_queries:
                raise ValueError('Inference query count mismatch')
            if not np.isclose(cost['select_action_seconds'], float(blob['select_action_seconds'].sum()) + extra_seconds, rtol=1e-12, atol=1e-12):
                raise ValueError('Inference cost mismatch')
        if 'placement_feedback' in manifest['identity']:
            from .placement_feedback import verify_feedback_trace
            if blob['proposed_action'].shape != (n, 4) or blob['feedback_ee_xy'].shape != (n, 2):
                raise ValueError('Feedback shape mismatch')
            if verify_feedback_trace(blob, manifest['identity']) != receipt['feedback_overrides']:
                raise ValueError('Feedback override count mismatch')
        np.testing.assert_allclose(blob["time"], np.arange(n + 1) / manifest["identity"]["spec"]["control_hz"], rtol=0, atol=1e-12)
        for key in ("object_pose", "goal_pose", "ee_pose"):
            if blob[key].shape != (n + 1, 7):
                raise ValueError(f"Pose shape mismatch: {key}")
        if manifest["identity"]["render"]:
            size = manifest["identity"]["spec"]["image_size"]
            for key in ("observation.images.cam_top", "observation.images.cam_side"):
                if blob[key].shape != (n + 1, size, size, 3) or blob[key].dtype != np.uint8:
                    raise ValueError("Invalid RGB payload")
        tracker = SuccessTracker(TaskSpec(**manifest["identity"]["spec"]))
        for i in range(1, n + 1):
            tracker.update(Truth(**{k: blob[k][i] for k in Truth.__dataclass_fields__}))
        if tracker.success != receipt["success"]:
            raise ValueError("Success does not match raw trace")
        if tracker.lifted != receipt["lifted"] or receipt["source"] != manifest["identity"].get("source", "simulation_expert"):
            raise ValueError("Episode provenance/outcome mismatch")
        if receipt["termination"] not in ("success", "timeout", "technical_failure", "policy_failure"):
            raise ValueError("Unknown termination")
        if (receipt["termination"] == "success") != bool(receipt["success"]):
            raise ValueError("Termination/success mismatch")
        if receipt["termination"] == "timeout" and n != manifest["identity"]["spec"]["max_steps"]:
            raise ValueError("Early timeout")
    return receipt


def report(run):
    run = inside(run)
    manifest = read_json(run / "manifest.json")
    if digest(manifest["identity"]) != manifest["identity_hash"]:
        raise ValueError("Manifest identity checksum mismatch")
    if (run / "source.zip").exists() and file_hash(run / "source.zip") != manifest["source_archive_sha256"]:
        raise ValueError("Frozen source archive checksum mismatch")
    episode_root = run / "episodes"
    expected_dirs = {f"{i:03d}" for i in range(len(manifest["seeds"]))}
    if episode_root.exists() and any(p.name not in expected_dirs for p in episode_root.iterdir()):
        raise ValueError("Unexpected or incomplete episode commit")
    rows = []
    for index, seed in enumerate(manifest["seeds"]):
        directory = run / "episodes" / f"{index:03d}"
        if directory.exists():
            row = verify_episode(directory, manifest)
            if row["seed"] != seed or row["index"] != index:
                raise ValueError("Episode schedule drift")
            rows.append(row)
    return {"run": str(run), "purpose": manifest["identity"]["purpose"], "expected": len(manifest["seeds"]),
            "complete": len(rows), "successes": sum(r["success"] for r in rows),
            "technical_failures": sum(r["termination"] == "technical_failure" for r in rows),
            "rendered": manifest["identity"]["render"], "episodes": rows}


def rehearse(run, spec=None, *, seeds=None, render=False, resume=False,
             pause_after=None, max_seconds=120, clear_stop=False, purpose="development_only",
             resource_scope="shared_project", reset_profile="default", initial_recipes=None):
    import numpy as np
    import psutil
    from .env import CubeEnv
    from .expert import ScriptedExpert
    run = inside(run)
    if purpose not in ("development_only", "research"):
        raise ValueError("Unknown collection purpose")
    # Pure purpose/profile guards run before the root-path check so that
    # contract refusals are path-independent and testable with probe paths.
    spec = spec or TaskSpec()
    if resource_scope not in ("shared_project", "manipulation_lab") or reset_profile not in ("default", "c3_x_offset_v1", "m1_transport_v1"):
        raise ValueError("Unknown expert resource scope/reset profile")
    if reset_profile != "default" and spec.task != "cube_place":
        raise ValueError("C3 reset profile requires development CubePlace collection")
    if purpose == "research" and reset_profile not in ("default", "m1_transport_v1"):
        # The M1 transport profile is the only expert-validated enlargement
        # (20/20 in m1_transport_20260925_003); the exposure ladder is the one
        # approved research collection that uses it.
        raise ValueError("Research collection is restricted to the M1 transport profile")
    allowed = ROOT / (".runtime/rehearsals" if purpose == "development_only" else "runs/expert")
    if allowed not in run.parents:
        raise ValueError("Expert run outside its profile root")
    seeds = list(range(10)) if seeds is None else list(seeds)
    if initial_recipes is not None and (reset_profile != 'default' or [r['seed'] for r in initial_recipes] != seeds):
        raise ValueError('Frozen expert home recipe schedule mismatch')
    if not 1 <= len(seeds) <= (20 if purpose == "development_only" else 1000) or len(set(seeds)) != len(seeds) or any(type(x) is not int or x < 0 for x in seeds):
        raise ValueError("Invalid expert seed schedule/budget")
    if not 1 <= max_seconds <= (600 if purpose == "development_only" else 86400):
        raise ValueError("Expert time budget exceeds profile")
    if pause_after is not None and (type(pause_after) is not int or pause_after < 1):
        raise ValueError("pause_after must be a positive step count")
    verify_assets()
    current = identity(spec, render)
    current["purpose"] = purpose
    if initial_recipes is not None:
        current['initial_recipes_sha256'] = digest(initial_recipes)
    if resource_scope != "shared_project":
        current["resource_scope"] = resource_scope
    if reset_profile != "default":
        current["reset_profile"] = reset_profile
    if resume:
        previous = read_json(run / "manifest.json")
        if (previous["identity"] != current or previous["seeds"] != seeds or previous["max_seconds"] != max_seconds
                or file_hash(run / "source.zip") != previous["source_archive_sha256"]):
            raise ValueError("Frozen collection identity/schedule/budget/source mismatch")
        archive_dead_worker_lock(run)
    with RunLock(run):
        if resume:
            manifest = read_json(run / "manifest.json")
            if (manifest["identity"] != current or manifest["seeds"] != seeds or manifest["max_seconds"] != max_seconds
                    or file_hash(run / "source.zip") != manifest["source_archive_sha256"]):
                raise ValueError("Frozen collection identity/schedule/budget/source mismatch")
            if clear_stop and stop_path(run).exists():
                stop_path(run).unlink()  # Explicit resume clears only this run's marker.
            preflight(render=render, scope=resource_scope, run=run)
        else:
            ownership = preflight(render=render, scope=resource_scope, run=run)
            run.mkdir(parents=True, exist_ok=False)
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as out:
                for relative in current["files"]:
                    out.write(ROOT / relative, relative)
            atomic_write(run / "source.zip", archive.getvalue())
            manifest = {"identity": current, "identity_hash": digest(current), "seeds": seeds,
                        "max_seconds": max_seconds, "preflight": ownership,
                        "source_archive_sha256": file_hash(run / "source.zip")}
            write_json(run / "manifest.json", manifest)
        if os.name == "nt":
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        meter = run / "elapsed.json"
        used = durable_elapsed(run)
        session_start = time.monotonic()
        successes = failures = 0
        progress(run, "collect", "RUNNING", 0, len(seeds), elapsed=used, budget=max_seconds)
        try:
            for index, seed in enumerate(seeds):
                directory = run / "episodes" / f"{index:03d}"
                if directory.exists():
                    existing = verify_episode(directory, manifest)
                    successes += int(existing["success"])
                    failures += int(not existing["success"])
                    continue
                if should_stop(run, scope=resource_scope) or used + time.monotonic() - session_start >= max_seconds:
                    break
                progress(run, "collect", "RUNNING", index, len(seeds), elapsed=used + time.monotonic() - session_start,
                         budget=max_seconds, seed=seed, episode_step=0, episode_limit=spec.max_steps)
                checkpoint = run / f"checkpoint_{index:03d}.npz"
                with CubeEnv(spec, render=render) as env:
                    expert = ScriptedExpert(spec)
                    history = {"action": [], "phase": []}
                    episode_elapsed = 0.
                    if checkpoint.exists():
                        history, episode_elapsed = restore_progress(checkpoint, env, expert)
                    else:
                        append_state(history, env, reset_for_profile(env, seed, reset_profile))
                    reset_receipt = None
                    if initial_recipes is not None:
                        initial_path = run / f'initial_state_{index:03d}.json'
                        recipe = next(r for r in initial_recipes if r['seed'] == seed)
                        if checkpoint.exists():
                            reset_receipt = read_json(initial_path)
                            if reset_receipt['recipe_sha256'] != digest(recipe) or digest(reset_receipt['state']) != reset_receipt['settled_state_sha256']:
                                raise ValueError('Expert initial-state recovery receipt changed')
                        else:
                            from .cubeplace_initial_state import verify_reset
                            reset_receipt = verify_reset(env, recipe)
                            if initial_path.exists():
                                if read_json(initial_path) != reset_receipt:
                                    raise ValueError('Expert repeated reset differs from original initial state')
                            else:
                                write_json(initial_path, reset_receipt)
                    episode_start = time.monotonic()
                    error = None
                    while not env.tracker.success and env.step_count < spec.max_steps:
                        if should_stop(run, scope=resource_scope) or used + time.monotonic() - session_start >= max_seconds:
                            break
                        action = expert.action(env.truth(), env.target)
                        try:
                            obs, _, _, _, info = env.step(action)
                        except (ValueError, RuntimeError) as exc:
                            error = f"{type(exc).__name__}: {exc}"
                            break
                        history["action"].append(action.copy())
                        history["phase"].append(expert.phase)
                        append_state(history, env, obs)
                        if env.step_count % 10 == 0:
                            save_progress(checkpoint, env, expert, history, episode_elapsed + time.monotonic() - episode_start)
                            write_json(meter, {"seconds": used + time.monotonic() - session_start}, replace=True)
                            progress(run, "collect", "RUNNING", index, len(seeds), elapsed=used + time.monotonic() - session_start,
                                     budget=max_seconds, seed=seed, episode_step=env.step_count,
                                     episode_limit=spec.max_steps, phase=expert.phase, successes=successes, failures=failures)
                        if pause_after is not None and env.step_count == pause_after:
                            write_json(stop_path(run), {"reason": "development recovery probe"})
                    duration = episode_elapsed + time.monotonic() - episode_start
                    save_progress(checkpoint, env, expert, history, duration)
                    done = env.tracker.success or env.step_count >= spec.max_steps or error is not None
                    if not done:
                        break
                    arrays = {k: np.asarray(v) for k, v in history.items()}
                    arrays["action"] = arrays["action"].reshape(-1, 4)
                    trace = packed(arrays)
                    staging = run / "episodes" / f".pending-{index:03d}"
                    if staging.exists():
                        raise Blocked(f"Interrupted commit requires inspection: {staging}")
                    staging.mkdir(parents=True)
                    atomic_write(staging / "trace.npz", trace)
                    row = {"index": index, "seed": seed, "identity": manifest["identity_hash"],
                           "source": "simulation_expert", "steps": env.step_count,
                           "success": bool(env.tracker.success), "lifted": bool(env.tracker.lifted),
                           "termination": "technical_failure" if error else "success" if env.tracker.success else "timeout",
                           "error": error, "seconds": duration, "final_phase": expert.phase,
                           "trace_sha256": file_hash(staging / "trace.npz")}
                    if reset_receipt is not None:
                        row['initial_state'] = reset_receipt
                    write_json(staging / "episode.json", row)
                    verify_episode(staging, manifest)
                    staging.rename(directory)
                    successes += int(row["success"])
                    failures += int(not row["success"])
                    progress(run, "collect", "RUNNING", index + 1, len(seeds), elapsed=used + time.monotonic() - session_start,
                             budget=max_seconds, successes=successes, failures=failures)
                    print(canonical(row), flush=True)
        except Exception as exc:
            progress(run, "collect", "FAILED", index, len(seeds), elapsed=used + time.monotonic() - session_start,
                     budget=max_seconds, error=str(exc))
            write_json(run / "FAILURE.json", {"type": type(exc).__name__, "message": str(exc),
                                               "complete": False}, replace=True)
            raise
        finally:
            write_json(meter, {"seconds": used + time.monotonic() - session_start}, replace=True)
        result = report(run)
        result["paused"] = should_stop(run, scope=resource_scope)
        result["budget_exhausted"] = read_json(meter)["seconds"] >= max_seconds
        write_json(run / "STATUS.json", result, replace=True)
        status = "COMPLETE" if result["complete"] == result["expected"] else "PAUSED" if result["paused"] else "BUDGET_EXHAUSTED"
        progress(run, "collect", status, result["complete"], result["expected"], elapsed=read_json(meter)["seconds"],
                 budget=max_seconds, successes=result["successes"], failures=result["complete"] - result["successes"],
                 technical_failures=result["technical_failures"])
        return result
