"""Frozen, paired, visual-policy closed-loop evaluation; no expert fallbacks."""
from dataclasses import asdict, replace
import shutil
import time

import numpy as np

from .dataset import FEATURES, TASK_REFERENCE_CONTRACTS, normalize, verify_dataset
from .learning import TrainSpec, load_checkpoint, model, seed_all, runtime_identity
from .runner import append_state, packed, verify_episode
from .runtime import (RunLock, archive_dead_worker_lock, preflight,
                     require_dedicated_gpu, should_stop, stop_path)
from .specs import TaskSpec
from .storage import ROOT, archive_sources, atomic_write, digest, file_hash, identity, inside, read_json, write_json
from .telemetry import progress, durable_elapsed


def conditions(radius=.01):
    if not 0 < radius <= .02:
        raise ValueError("Development spatial radius must be <=20 mm")
    return [{"id": "home", "kind": "home", "delta": [0., 0.]},
            *[{"id": f"joint_{axis}_{sign}", "kind": "joint", "delta": [sign * radius if axis == "x" else 0., sign * radius if axis == "y" else 0.]}
              for axis in ("x", "y") for sign in (-1, 1)]]


def evaluate(run, checkpoint, seeds, *, spatial=False, resume=False, max_seconds=600, purpose="development_only", initial_recipes=None,
             execution_steps=None, disk_floor_bytes=None, placement_feedback=None, attempt_provenance=False,
             terminal_residual=None):
    import torch
    from .env import CubeEnv
    run, checkpoint = inside(run), inside(checkpoint)
    if purpose not in ("development_only", "research"):
        raise ValueError("Unknown evaluation purpose")
    root = ROOT / (".runtime/evaluation" if purpose == "development_only" else "runs/evaluation")
    if root not in run.parents:
        raise ValueError("Evaluation profile root mismatch")
    seeds = list(seeds)
    if initial_recipes is not None and (spatial or [r['seed'] for r in initial_recipes] != seeds):
        raise ValueError('Frozen home recipe schedule mismatch')
    if not 1 <= len(seeds) <= (20 if purpose == "development_only" else 1000) or len(seeds) != len(set(seeds)) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Invalid evaluation seed schedule")
    if not 1 <= max_seconds <= (600 if purpose == "development_only" else 86400):
        raise ValueError("Evaluation time budget exceeds profile")
    state = load_checkpoint(checkpoint)
    spec = TaskSpec(**state["task_spec"])
    train_spec = TrainSpec(**state["train_spec"])
    if execution_steps is not None and (type(execution_steps) is not int or not 1 <= execution_steps <= train_spec.chunk_size):
        raise ValueError('Execution steps must be an integer within the frozen chunk')
    if disk_floor_bytes is not None and (type(disk_floor_bytes) is not int or disk_floor_bytes < 1):
        raise ValueError('Invalid disk safety floor')
    deployment_spec = replace(train_spec, action_steps=execution_steps) if execution_steps is not None else train_spec
    if placement_feedback is not None:
        from .placement_feedback import validate
        placement_feedback = validate(placement_feedback)
        if execution_steps != 4 or spatial or train_spec.task_reference != 'goal_position_v1':
            raise ValueError('P02 preserves H4 home execution and the existing reset goal')
    if terminal_residual is not None:
        from .terminal_residual import load_head, validate as validate_residual
        if placement_feedback is not None:
            raise ValueError('A learned residual arm must be unassisted: the analytical corrector cannot be attached')
        if execution_steps != 4 or spatial or train_spec.task_reference != 'goal_position_v1':
            raise ValueError('P2 preserves H4 home execution and the existing reset goal')
        head, head_receipt = load_head(inside(terminal_residual), torch=torch)
        if head_receipt['base_checkpoint_sha256'] != file_hash(checkpoint / 'state.pt'):
            raise ValueError('Residual head was trained against a different student checkpoint than this arm')
        residual_config = validate_residual(head_receipt['spec'])
        from .ee_fk import EeSiteFK
        from .terminal_residual import workspace_bounds
        residual_fk = EeSiteFK(spec)
        residual_floor_z = float(workspace_bounds()[0][2])
    if purpose == "research" and train_spec.purpose != "research":
        raise ValueError("Development checkpoint cannot enter research evaluation")
    verification_partitions = ("train", "validation") if train_spec.train_subset_manifest is not None or train_spec.control_memory is not None else None
    bundle = verify_dataset(state["dataset"], partitions=verification_partitions)
    if file_hash(ROOT / "src/manipulation_lab/env.py") != bundle["task_contract"]["environment"]:
        raise ValueError("Evaluation environment differs from training-data contract")
    if set(seeds) & {r["seed"] for r in bundle["attempts"]}:
        raise ValueError("Evaluation reset leakage from source demonstrations")
    grid = conditions() if spatial else conditions()[:1]
    jobs = [{"index": i, "seed": seed, "condition": c} for i, (c, seed) in enumerate((c, seed) for c in grid for seed in seeds)]
    gpu = require_dedicated_gpu(train_spec.device)
    ident = identity(spec, True)
    ident["purpose"] = purpose
    ident.update(source="student_act", checkpoint_sha256=file_hash(checkpoint / "state.pt"),
                 checkpoint_path=str(checkpoint), training_identity=state["identity"],
                 checkpoint_receipt_sha256=file_hash(checkpoint / "checkpoint.json"), runtime=runtime_identity(),
                 train_step=state["step"], conditions=grid, max_seconds=max_seconds, gpu=gpu,
                 action_transform="denormalize_then_clip_to_minus1_plus1; no expert or workspace projection")
    manifest = {"identity": ident, "identity_hash": digest(ident), "seeds": [j["seed"] for j in jobs], "jobs": jobs}
    if execution_steps is not None:
        ident['execution_action_steps'] = execution_steps
        ident['checkpoint_training_action_steps'] = train_spec.action_steps
        manifest['identity_hash'] = digest(ident)
    if disk_floor_bytes is not None:
        ident['disk_floor_bytes'] = disk_floor_bytes
        manifest['identity_hash'] = digest(ident)
    if initial_recipes is not None:
        ident['initial_recipes_sha256'] = digest(initial_recipes)
        manifest['identity_hash'] = digest(ident)
    if placement_feedback is not None:
        ident['placement_feedback'] = placement_feedback
        if placement_feedback['mode'] != 'baseline':
            ident['source'] = 'student_act_with_analytical_feedback'
        ident['action_transform'] += '; bounded analytical joint-FK/known-goal feedback; not unassisted student'
        manifest['identity_hash'] = digest(ident)
    if attempt_provenance:
        ident['attempt_provenance'] = 'doastra-cubeplace-action-attempt-v1'
        manifest['identity_hash'] = digest(ident)
    if terminal_residual is not None:
        ident['terminal_residual'] = {'schema': head_receipt['schema'], 'head_sha256': head_receipt['sha256'],
                                      'head_step': head_receipt['step'], 'training_identity': head_receipt['training_identity'],
                                      'contract': residual_config, 'feature_names': head_receipt['feature_names'],
                                      'permitted_features': head_receipt['permitted_features']}
        ident['source'] = 'student_act_with_learned_terminal_residual'
        ident['action_transform'] += ('; learned terminal residual on kinematic channels only, re-clipped to [-1,1]; '
                                      'no analytical corrector; unassisted trained student with an offline-supervised head')
        manifest['identity_hash'] = digest(ident)
    if resume:
        saved = read_json(run / "manifest.json")
        source_hash = saved.pop("source_archive_sha256")
        if saved != manifest or file_hash(run / "source.zip") != source_hash:
            raise ValueError("Evaluation identity drift")
        archive_dead_worker_lock(run)
    with RunLock(run):
        if resume:
            saved = read_json(run / "manifest.json")
            source_hash = saved.pop("source_archive_sha256")
            if saved != manifest or file_hash(run / "source.zip") != source_hash:
                raise ValueError("Evaluation identity drift")
            previous = eval_report(run)
            if previous["complete"]:
                return previous
            if stop_path(run).exists():
                stop_path(run).unlink()
        else:
            preflight(render=True, scope=train_spec.resource_scope, run=run)
            run.mkdir(parents=True, exist_ok=False)
            write_json(run / "manifest.json", {**manifest, "source_archive_sha256": archive_sources(run, ident)})
        if resume:
            preflight(render=True, scope=train_spec.resource_scope, run=run)
        meter = run / "elapsed.json"
        used = durable_elapsed(run)
        start = time.monotonic()
        progress(run, "evaluate", "LOADING", 0, len(jobs), elapsed=used, budget=max_seconds)
        policy = None
        disk_wait = False
        successes = failures = 0
        try:
            for job in jobs:
                dest = run / "episodes" / f"{job['index']:03d}"
                if dest.exists():
                    existing = verify_episode(dest, manifest)
                    successes += int(existing["success"])
                    failures += int(not existing["success"])
                    continue
                if should_stop(run, scope=train_spec.resource_scope) or used + time.monotonic() - start >= max_seconds:
                    break
                if disk_floor_bytes is not None and shutil.disk_usage(run).free < disk_floor_bytes:
                    disk_wait = True
                    break
                if policy is None:
                    policy = model(deployment_spec, spec.image_size)
                    policy.load_state_dict(state["model"])
                    policy.eval()
                seed_all(job["seed"] + 1000000)
                policy.reset()
                history = {"action": [], "phase": []}
                if execution_steps is not None:
                    history.update(query_offset=[], select_action_seconds=[])
                if placement_feedback is not None:
                    history.update(proposed_action=[], feedback_ee_xy=[], feedback_override=[], feedback_release_candidate=[])
                if attempt_provenance:
                    from .attempt_capture import capture_attempt, workspace_margin
                    history.update(raw_policy_action=[], accepted_target_margin_mm=[], rejected_action=[])
                if terminal_residual is not None:
                    from .attempt_capture import INITIAL_TARGET
                    from .terminal_residual import CommandMemory, apply_delta, features
                    history.update(residual_delta=[])
                    residual_memory = CommandMemory(start_target=INITIAL_TARGET, max_delta=spec.max_delta,
                                                    closed_min_steps=residual_config['closed_min_steps'],
                                                    commanded_lift_m=residual_config['commanded_lift_m'])
                residual_seconds = 0.0
                terminal_attempt = None
                error, clips = None, 0
                attempted_queries = 0
                attempted_select_seconds = 0.
                exhausted = False
                with CubeEnv(spec, render=True) as env:
                    progress(run, "evaluate", "RUNNING", job["index"], len(jobs),
                             elapsed=used + time.monotonic() - start, budget=max_seconds,
                             seed=job["seed"], condition=job["condition"]["id"], episode_step=0, episode_limit=spec.max_steps)
                    obs = env.reset(job["seed"])
                    reset_receipt = None
                    if initial_recipes is not None:
                        from .cubeplace_initial_state import verify_reset
                        reset_receipt = verify_reset(env, next(r for r in initial_recipes if r['seed'] == job['seed']))
                    from .control_memory import ControlMemory
                    memory = (ControlMemory(train_spec.control_memory, max_delta=spec.max_delta)
                              if train_spec.control_memory is not None else None)
                    if job["condition"]["kind"] == "joint":
                        truth = env.truth()
                        delta = np.array(job["condition"]["delta"])
                        obs = env.reset(job["seed"], object_xy=np.array(truth.object_pose[:2]) + delta,
                                        goal_xy=np.array(truth.goal_pose[:2]) + delta)
                    append_state(history, env, obs)
                    reference = TASK_REFERENCE_CONTRACTS.get(train_spec.task_reference)
                    episode_geometry = None
                    feedback = None
                    if placement_feedback is not None:
                        from .placement_feedback import PlacementFeedback
                        from .ee_fk import EeSiteFK
                        feedback = PlacementFeedback(placement_feedback, max_delta=spec.max_delta, fk=EeSiteFK(spec))
                    if reference is not None:
                        # Scene-read planar positions, captured once at reset so the channel stays
                        # the episode constant the training contract recorded; env.py (the frozen
                        # environment contract in every bundle) is untouched.
                        episode_geometry = {
                            "initial_goal": np.asarray(env.model.body_pos[env.goal_body][:2], dtype=np.float32),
                            "initial_object": np.asarray(env.truth().object_pose[:2], dtype=np.float32)}
                    while env.step_count < spec.max_steps and not env.tracker.success:
                        if disk_floor_bytes is not None and shutil.disk_usage(run).free < disk_floor_bytes:
                            disk_wait = exhausted = True
                            break
                        if should_stop(run, scope=train_spec.resource_scope) or used + time.monotonic() - start >= max_seconds:
                            exhausted = True
                            break
                        batch = {"observation.state": torch.as_tensor(obs["observation.state"][None].copy(), device=train_spec.device)}
                        for key in FEATURES[1:3]:
                            batch[key] = torch.as_tensor(obs[key].transpose(2, 0, 1)[None].copy(), device=train_spec.device)
                        if reference is not None:
                            state_vector = np.concatenate(
                                [np.asarray(obs["observation.state"], dtype=np.float32),
                                 *[episode_geometry[name][:width] for name, width in
                                   reference.get("row_fields", (("initial_goal", 2),))]])
                            batch["observation.state"] = torch.as_tensor(state_vector[None].copy(),
                                                                       device=train_spec.device)
                        with torch.no_grad():
                            normalized = normalize(batch, state["stats"], reference)
                            if memory is not None:
                                from .control_memory import append_channels
                                normalized = append_channels(normalized, memory.channel()[None])
                            query_start = time.perf_counter()
                            prediction = policy.select_action(normalized)[0].cpu().numpy()
                            select_seconds = time.perf_counter() - query_start
                            attempted_queries += int(env.step_count % deployment_spec.action_steps == 0)
                            attempted_select_seconds += select_seconds
                        raw = prediction * np.array(state["stats"]["action"]["std"]) + np.array(state["stats"]["action"]["mean"])
                        if not np.isfinite(raw).all():
                            error = "nonfinite_policy_action"
                            break
                        clips += int((np.abs(raw) > 1).any())
                        action = np.clip(raw, -1, 1)
                        proposed = action.copy()
                        residual_delta = np.zeros(3)
                        if terminal_residual is not None:
                            started = time.perf_counter()
                            with torch.no_grad():
                                vector = features(joint_fk_xyz=residual_fk.site_xyz(obs['observation.state']),
                                                   goal_xy=episode_geometry['initial_goal'],
                                                   target_xyz=residual_memory.target_xyz, command=action,
                                                   queue_offset=env.step_count % execution_steps,
                                                   carry_seen=residual_memory.carry_seen, floor_z=residual_floor_z)
                                residual_delta = head(torch.as_tensor(vector[None], dtype=torch.float32))[0].cpu().numpy()
                            action, residual_delta = apply_delta(action, residual_delta,
                                                                  delta_max=residual_config['delta_max'])
                            residual_seconds += time.perf_counter() - started
                        if feedback is not None:
                            action, feedback_info = feedback.apply(proposed, obs['observation.state'], episode_geometry['initial_goal'])
                        attempt_step = env.step_count if attempt_provenance else None
                        target_before = env.target.copy() if attempt_provenance else None
                        try:
                            obs, _, _, _, _ = env.step(action)
                        except ValueError as exc:
                            error = str(exc)
                            if attempt_provenance:
                                terminal_attempt = capture_attempt(step=attempt_step, raw_model_action=raw,
                                    post_clip_pre_feedback_action=proposed, executed_candidate_action=action,
                                    control_target_before=target_before, max_delta=spec.max_delta,
                                    accepted=False, rejection_reason=error)
                                history['rejected_action'].append(action)
                            break
                        if attempt_provenance:
                            history['raw_policy_action'].append(raw)
                            history['accepted_target_margin_mm'].append(
                                float(workspace_margin(target_before + action[:3] * spec.max_delta).min()) * 1000.0)
                        if terminal_residual is not None:
                            history['residual_delta'].append(residual_delta)
                            residual_memory.commit(action)
                        if memory is not None:
                            memory.commit(action)
                        if feedback is not None:
                            feedback.commit(action, feedback_info)
                            history['proposed_action'].append(proposed)
                            history['feedback_ee_xy'].append(feedback_info['ee_xy'])
                            history['feedback_override'].append(feedback_info['override'])
                            history['feedback_release_candidate'].append(feedback_info['release_candidate'])
                        history["action"].append(action)
                        history["phase"].append("student_act")
                        if execution_steps is not None:
                            history['query_offset'].append((env.step_count - 1) % execution_steps)
                            history['select_action_seconds'].append(select_seconds)
                        append_state(history, env, obs)
                        if env.step_count % 10 == 0:
                            progress(run, "evaluate", "RUNNING", job["index"], len(jobs),
                                     elapsed=used + time.monotonic() - start, budget=max_seconds, seed=job["seed"],
                                     condition=job["condition"]["id"], episode_step=env.step_count, episode_limit=spec.max_steps,
                                     successes=successes, failures=failures)
                    if disk_floor_bytes is not None and shutil.disk_usage(run).free < disk_floor_bytes:
                        disk_wait = exhausted = True
                    if exhausted:
                        arrays = {k: np.asarray(v) for k, v in history.items()}
                        if attempt_provenance and arrays['rejected_action'].size == 0:
                            # Key presence must mean a rejection was really captured, so no reader can be misled.
                            arrays.pop('rejected_action')
                        arrays["action"] = arrays["action"].reshape(-1, 4)
                        if feedback is not None:
                            arrays['proposed_action'] = arrays['proposed_action'].reshape(-1, 4)
                            arrays['feedback_ee_xy'] = arrays['feedback_ee_xy'].reshape(-1, 2)
                        if terminal_residual is not None:
                            arrays['residual_delta'] = arrays['residual_delta'].reshape(-1, 3)
                        partial = run / f"budget_partial_{job['index']:03d}.npz"
                        if partial.exists():
                            atomic_write(run / 'partial_history' / f"{partial.stem}_{time.time_ns()}.npz", partial.read_bytes())
                        atomic_write(partial, packed(arrays), replace=True)
                        break  # Account as incomplete; never convert a budget stop into policy failure.
                    staging = run / "episodes" / f".pending-{job['index']:03d}"
                    staging.mkdir(parents=True, exist_ok=False)
                    arrays = {k: np.asarray(v) for k, v in history.items()}
                    if attempt_provenance and arrays['rejected_action'].size == 0:
                        # Key presence must mean a rejection was really captured, so no reader can be misled.
                        arrays.pop('rejected_action')
                    arrays["action"] = arrays["action"].reshape(-1, 4)
                    if feedback is not None:
                        arrays['proposed_action'] = arrays['proposed_action'].reshape(-1, 4)
                        arrays['feedback_ee_xy'] = arrays['feedback_ee_xy'].reshape(-1, 2)
                    if terminal_residual is not None:
                        arrays['residual_delta'] = arrays['residual_delta'].reshape(-1, 3)
                    atomic_write(staging / "trace.npz", packed(arrays))
                    record = {"index": job["index"], "seed": job["seed"], "condition": job["condition"],
                              "identity": manifest["identity_hash"], "source": ident['source'], "steps": env.step_count,                              "success": bool(env.tracker.success), "lifted": bool(env.tracker.lifted),
                              "termination": "success" if env.tracker.success else "policy_failure" if error else "timeout",
                              "error": error, "clipped_actions": clips, "trace_sha256": file_hash(staging / "trace.npz")}
                    if attempt_provenance:
                        record['attempted_steps'] = int(env.step_count) + (1 if terminal_attempt else 0)
                        record['terminal_attempt'] = terminal_attempt
                        record['accepted_target_min_margin_mm'] = (round(min(arrays['accepted_target_margin_mm']), 4)
                            if len(arrays['accepted_target_margin_mm']) else None)
                    if reset_receipt is not None:
                        record['initial_state'] = reset_receipt
                    if feedback is not None:
                        record['feedback_overrides'] = feedback.overrides
                    if terminal_residual is not None:
                        deltas = arrays['residual_delta']
                        record['residual'] = {'steps': int(len(deltas)),
                                              'applied_steps': int((np.abs(deltas).max(axis=1) > 0).sum()) if len(deltas) else 0,
                                              'max_abs_delta': round(float(np.abs(deltas).max()), 6) if len(deltas) else 0.0,
                                              'mean_abs_delta': round(float(np.abs(deltas).mean()), 6) if len(deltas) else 0.0,
                                              'head_seconds': round(residual_seconds, 6),
                                              'delta_max': residual_config['delta_max']}
                    if execution_steps is not None:
                        offsets = arrays['query_offset']
                        record['inference'] = {'execution_steps': execution_steps,
                            'chunk_queries': attempted_queries,
                            'uncommitted_chunk_queries': attempted_queries - int((offsets == 0).sum()),
                            'select_action_seconds': attempted_select_seconds,
                            'uncommitted_select_action_seconds': max(0., attempted_select_seconds - float(arrays['select_action_seconds'].sum())),
                            'timing_scope': 'select_action through CPU materialization; excludes image preparation and physics'}
                    write_json(staging / "episode.json", record)
                    verify_episode(staging, manifest)
                    staging.rename(dest)
                    successes += int(record["success"])
                    failures += int(not record["success"])
                    progress(run, "evaluate", "RUNNING", job["index"] + 1, len(jobs), elapsed=used + time.monotonic() - start,
                             budget=max_seconds, successes=successes, failures=failures)
                    print(f"ACT eval {job['index'] + 1}/{len(jobs)}: {record['termination']}", flush=True)
                write_json(meter, {"seconds": used + time.monotonic() - start}, replace=True)
        except Exception as exc:
            progress(run, "evaluate", "FAILED", job["index"], len(jobs), elapsed=used + time.monotonic() - start,
                     budget=max_seconds, error=str(exc))
            write_json(run / "FAILURE.json", {"type": type(exc).__name__, "message": str(exc)}, replace=True)
            raise
        finally:
            write_json(meter, {"seconds": used + time.monotonic() - start}, replace=True)
        result = eval_report(run)
        if disk_wait:
            result['pause_reason'] = 'disk_free_below_frozen_floor'
        write_json(run / "EVALUATION_REPORT.json", result, replace=True)
        progress(run, "evaluate", "COMPLETE" if result["complete"] else "PAUSED" if disk_wait or should_stop(run, scope=train_spec.resource_scope) else "BUDGET_EXHAUSTED",
                 result["completed"], result["planned"], elapsed=read_json(meter)["seconds"], budget=max_seconds,
                 pause_reason=result.get('pause_reason'),
                 successes=sum(c["successes"] for c in result["conditions"].values()),
                 failures=sum(c["count"] - c["successes"] for c in result["conditions"].values()))
        return result


def eval_report(run):
    run = inside(run)
    manifest = read_json(run / "manifest.json")
    if digest(manifest["identity"]) != manifest["identity_hash"]:
        raise ValueError("Evaluation manifest checksum mismatch")
    if "source_archive_sha256" in manifest and file_hash(run / "source.zip") != manifest["source_archive_sha256"]:
        raise ValueError("Evaluation archive changed")
    rows = []
    expected = {f"{j['index']:03d}" for j in manifest["jobs"]}
    if (run / "episodes").exists() and any(p.name not in expected for p in (run / "episodes").iterdir()):
        raise ValueError("Unexpected evaluation episode")
    for job in manifest["jobs"]:
        path = run / "episodes" / f"{job['index']:03d}"
        if path.exists():
            row = verify_episode(path, manifest)
            if row["seed"] != job["seed"] or row["condition"] != job["condition"]:
                raise ValueError("Evaluation schedule mismatch")
            rows.append(row)
    by_condition = {}
    for c in manifest["identity"]["conditions"]:
        selected = [r for r in rows if r["condition"]["id"] == c["id"]]
        by_condition[c["id"]] = {"count": len(selected), "successes": sum(r["success"] for r in selected),
                                   "policy_failures": sum(r["termination"] == "policy_failure" for r in selected)}
    home = {r["seed"]: r for r in rows if r["condition"]["id"] == "home"}
    paired = {}
    for c in manifest["identity"]["conditions"][1:]:
        other = {r["seed"]: r for r in rows if r["condition"]["id"] == c["id"]}
        common = sorted(home.keys() & other.keys())
        paired[c["id"]] = {"paired_n": len(common), "difference_pp":
                           100 * sum(int(other[s]["success"]) - int(home[s]["success"]) for s in common) / len(common) if common else None}
    return {"run": str(run), "purpose": manifest["identity"]["purpose"], "planned": len(manifest["jobs"]), "completed": len(rows),
            "complete": len(rows) == len(manifest["jobs"]), "conditions": by_condition, "paired_vs_home": paired,
            "claim": "Finite development-grid response; not an architecture/generalization conclusion"}


def compare(before, after):
    before, after = inside(before), inside(after)
    left, right = read_json(before / "manifest.json"), read_json(after / "manifest.json")
    for key in ("training_identity", "conditions", "spec", "action_transform"):
        if left["identity"][key] != right["identity"][key]:
            raise ValueError(f"Unpaired evaluation contract: {key}")
    if left["jobs"] != right["jobs"]:
        raise ValueError("Evaluation reset schedules differ")
    a, b = eval_report(before), eval_report(after)
    if not a["complete"] or not b["complete"]:
        raise ValueError("Complete paired evaluations required")
    contrasts = {}
    for c in left["identity"]["conditions"]:
        gains = losses = n = 0
        for job in left["jobs"]:
            if job["condition"]["id"] != c["id"]:
                continue
            x = read_json(before / "episodes" / f"{job['index']:03d}" / "episode.json")["success"]
            y = read_json(after / "episodes" / f"{job['index']:03d}" / "episode.json")["success"]
            gains += int(y and not x)
            losses += int(x and not y)
            n += 1
        contrasts[c["id"]] = {"n": n, "gains": gains, "losses": losses,
                               "difference_pp": 100 * (gains - losses) / n,
                               "before": a["conditions"][c["id"]], "after": b["conditions"][c["id"]]}
    return {"before": str(before), "after": str(after), "contrasts": contrasts,
            "purpose": left["identity"]["purpose"], "learning_claim": "requires closed-loop improvement; lower loss alone is insufficient"}
