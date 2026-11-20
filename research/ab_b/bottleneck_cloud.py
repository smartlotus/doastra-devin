"""Cloud-only historical feature extraction and bounded bottleneck qualification."""
from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from .qualification import commit, read


def file_proof(path):
    with path.open("rb") as stream:
        return dict(bytes=path.stat().st_size, sha256=file_digest(stream, "sha256").hexdigest())


def extract_data(reference, manifest, input_root, output, deadline):
    import torch
    from .native_policy import _conditioning
    from .serving import STATE_NAMES

    features, states, labels, roots, partitions, anchors = [], [], [], [], [], []
    captured = []
    handle = reference.model.rgb_encoder.backbone.register_forward_hook(
        lambda module, args, result: captured.append(result.detach().cpu().clone()))
    started = time.monotonic()
    first_frames = None
    try:
        for row in manifest["episodes"]:
            if time.monotonic() >= deadline:
                raise TimeoutError("historical feature extraction deadline")
            path = input_root / row["file"]
            if file_proof(path) != {key: row[key] for key in ("bytes", "sha256")}:
                raise ValueError("mounted historical episode bytes differ")
            with np.load(path, allow_pickle=False) as source:
                # Original privileged diagnostic fields stay outside learner arrays.
                top, side = source["cam_top"], source["cam_side"]
                joints, actions = source["joint_state"], source["action_xy"]
                if top.shape != side.shape or top.shape != (row["steps"] + 1, 224, 224, 3):
                    raise ValueError("mounted RGB shape differs")
                for camera, array in (("cam_top", top), ("cam_side", side)):
                    digest = sha256()
                    for index in row["selected_frame_indices"]:
                        digest.update(np.ascontiguousarray(array[index]).tobytes())
                    if digest.hexdigest() != row["selected_cameras"][camera]["selected_frame_sha256"]:
                        raise ValueError("mounted selected RGB frames differ")
                target = np.asarray(actions[:row["h6_windows"] * 6], dtype=np.float32).reshape(-1, 6, 2)
                if sha256(target.tobytes()).hexdigest() != row["executed_h6_label_sha256"]:
                    raise ValueError("mounted executed labels differ")
                for window, anchor in enumerate(range(0, row["h6_windows"] * 6, 6)):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("historical feature extraction deadline")
                    frame_pair = []
                    for index in (max(0, anchor - 1), anchor):
                        frame = dict(cam_top=top[index], cam_side=side[index])
                        frame.update(zip(STATE_NAMES, joints[index], strict=True))
                        frame_pair.append(frame)
                    if first_frames is None:
                        first_frames = frame_pair
                    captured.clear()
                    with torch.no_grad():
                        condition = _conditioning(reference.model, reference.pre, reference.features,
                                                  frame_pair, reference.device)
                    if len(captured) != 1 or captured[0].shape[:2] != (4, 512):
                        raise ValueError("original shared backbone feature ABI differs")
                    features.append(captured[0].reshape(2, 2, *captured[0].shape[1:]))
                    states.append(condition.reshape(2, 133)[:, :5].detach().cpu().clone())
                    labels.append(torch.from_numpy(target[window].copy()))
                    roots.append(row["ancestor"])
                    partitions.append(row["partition"])
                    anchors.append(anchor)
    finally:
        handle.remove()
    data = dict(features=torch.stack(features), states=torch.stack(states), labels=torch.stack(labels))
    train = [i for i, name in enumerate(partitions) if name == "train"]
    diagnostic = [i for i, name in enumerate(partitions) if name == "validation"]
    if (len(train), len(diagnostic)) != (945, 223):
        raise ValueError("mounted feature partition differs")
    receipt = dict(status="HISTORICAL_FEATURES_EXTRACTED", tensor_shapes={k: list(v.shape) for k, v in data.items()},
                   tensor_sha256={k: sha256(v.contiguous().numpy().tobytes()).hexdigest() for k, v in data.items()},
                   train_windows=len(train), diagnostic_windows=len(diagnostic), roots=roots, anchors=anchors,
                   learner_fields=manifest["learner_fields"], elapsed_seconds=time.monotonic() - started,
                   teacher_queries=0, new_controls=0)
    commit(output / "FEATURE_EXTRACTION.json", receipt)
    return data, train, diagnostic, first_frames, receipt


def training_state_matches(first, second):
    import torch
    if isinstance(first, torch.Tensor):
        return isinstance(second, torch.Tensor) and torch.equal(first, second)
    if isinstance(first, dict):
        return isinstance(second, dict) and first.keys() == second.keys() and all(
            training_state_matches(value, second[key]) for key, value in first.items())
    if isinstance(first, (tuple, list)):
        return type(first) is type(second) and len(first) == len(second) and all(
            training_state_matches(a, b) for a, b in zip(first, second))
    if isinstance(first, np.ndarray):
        return isinstance(second, np.ndarray) and np.array_equal(first, second)
    return first == second


def qualify(reference, data, train, frames, spec, output, deadline, ledger):
    import torch
    from .bottleneck_model import ARMS, BottleneckModel
    from .bottleneck_training import train_endpoint
    from .native_policy import _conditioning

    started = time.monotonic()
    models = {arm: BottleneckModel(reference, arm, spec["engineering_seed"]) for arm in ARMS}

    def chunk(model):
        ledger.reserve("qualification policy chunk", fte_queries=1)
        result = model.chunk(frames)
        ledger.finish()
        return result

    def training(model, destination, **options):
        original = model.forward_cached

        def counted(features, states):
            if ledger.pending is not None:
                ledger.finish()
            ledger.reserve("qualification optimizer attempt", optimizer_updates=1)
            return original(features, states)

        model.forward_cached = counted
        try:
            result = train_endpoint(model, small, list(range(32)), destination, identity,
                                    total_updates=6, deadline=deadline, checkpoint_every=3, **options)
            if ledger.pending is not None:
                ledger.finish()
            return result
        finally:
            model.forward_cached = original

    sample = {key: value[:1].to(reference.device) for key, value in data.items()}
    with torch.no_grad():
        original = _conditioning(reference.model, reference.pre, reference.features, frames, reference.device)
        base = models["FTE256"].condition_from_backbone(sample["features"], sample["states"])
        visual = models["FTE256-V"].condition_from_backbone(sample["features"], sample["states"])
        if not torch.equal(original, base) or not torch.equal(base, visual):
            raise ValueError("real GPU zero-adapter or cached conditioning parity differs")
        if not np.array_equal(chunk(models["FTE256"]), chunk(models["FTE256-V"])):
            raise ValueError("real GPU zero-adapter action parity differs")
    timings = {}
    for arm, model in models.items():
        for _ in range(3):
            chunk(model)
        measured = []
        for _ in range(10):
            torch.cuda.synchronize()
            start = time.monotonic()
            chunk(model)
            torch.cuda.synchronize()
            measured.append(time.monotonic() - start)
        timings[arm] = dict(trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                            whole_model_parameters=sum(p.numel() for p in model.parameters()),
                            query_seconds=measured)

    small = {key: value[:32].to(reference.device) for key, value in data.items()}
    identity = dict(contract_id=spec["contract_id"], input_sha256=spec["input_manifest_sha256"],
                    arm="FTE256-V", seed=spec["engineering_seed"])
    continuous = models.pop("FTE256-V")
    resumed = BottleneckModel(reference, "FTE256-V", spec["engineering_seed"])
    a = training(continuous, output / "continuous")
    stop = output / "ENGINEERING_STOP"
    original_forward = resumed.forward_cached
    forward_calls = 0

    def pause_after_three(features, states):
        nonlocal forward_calls
        value = original_forward(features, states)
        forward_calls += 1
        if forward_calls == 3:
            stop.write_text("bounded training pause after update three\n", encoding="utf8")
        return value

    resumed.forward_cached = pause_after_three
    b = training(resumed, output / "resumed", stop_path=stop)
    resumed.forward_cached = original_forward
    if b["status"] != "PAUSED" or b["step"] != 3:
        raise ValueError("scoped training STOP was not honored")
    stop.rename(output / "ENGINEERING_STOP_HANDLED")
    c = training(resumed, output / "resumed", resume_path=b["checkpoint_path"])
    first = torch.load(a["checkpoint_path"], map_location="cpu", weights_only=False)
    second = torch.load(c["checkpoint_path"], map_location="cpu", weights_only=False)
    if not training_state_matches(first, second):
        raise ValueError("real GPU training save/resume differs from continuous computation")
    result = dict(status="BOTTLENECK_MODEL_ONLY_PASS", zero_adapter_condition_bitwise=True,
                  zero_adapter_actions_bitwise=True, all_arms=timings, training_resume_bitwise=True,
                  continuous=a, paused=b, resumed=c, engineering_optimizer_updates=12,
                  engineering_fte_queries=41,
                  teacher_queries=0, controls=0, elapsed_seconds=time.monotonic() - started)
    commit(output / "MODEL_QUALIFICATION.json", result)
    return result


def native_timing(reference, spec, output, env_source, scene, deadline, ledger):
    """Three exposed engineering prefixes; no fresh scientific roots."""
    import mujoco
    from .bottleneck_model import ARMS, BottleneckModel
    from .qualification import physical_reset_sha
    from .serving import prepare_history
    sys.path.insert(0, str(env_source))
    from env_gym_ee import PushT
    started, rows, physical = time.monotonic(), [], None
    env = PushT(scene, max_steps=1000)
    try:
        if env.model.opt.timestep != .002 or spec["qualification_controls_max"] != 36:
            raise ValueError("engineering native timing identity/cap differs")
        for arm in ARMS:
            model = BottleneckModel(reference, arm, spec["engineering_seed"])
            ledger.reserve(f"{arm} engineering reset", resets=1)
            frame, _ = env.reset(seed=spec["engineering_reset_seed"])
            ledger.finish()
            reset_sha = physical_reset_sha(env)
            if physical is not None and reset_sha != physical:
                raise ValueError("engineering timing reset differs between arms")
            physical = reset_sha
            window, _ = prepare_history(frame, frame, previous_step=0, current_step=0)
            pending, controls, queries = [], [], []
            status = "PREFIX_COMPLETE"
            for step in range(1, 13):
                if time.monotonic() >= deadline or (output / "STOP.json").exists():
                    raise TimeoutError("engineering native timing stopped")
                if not len(pending):
                    ledger.reserve(f"{arm} engineering query", fte_queries=1)
                    start = time.monotonic()
                    pending = model.chunk(window)
                    queries.append(time.monotonic() - start)
                    ledger.finish()
                action, pending = pending[0], pending[1:]
                lo, hi = map(np.asarray, spec["action_bounds_m"])
                if not np.all((action >= lo) & (action <= hi)):
                    status = "ACTION_OUT_OF_ENVELOPE"
                    break
                start = time.monotonic()
                ledger.reserve(f"{arm} engineering control {step}", controls=1, physics_steps=50)
                frame, _, term, trunc, info = env.step(action)
                controls.append(time.monotonic() - start)
                if term != (info["dxy"] <= .015 and abs(info["dyaw"]) <= 5.):
                    raise ValueError("engineering native success differs")
                window, _ = prepare_history(window[-1], frame, previous_step=step - 1, current_step=step)
                ledger.finish()
                if term or trunc:
                    status = "SUCCESS" if term else "TIMEOUT"
                    break
            rows.append(dict(arm=arm, status=status, controls=len(controls), queries=len(queries),
                             control_including_render_seconds=controls, query_seconds=queries,
                             physical_root_sha256=physical))
            commit(output / "NATIVE_TIMING.json", dict(rows=rows, elapsed_seconds=time.monotonic()-started))
    finally:
        env.close()
    return dict(rows=rows, controls=sum(r["controls"] for r in rows),
                fte_queries=sum(r["queries"] for r in rows), resets=len(rows),
                elapsed_seconds=time.monotonic()-started)


def native_qualified(timing, minimum):
    """Timing needs legal executed controls for all three frozen arms."""
    from .bottleneck_model import ARMS
    return (minimum >= 1 and len(timing["rows"]) == len(ARMS)
            and {row["arm"] for row in timing["rows"]} == set(ARMS)
            and all(row["controls"] >= minimum and row["status"] in ("PREFIX_COMPLETE", "SUCCESS")
                    for row in timing["rows"]))


def offline_fit(model, data, train_indices, guard, batch_size=16):
    """Fixed full-partition fitting readout, with no updates/native queries.

    Hashes cover float32 normalized predictions in the declared index order;
    sums use float64 accumulation over scalar XY action elements.
    """
    import torch
    started = time.monotonic()
    train = list(train_indices)
    count = len(data["labels"])
    if (count != 1168 or len(train) != 945 or len(set(train)) != 945
            or any(type(index) is not int or index < 0 or index >= count for index in train)):
        raise ValueError("offline fit requires the fixed 945/223 partition")
    train_set = set(train)
    partitions = {"train": train, "validation": [i for i in range(count) if i not in train_set]}
    was_training = model.training
    device = model.minimum.device
    result = {}
    model.eval()
    try:
        with torch.no_grad():
            for name, indices in partitions.items():
                part_started = time.monotonic()
                digest = sha256()
                sums = dict(normalized_smooth_l1_sum=0., physical_abs_xy_error_sum_mm=0.,
                            normalized_prediction_sum=0., normalized_target_sum=0.)
                for offset in range(0, len(indices), batch_size):
                    guard()
                    batch = indices[offset:offset + batch_size]
                    def take(key):
                        value = data[key]
                        return value.index_select(0, torch.tensor(batch, device=value.device)).to(device)
                    predictions = model.forward_cached(take("features"), take("states"))
                    physical_labels = take("labels")
                    normalized_labels = (physical_labels - model.minimum) / model.span * 2 - 1
                    if predictions.shape != physical_labels.shape or not torch.isfinite(predictions).all():
                        raise ValueError("offline fit prediction shape/values differ")
                    physical = (predictions + 1) / 2 * model.span + model.minimum
                    sums["normalized_smooth_l1_sum"] += float(torch.nn.functional.smooth_l1_loss(
                        predictions, normalized_labels, beta=.02, reduction="none").double().sum().cpu())
                    sums["physical_abs_xy_error_sum_mm"] += float((physical-physical_labels).abs().double().sum().cpu()) * 1000
                    sums["normalized_prediction_sum"] += float(predictions.double().sum().cpu())
                    sums["normalized_target_sum"] += float(normalized_labels.double().sum().cpu())
                    digest.update(predictions.detach().to(dtype=torch.float32).cpu().contiguous().numpy().tobytes())
                elements = len(indices) * 12
                result[name] = dict(windows=len(indices), scalar_xy_elements=elements, **sums,
                                    normalized_smooth_l1_mean=sums["normalized_smooth_l1_sum"] / elements,
                                    physical_xy_mae_mm=sums["physical_abs_xy_error_sum_mm"] / elements,
                                    indices_sha256=sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest(),
                                    normalized_predictions_sha256=digest.hexdigest(),
                                    elapsed_seconds=time.monotonic()-part_started)
    finally:
        model.train(was_training)
    return dict(partitions=result, elapsed_seconds=time.monotonic()-started,
                optimizer_updates=0, native_policy_queries=0, beta=.02, batch_size=batch_size)


def resident_formal_cache(data, device, output, deadline):
    """One formal-only cache transfer, charged to the existing wall deadline."""
    import torch
    from .b02a_worker import WorkStopped
    started = time.monotonic()
    if time.monotonic() >= deadline or (output / "STOP.json").exists():
        raise WorkStopped("formal cache transfer STOP/deadline")
    if (set(data) != {"features", "states", "labels"}
            or data["features"].ndim != 6 or data["features"].shape[:4] != (1168, 2, 2, 512)
            or data["states"].shape != (1168, 2, 5) or data["labels"].shape != (1168, 6, 2)
            or any(value.dtype != torch.float32 for value in data.values())):
        raise ValueError("formal cache ABI must be full 1168 float32 windows")
    source_devices = {key: str(value.device) for key, value in data.items()}
    resident = {key: value.to(device).contiguous() for key, value in data.items()}
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    receipt = dict(status="FORMAL_CACHE_RESIDENT", target_device=str(device), source_devices=source_devices,
                   tensor_shapes={key: list(value.shape) for key, value in resident.items()},
                   tensor_bytes={key: value.numel()*value.element_size() for key, value in resident.items()},
                   total_bytes=sum(value.numel()*value.element_size() for value in resident.values()),
                   elapsed_seconds=time.monotonic()-started, optimizer_updates=0, native_policy_queries=0,
                   wall_budget="Included in the existing absolute formal deadline; no extra time allocated.")
    commit(output / "FORMAL_CACHE_RESIDENCY.json", receipt)
    if time.monotonic() >= deadline or (output / "STOP.json").exists():
        raise WorkStopped("formal cache transferred at STOP/deadline boundary")
    return resident


def formal(reference, data, train, spec, output, env_source, scene, deadline):
    """One writer, fixed endpoint order, full original-horizon native episodes."""
    import gzip
    import shutil
    import mujoco
    import torch
    from .b02a_worker import ScreenLedger, WorkStopped, episode
    from .bottleneck_model import BottleneckModel
    from .bottleneck_training import train_endpoint
    sys.path.insert(0, str(env_source))
    from env_gym_ee import PushT
    from helper import check_xy_pose_match

    endpoints, roots = spec["endpoints"], spec["evaluation_roots"]
    if (len(endpoints) != 6 or len(roots) != 20 or len({e["id"] for e in endpoints}) != 6
            or len({r["id"] for r in roots}) != 20 or len({r["reset_seed"] for r in roots}) != 20):
        raise ValueError("formal endpoint/root matrix differs")
    if sorted((e["arm"], e["seed"]) for e in endpoints) != sorted(
            (arm, seed) for arm in ("FTE256", "FTE384", "FTE256-V") for seed in {e["seed"] for e in endpoints}):
        raise ValueError("formal requires three arms by two shared seeds")
    if any(not __import__("re").fullmatch(r"[A-Za-z0-9_-]+", row["id"]) for row in endpoints + roots):
        raise ValueError("endpoint/root IDs must be safe artifact names")
    shard = spec.get("active_shard", 1)
    endpoint_partition = spec.get("partition_mode") == "endpoint"
    if endpoint_partition and (type(shard) is not int or not 1 <= shard <= 3 or shard > len(spec["shards"])):
        raise ValueError("endpoint partition requires active shard 1..3")
    selected = spec["shards"][shard - 1].get("endpoint_ids")
    if selected is not None:
        endpoints = [row for row in endpoints if row["id"] in selected]
        if endpoint_partition:
            if len(endpoints) != 1 or [row["id"] for row in endpoints] != selected or endpoints[0]["seed"] != 954111002:
                raise ValueError("endpoint partition requires one remaining-seed endpoint")
        elif len(endpoints) != 3 or [row["id"] for row in endpoints] != selected or len({row["seed"] for row in endpoints}) != 1:
            raise ValueError("a seed group must contain all three arms")
    elif endpoint_partition:
        raise ValueError("endpoint partition requires explicit endpoint_ids")
    expected_paired = spec.get("expected_paired_roots", {})
    if (endpoint_partition or shard == 2) and (set(expected_paired) != {r["id"] for r in roots}
                                             or len(set(expected_paired.values())) != 20):
        raise ValueError("second seed group must bind the first group's physical roots")
    ledger = ScreenLedger(output, shard, spec, deadline)
    trained, evaluations, physical = [], [], {}
    failure, status = None, "COMPLETE"
    env = None

    def persist():
        done = {(r["endpoint_id"], r["evaluation_root_id"]) for r in evaluations}
        result = dict(contract_id=spec["contract_id"], shard=shard, diagnostic_type="bottleneck_formal",
                      status=status, endpoints=trained, evaluations=evaluations, episodes=[], samples=[],
                      physical_roots=physical.copy(),
                      not_run_endpoints=[e["id"] for e in endpoints if e["id"] not in {r["id"] for r in trained}],
                      not_run_evaluations=[dict(endpoint_id=e["id"], evaluation_root_id=r["id"])
                                          for e in endpoints for r in roots if (e["id"], r["id"]) not in done],
                      counts=ledger.counts.copy(), pending=ledger.pending, failure=failure, automatic_replay=False)
        commit(output / "SHARD_RESULT.json", result)
        return result

    try:
        env = PushT(scene, max_steps=1000)
        if env.model.opt.timestep != .002:
            raise ValueError("formal native timestep differs")
        for endpoint in endpoints:
            ledger.guard()
            endpoint_row = dict(endpoint, training=dict(status="TECHNICAL_UNKNOWN", step=None))
            trained.append(endpoint_row)
            persist()
            model = BottleneckModel(reference, endpoint["arm"], endpoint["seed"])
            endpoint_row["initial_fit"] = offline_fit(model, data, train, ledger.guard)
            persist()
            original_forward = model.forward_cached

            def counted_forward(features, states):
                if ledger.pending is not None:
                    ledger.finish()  # previous optimizer step reached the next safe boundary
                ledger.reserve(f"{endpoint['id']} optimizer attempt", optimizer_updates=1)
                return original_forward(features, states)

            model.forward_cached = counted_forward
            destination = output / "endpoints" / endpoint["id"]
            identity = dict(contract_id=spec["contract_id"], input_sha256=spec["input_manifest_sha256"],
                            arm=endpoint["arm"], seed=endpoint["seed"])
            training = train_endpoint(model, data, train, destination, identity, total_updates=1000,
                                      stop_path=output / "STOP.json", deadline=deadline, checkpoint_every=1000)
            model.forward_cached = original_forward
            if ledger.pending is not None:
                ledger.finish()
            checkpoint = Path(training["checkpoint_path"])
            training["checkpoint_path"] = checkpoint.relative_to(output).as_posix()
            endpoint_row.update(training=training, checkpoint=file_proof(checkpoint))
            persist()
            print(json.dumps(dict(event="training_boundary", endpoint=endpoint["id"],
                updates=training["step"], status=training["status"])), flush=True)
            if training["status"] != "COMPLETE":
                status = "PAUSED"
                break
            endpoint_row["final_fit"] = offline_fit(model, data, train, ledger.guard)
            persist()
            model.eval()
            for root in roots:
                ledger.guard()
                execution_root = dict(id=f"{endpoint['id']}__{root['id']}", reset_seed=root["reset_seed"], draw_at_step=None)
                row, _ = episode(env, mujoco, check_xy_pose_match, ledger, execution_root,
                                 "fte6", model, None, physical.get(root["id"], expected_paired.get(root["id"])))
                row.update(endpoint_id=endpoint["id"], evaluation_root_id=root["id"], reset_seed=root["reset_seed"])
                evaluations.append(row)
                trace = output / f"{execution_root['id']}_fte6_TRACE.jsonl"
                compressed = trace.with_suffix(trace.suffix + ".gz")
                with trace.open("rb") as source, gzip.open(compressed, "xb") as target:
                    shutil.copyfileobj(source, target)
                row.update(trace_file=compressed.name, compressed_trace=file_proof(compressed))
                if row["status"] == "TECHNICAL_UNKNOWN":
                    status = "PAUSED" if ((output / "STOP.json").exists() or time.monotonic() >= deadline) else "TECHNICAL_UNKNOWN"
                    persist()
                    raise WorkStopped("formal evaluation technical/STOP boundary")
                digest = row["physical_root_sha256"]
                if root["id"] not in physical:
                    if digest in physical.values():
                        raise ValueError("distinct evaluation roots share a physical initial state")
                    physical[root["id"]] = digest
                persist()
                print(json.dumps(dict(event="evaluation_boundary", endpoint=endpoint["id"],
                    root=root["id"], status=row["status"], completed_rows=len(evaluations),
                    controls_total=ledger.counts["controls"])), flush=True)
            del model
            torch.cuda.empty_cache()
    except Exception as error:
        failure = dict(type=type(error).__name__)
        if status == "COMPLETE":
            status = "PAUSED" if isinstance(error, WorkStopped) else "TECHNICAL_UNKNOWN"
    finally:
        if env is not None:
            env.close()
    return persist()


def run(spec, output, env_source, scene, teacher_root, heads_root, deadline):
    import torch
    from .native_policy import FTE6

    ledger = None
    if spec["schema"] == "ab-b-bottleneck-qualification-frozen-v1":
        from .b02a_worker import ScreenLedger
        ledger = ScreenLedger(output, 1, spec, deadline)

    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
        raise ValueError("qualification requires the accepted T4")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    reference = FTE6(teacher_root, heads_root, spec["teacher_files"], spec["head_files"], 6101, "cuda:0",
                     teacher_encoder_tensor_sha=spec["encoder_tensor_sha256"])
    candidates = [p for p in Path("/kaggle/input").rglob("AB_B_BOTTLENECK_INPUT.json")
                  if file_proof(p)["sha256"] == spec["input_manifest_sha256"]]
    if len(candidates) != 1:
        raise ValueError("exact historical RGB manifest is missing or ambiguous")
    manifest_path, = candidates
    manifest = read(manifest_path)
    statistics_path = manifest_path.parent / "ACTION_STATS.json"
    if file_proof(statistics_path) != manifest["action_stats"]:
        raise ValueError("mounted training-only action statistics differ")
    statistics = read(statistics_path)["action"]
    minimum = np.asarray(statistics["min"], dtype=np.float32)
    span = np.asarray(statistics["max"], dtype=np.float32) - minimum
    if not np.array_equal(minimum, reference.minimum) or not np.array_equal(span, reference.span):
        raise ValueError("training and serving action normalization differ")
    data, train, diagnostic, frames, extracted = extract_data(reference, manifest, manifest_path.parent, output, deadline)
    if spec["schema"] == "ab-b-bottleneck-formal-frozen-v1":
        data = resident_formal_cache(data, reference.device, output, deadline)
        return formal(reference, data, train, spec, output, env_source, scene, deadline)
    result = qualify(reference, data, train, frames, spec, output, deadline, ledger)
    timing = native_timing(reference, spec, output, env_source, scene, deadline, ledger)
    result["native_timing"] = timing
    result["status"] = ("BOTTLENECK_REAL_GPU_QUALIFICATION_PASS"
                        if native_qualified(timing, spec["minimum_native_controls_per_arm"])
                        else "BOTTLENECK_NATIVE_THROUGHPUT_UNQUALIFIED")
    commit(output / "MODEL_QUALIFICATION.json", result)
    compact = dict(contract_id=spec["contract_id"], shard=1, diagnostic_type="bottleneck_qualification",
                   episodes=[], samples=[], counts=ledger.counts.copy(),
                   status=result["status"], qualification=result, feature_extraction=extracted,
                   pending=ledger.pending, automatic_replay=False)
    commit(output / "SHARD_RESULT.json", compact)
    return compact


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("spec", "output", "env_source", "scene", "teacher", "heads"):
        cli.add_argument(name, type=Path)
    cli.add_argument("deadline", type=float)
    args = cli.parse_args()
    spec = read(args.spec)
    if spec["schema"] not in ("ab-b-bottleneck-qualification-frozen-v1", "ab-b-bottleneck-formal-frozen-v1") or not spec["execution_enabled"]:
        cli.error("independent frozen qualification contract required")
    args.output.mkdir(exist_ok=False)
    result = run(spec, args.output, args.env_source, args.scene, args.teacher, args.heads, args.deadline)
    print(json.dumps(dict(status=result["status"], counts=result["counts"])))
