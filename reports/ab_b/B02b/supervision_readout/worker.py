"""Exact historical supervision residual readout; never trains or rolls out."""
from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import time

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def proof(body):
    return dict(bytes=len(body), sha256=sha256(body).hexdigest())


def pin_matches(body, pin):
    return proof(body) == {key: pin[key] for key in ("bytes", "sha256")}


def without_elapsed(value):
    if isinstance(value, dict):
        return {key: without_elapsed(item) for key, item in value.items() if key != "elapsed_seconds"}
    if isinstance(value, list):
        return [without_elapsed(item) for item in value]
    return value


def check_fit(actual, expected):
    require(without_elapsed(actual) == without_elapsed(expected), "historical final_fit prediction or numeric identity differs")


def checkpoint_bytes(path, archive, endpoint):
    relative = PurePosixPath(endpoint["training"]["checkpoint_path"])
    require(relative.parts[:2] == ("endpoints", endpoint["id"]) and len(relative.parts) == 3
            and relative.suffix == ".pt", "checkpoint path outside endpoint")
    name = "__".join(relative.parts)
    expected = {row["path"]: row for row in archive["members"]}
    require(len(expected) == len(archive["members"]) and name in expected, "checkpoint archive inventory differs")
    with tarfile.open(path, "r:") as tar:
        matches = [row for row in tar.getmembers() if row.name == name]
        require(len(matches) == 1 and matches[0].isfile(), "checkpoint member missing or repeated")
        body = tar.extractfile(matches[0]).read()
    require(pin_matches(body, expected[name]) and pin_matches(body, endpoint["checkpoint"]),
            "checkpoint member or endpoint pin differs")
    return body


def validate_payload(payload, source_contract, input_sha, endpoint, train):
    binding = dict(identity=dict(contract_id=source_contract, input_sha256=input_sha,
                                arm=endpoint["arm"], seed=endpoint["seed"]),
                   total_updates=1000, batch_size=16,
                   indices_sha256=sha256(np.asarray(train, dtype=np.int64).tobytes()).hexdigest(),
                   optimizer="AdamW", lr=3e-4, weight_decay=0., smooth_l1_beta=.02, grad_clip=10.)
    require(payload["schema"] == "ab-b-bottleneck-training-v1" and payload["binding"] == binding
            and payload["step"] == 1000 and payload["presentations"] == 16000
            and payload["frozen_fingerprint"] == endpoint["frozen_fingerprint"]
            and endpoint["training"]["status"] == "COMPLETE" and endpoint["training"]["step"] == 1000
            and endpoint["training"]["presentations"] == 16000
            and payload["loss"] == endpoint["training"]["loss"], "checkpoint source identity or dose differs")


def summarize(errors, ancestors):
    """All scalar XY residuals; ancestor and action-lane labels only."""
    errors = np.asarray(errors)
    require(errors.ndim == 3 and errors.shape[1:] == (6, 2)
            and np.isfinite(errors).all() and (errors >= 0).all(), "invalid residual array")

    def stats(array):
        values = array.astype(np.float64).reshape(-1)
        return dict(scalar_xy_elements=len(values), absolute_xy_error_sum_mm=float(values.sum()),
                    physical_xy_mae_mm=float(values.mean()), p95_absolute_xy_error_mm=float(np.percentile(values, 95)))

    return dict(all=stats(errors),
                per_ancestor={str(root): stats(errors[np.asarray(ancestors) == root]) for root in sorted(set(ancestors))},
                per_lane={str(lane): stats(errors[:, lane, :]) for lane in range(6)})


def run(spec, output, env_source, scene, teacher_root, heads_root, deadline):
    import torch
    from .bottleneck_cloud import extract_data, resident_formal_cache, offline_fit, file_proof
    from .bottleneck_model import BottleneckModel
    from .bottleneck_training import restore_trainable
    from .native_policy import FTE6
    from .qualification import commit, read

    started = time.monotonic()
    counts = dict(controls=0, physics_steps=0, teacher_queries=0, teacher_nfe=0,
                  fte_queries=0, native_policy_queries=0, optimizer_updates=0, resets=0)
    planned = [(source, endpoint) for source in spec["readout_sources"] for endpoint in source["endpoints"]]
    require(len(spec["readout_sources"]) == 4 and len(planned) == 6
            and len({endpoint["id"] for _, endpoint in planned}) == 6, "fixed six-endpoint source roster required")
    completed = []
    status, failure = "TECHNICAL_UNKNOWN", None

    def guard():
        if time.monotonic() >= deadline or (output / "STOP.json").exists():
            raise TimeoutError("supervision readout STOP/deadline")

    def persist():
        done = {row["id"] for row in completed}
        result = dict(contract_id=spec["contract_id"], shard=spec.get("active_shard", 1),
                      diagnostic_type="historical_supervision_readout", status=status,
                      counts=counts, endpoint_readouts=completed, episodes=[], samples=[],
                      pending=None, automatic_replay=False,
                      unknown_endpoints=[dict(id=e["id"], status="UNKNOWN") for _, e in planned if e["id"] not in done],
                      failure=failure, elapsed_seconds=time.monotonic()-started,
                      scientific_scope="Historical ancestor/lane residual concentration only; no online coverage or optimization sufficiency claim.")
        commit(output / "SHARD_RESULT.json", result)
        return result

    persist()
    try:
        guard()
        require(torch.cuda.is_available() and torch.cuda.get_device_name(0) == "Tesla T4", "exact T4 required")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        reference = FTE6(teacher_root, heads_root, spec["teacher_files"], spec["head_files"], 6101, "cuda:0",
                         teacher_encoder_tensor_sha=spec["encoder_tensor_sha256"])
        candidates = [p for p in Path("/kaggle/input").rglob("AB_B_BOTTLENECK_INPUT.json")
                      if file_proof(p)["sha256"] == spec["input_manifest_sha256"]]
        require(len(candidates) == 1, "exact historical manifest missing or ambiguous")
        manifest_path, = candidates
        manifest = read(manifest_path)
        statistics_path = manifest_path.parent / "ACTION_STATS.json"
        require(file_proof(statistics_path) == manifest["action_stats"], "action statistics pin differs")
        stats = read(statistics_path)["action"]
        minimum = np.asarray(stats["min"], dtype=np.float32)
        span = np.asarray(stats["max"], dtype=np.float32)-minimum
        require(np.array_equal(minimum, reference.minimum) and np.array_equal(span, reference.span), "normalization differs")
        hook = reference.model.rgb_encoder.backbone.register_forward_pre_hook(lambda *_: guard())
        try:
            data, train, diagnostic, _, extracted = extract_data(reference, manifest, manifest_path.parent, output, deadline)
        finally:
            hook.remove()
        expected = spec["expected_feature_extraction"]
        fields = ("tensor_shapes", "tensor_sha256", "train_windows", "diagnostic_windows",
                  "learner_fields", "teacher_queries", "new_controls")
        require(all(extracted[key] == expected[key] for key in fields), "historical feature identity differs")
        require(sha256(json.dumps(list(zip(extracted["roots"], extracted["anchors"])),
                                 separators=(",", ":")).encode()).hexdigest()
                == expected["roots_anchors_sha256"], "historical window ancestor/anchor order differs")
        data = resident_formal_cache(data, reference.device, output, deadline)
        input_archives = list(Path("/kaggle/input").rglob("AB_B_B02A_NATIVE.tar"))
        for source in spec["readout_sources"]:
            guard()
            archive = source["archive"]
            matches = []
            for path in input_archives:
                guard()
                if path.stat().st_size == archive["bytes"] and file_proof(path) == {k: archive[k] for k in ("bytes", "sha256")}:
                    matches.append(path)
            require(len(matches) == 1, "exact parent archive missing or ambiguous")
            for endpoint in source["endpoints"]:
                guard()
                body = checkpoint_bytes(matches[0], archive, endpoint)
                # Only fully SHA-pinned project checkpoints are deserialized.
                payload = torch.load(io.BytesIO(body), map_location="cpu", weights_only=False)
                validate_payload(payload, source["source_contract_id"], spec["input_manifest_sha256"], endpoint, train)
                model = BottleneckModel(reference, endpoint["arm"], endpoint["seed"])
                restore_trainable(model, payload)
                captured, physical_predictions = [], []
                original_forward = model.forward_cached

                def capture(features, states):
                    predictions = original_forward(features, states)
                    physical = (predictions+1)/2*model.span+model.minimum
                    captured.append(predictions.detach().float().cpu().contiguous().numpy())
                    physical_predictions.append(physical.detach().float().cpu().contiguous().numpy())
                    return predictions

                model.forward_cached = capture
                try:
                    fit = offline_fit(model, data, train, guard, batch_size=16)
                finally:
                    model.forward_cached = original_forward
                check_fit(fit, endpoint["final_fit"])
                order = np.asarray(train+diagnostic, dtype=np.int64)
                predictions = np.concatenate(captured)
                physical = np.concatenate(physical_predictions)
                labels = data["labels"].index_select(0, torch.as_tensor(order, device=data["labels"].device)).cpu().numpy()
                require(predictions.shape == physical.shape == labels.shape == (1168, 6, 2),
                        "captured prediction/window inventory differs")
                # float32 subtraction matches the original physical-error operation.
                signed_error = physical-labels
                error_mm = np.abs(signed_error).astype(np.float64)*1000
                ancestors = np.asarray(extracted["roots"])[order]
                anchors = np.asarray(extracted["anchors"], dtype=np.int64)[order]
                path = output / (endpoint["id"]+"_RESIDUALS.npz")
                guard()
                with path.open("xb") as stream:
                    np.savez_compressed(stream, window_indices=order, ancestor=ancestors, anchor=anchors,
                                        partition=np.asarray(["train"]*len(train)+["validation"]*len(diagnostic)),
                                        normalized_predictions=predictions, physical_predictions_m=physical,
                                        physical_labels_m=labels, signed_xy_error_m=signed_error,
                                        absolute_xy_error_mm=error_mm)
                completed.append(dict(id=endpoint["id"], arm=endpoint["arm"], seed=endpoint["seed"],
                                      source_contract_id=source["source_contract_id"], status="COMPLETE",
                                      final_fit_verified=True, final_fit=fit, raw_arrays=dict(path=path.name, **file_proof(path)),
                                      residuals=summarize(error_mm, ancestors)))
                persist()
                del model, payload, body, captured, physical_predictions
                torch.cuda.empty_cache()
        guard()
        status = "COMPLETE"
    except Exception as error:
        status = "PAUSED" if isinstance(error, TimeoutError) else "TECHNICAL_UNKNOWN"
        failure = dict(type=type(error).__name__, message=str(error))
    return persist()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("spec", "output", "env_source", "scene", "teacher", "heads"):
        cli.add_argument(name, type=Path)
    cli.add_argument("deadline", type=float)
    args = cli.parse_args()
    spec = json.loads(args.spec.read_bytes())
    require(spec["execution_enabled"] is True, "frozen enabled readout contract required")
    args.output.mkdir(exist_ok=False)
    result = run(spec, args.output, args.env_source, args.scene, args.teacher, args.heads, args.deadline)
    print(json.dumps(dict(status=result["status"], counts=result["counts"])), flush=True)
