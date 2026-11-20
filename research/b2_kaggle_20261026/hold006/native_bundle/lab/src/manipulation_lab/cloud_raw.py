# Exact source-extracted functions; original runner hash is in bundle manifest.
from dataclasses import asdict
import io
from native_support import read as read_json, sha as file_hash
from .specs import TaskSpec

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
