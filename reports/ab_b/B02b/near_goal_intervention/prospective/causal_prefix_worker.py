"""Qualify both frozen recovery heads on independently reconstructed opened histories."""
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from matched_worker import archive_member, load_cache, mounted_archive
from .bottleneck_cloud import file_proof
from .matched_native_worker import checked_model, verified_history
from .native_calibration_worker import NativeLedger
from .native_policy import FTE6
from .native_state import integration, restore
from .near_goal_worker import replay, require, source_trace
from .qualification import array_sha, commit
from .serving import CAMERAS, STATE_NAMES, executed_absolute_xy, prepare_history


def detached(frame):
    value = {name: frame[name].copy() for name in CAMERAS}
    value.update({name: float(frame[name]) for name in STATE_NAMES})
    return value


class RawHistory:
    def __init__(self, env):
        self.env = env
        self.frames = []

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self.frames = [detached(result[0])]
        return result

    def step(self, action):
        result = self.env.step(action)
        self.frames.append(detached(result[0]))
        return result


def block(head, window, ledger, name):
    before = array_sha(integration(ledger.env, ledger.mj))
    ledger.reserve(name, fte_queries=1, native_policy_queries=1)
    start = time.perf_counter()
    proposed = head.chunk(window)
    elapsed = time.perf_counter() - start
    require(proposed.shape == (6, 2) and proposed.dtype == np.float32 and np.isfinite(proposed).all()
            and before == array_sha(integration(ledger.env, ledger.mj)), "Proposal ABI or native state changed")
    ledger.finish()
    return proposed, elapsed


def checked_cut(spec, case, env, mj, pose_match, heads, snapshots, ledger, output):
    cut = case["cut_control"]
    identifier = case["id"]
    states, original = source_trace(case["source"], case, ledger.guard)
    recorded = RawHistory(env)
    started = time.perf_counter()
    replayed = replay(recorded, mj, pose_match, ledger, case, states, output)
    replay_seconds = time.perf_counter() - started
    assert len(recorded.frames) == cut + 1
    full, full_sha = prepare_history(recorded.frames[cut-1], recorded.frames[cut],
                                     previous_step=cut-1, current_step=cut)
    _, replay_sha = prepare_history(*replayed, previous_step=cut-1, current_step=cut)
    full_state = array_sha(integration(env, mj))
    pin = case["snapshot"]
    body = archive_member(snapshots, pin["path"], {k: pin[k] for k in ("bytes", "sha256")})
    with np.load(io.BytesIO(body), allow_pickle=False) as archive:
        packet = {key: archive[key] for key in archive.files}
    ledger.reserve(identifier + " independent cut restore", restores=1)
    truncated, pending, metadata = restore(env, mj, packet, binding=case["snapshot_binding"])
    require(not len(pending) and metadata["step"] == cut, "Snapshot cut or drained queue differs")
    ledger.finish()
    fixed = spec["original_cuts"][identifier]
    require(full_sha == replay_sha == metadata["input_sha256"] == fixed["history_sha256"]
            and full_state == array_sha(integration(env, mj)) == fixed["integration_sha256"],
            "Independently reconstructed full-stream and snapshot windows differ")
    del recorded
    comparisons = []
    lower, upper = spec["action_bounds_m"]
    for index, head in sorted(heads.items()):
        role = "original" if index == case["failing_endpoint"] else "sibling"
        require(index == case["failing_endpoint"] or index == case["sibling_endpoint"], "Frozen cut head roster differs")
        live, live_time = block(head, full, ledger, identifier + " full stream " + role)
        short, short_time = block(head, truncated, ledger, identifier + " truncated snapshot " + role)
        live_delivered = executed_absolute_xy("fte6", live, lower_m=lower, upper_m=upper)
        short_delivered = executed_absolute_xy("fte6", short, lower_m=lower, upper_m=upper)
        expected = case["queries"][0 if role == "original" else 1]["block_sha256"]
        if role == "original":
            require(expected == original["raw_sha256"] == original["served_sha256"], "Exact original query reference differs")
        require(array_sha(live) == expected, "Full-history proposal differs from the accepted cut")
        difference = float(np.max(np.abs(live.astype(np.float64) - short.astype(np.float64))))
        delivered_difference = float(np.max(np.abs(live_delivered.astype(np.float64) - short_delivered.astype(np.float64))))
        require(difference <= 1e-7 and delivered_difference <= 1e-7, "Truncated history changed the proposed or delivered actions")
        comparisons.append(dict(role=role, checkpoint=spec["endpoints"][index]["checkpoint"],
                                full_m=live.tolist(), truncated_m=short.tolist(), full_sha256=array_sha(live),
                                truncated_sha256=array_sha(short), archive_sha256=expected,
                                max_proposal_error_m=difference, max_delivered_error_m=delivered_difference,
                                full_seconds=live_time, truncated_seconds=short_time))
    return dict(case=identifier, cut=cut, state=fixed, prefix_comparisons=comparisons,
                replay_seconds=replay_seconds, cut_replay=file_proof(output / (identifier + "_REPLAY.jsonl")))


def run(spec, output, env_source, scene, teacher, heads_path, deadline):
    import mujoco as mj

    sys.path.insert(0, str(env_source))
    from env_gym_ee import PushT
    from helper import check_xy_pose_match

    ledger = NativeLedger(output, 1, spec, deadline)
    detail = dict(status="INCOMPLETE", contract_id=spec["contract_id"], cases=[], head_witnesses=[], failure=None)

    def persist():
        detail.update(counts=dict(ledger.counts), pending=ledger.pending)
        commit(output / "SHARD_RESULT.json", detail)

    env = None
    stage = time.perf_counter()
    try:
        require(torch.cuda.is_available() and torch.cuda.get_device_name(0) == "Tesla T4", "Qualified T4 required")
        path = Path(mj.__file__).parent / "libmujoco.so.3.3.7"
        require(mj.__version__ == "3.3.7" and file_proof(path)["sha256"] == spec["mujoco_library_sha256"],
                "Native library differs")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        root = Path("/kaggle/input")
        data, *_ = load_cache(mounted_archive(root, spec["cache"]["archive"]), spec)
        fit = mounted_archive(root, spec["fit_archive"])
        snapshots = mounted_archive(root, spec["snapshot_archive"])
        historical = verified_history(spec, data)
        heads = {}
        for index in spec["shards"][0]["endpoint_indexes"]:
            endpoint = spec["endpoints"][index]
            require(endpoint["arm"] == "RECOVERY", "Only the two registered recovery heads are allowed")
            load_started = time.perf_counter()
            head = FTE6(teacher, heads_path, spec["teacher_files"], spec["head_files"], 6101, "cuda:0",
                        teacher_encoder_tensor_sha=spec["encoder_tensor_sha256"])
            witness = checked_model(head, endpoint, spec, fit, data, historical, ledger)
            heads[index] = head
            detail["head_witnesses"].append(dict(witness, seconds=time.perf_counter()-load_started))
        env = PushT(scene, max_steps=1000)
        require(env.model.opt.timestep == .002 and env.max_steps == 1000, "Native clock or horizon differs")
        env.renderer._gl_context.make_current()
        from OpenGL import GL
        require(spec["render_vendor"] in GL.glGetString(GL.GL_VENDOR).decode(), "Native renderer differs")
        ledger.env, ledger.mj = env, mj
        detail["native_setup_seconds"] = time.perf_counter() - stage
        persist()
        for case in spec["cases"]:
            detail["cases"].append(checked_cut(spec, case, env, mj, check_xy_pose_match, heads, snapshots, ledger, output))
            persist()
        require(ledger.counts == spec["limits"] and ledger.pending is None, "Causal qualification counters differ")
        detail["status"] = "TWO_RECOVERY_HEADS_CAUSAL_PREFIX_VERIFIED"
    except Exception as error:
        detail["failure"] = {"type": type(error).__name__, "message": str(error)[:300]}
    finally:
        if env is not None:
            env.close()
        persist()


if __name__ == "__main__":
    contract, output, env_source, scene, teacher, heads, end = sys.argv[1:]
    spec = json.loads(Path(contract).read_bytes())
    output = Path(output)
    output.mkdir()
    run(spec, output, Path(env_source), Path(scene), Path(teacher), Path(heads), float(end))
