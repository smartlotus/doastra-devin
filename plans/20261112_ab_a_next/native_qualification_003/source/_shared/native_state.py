"""Same-runtime SO100 snapshots for a cut or an interrupted H6 block."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

from .serving import CAMERAS, STATE_NAMES, prepare_history


def integration(env, mujoco):
    fields = mujoco.mjtState.mjSTATE_INTEGRATION
    values = np.empty(mujoco.mj_stateSize(env.model, fields), dtype=np.float64)
    mujoco.mj_getState(env.model, env.data, values, fields)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite native state")
    return values


def _queue(value):
    queue = np.asarray(value)
    if queue.ndim != 2 or queue.shape[1] != 2 or queue.shape[0] > 6:
        raise ValueError("expected the unconsumed portion of one H6 block")
    if queue.dtype != np.float32 or not np.isfinite(queue).all():
        raise ValueError("pending actions must be finite physical float32")
    return queue.copy()


def capture(env, mujoco, history, pending, *, binding, query_rng, counters):
    step = env.current_step
    if not 0 < step < env.max_steps == 1000:
        raise ValueError("non-reset, nonterminal original SO100 state required")
    frames, input_id = prepare_history(*history, previous_step=step - 1, current_step=step)
    _, live_id = prepare_history(frames[0], env._obs, previous_step=step - 1, current_step=step)
    if live_id != input_id:
        raise ValueError("history does not end in the actual live observation")
    blob = env.data.__getstate__()
    if not isinstance(blob, bytes):
        raise ValueError("full MjData byte codec is unavailable")
    metadata = {
        "schema": "ab-b-so100-native-cut-v1",
        "binding": binding,
        "step": step,
        "horizon": env.max_steps,
        "target": None if env.target_xy is None else np.asarray(env.target_xy).tolist(),
        "env_rng": copy.deepcopy(env.np_random.bit_generator.state),
        "input_sha256": input_id,
        "native_sha256": hashlib.sha256(blob).hexdigest(),
        "query_rng": query_rng,
        "counters": counters,
    }
    packet = {
        "metadata": np.asarray(json.dumps(metadata, allow_nan=False, sort_keys=True)),
        "mjdata": np.frombuffer(blob, dtype=np.uint8).copy(),
        "integration": integration(env, mujoco),
        "body_pos": env.model.body_pos.copy(),
        "body_quat": env.model.body_quat.copy(),
        "pending": _queue(pending),
        "joints": np.asarray([[frame[name] for name in STATE_NAMES] for frame in frames], dtype=np.float64),
    }
    for name in CAMERAS:
        packet[name] = np.stack([frame[name] for frame in frames])
    return packet


def save(path: Path, packet, *, max_bytes):
    """Commit a new checkpoint. Caller owns the single run writer."""
    if path.exists():
        raise FileExistsError(path)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **packet)
    payload = buffer.getbuffer()
    if len(payload) > max_bytes:
        raise RuntimeError("snapshot would exceed remaining artifact budget")
    temporary = path.with_suffix(".tmp")
    with temporary.open("xb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(temporary, path)
    return hashlib.sha256(payload).hexdigest()


def load(path: Path, expected_sha256):
    with path.open("rb") as fh:
        if hashlib.file_digest(fh, "sha256").hexdigest() != expected_sha256:
            raise ValueError("snapshot changed after commit")
        fh.seek(0)
        with np.load(fh, allow_pickle=False) as packet:
            return {key: packet[key] for key in packet.files}


def restore(env, mujoco, packet, *, binding):
    metadata = json.loads(packet["metadata"].item())
    step = metadata["step"]
    if (metadata["schema"] != "ab-b-so100-native-cut-v1" or metadata["binding"] != binding
            or type(step) is not int or not 0 < step < metadata["horizon"] == 1000):
        raise ValueError("snapshot belongs to another run/runtime or has an invalid clock")
    pending = _queue(packet["pending"])
    if packet["body_pos"].shape != env.model.body_pos.shape or packet["body_quat"].shape != env.model.body_quat.shape:
        raise ValueError("snapshot scene differs")
    blob = packet["mjdata"].tobytes()
    if hashlib.sha256(blob).hexdigest() != metadata["native_sha256"]:
        raise ValueError("full MjData bytes changed")
    previous = {name: packet[name][0] for name in CAMERAS}
    previous.update(zip(STATE_NAMES, packet["joints"][0], strict=True))
    data_type = type(env.data)
    data = data_type.__new__(data_type)
    data.__setstate__(blob)
    env.model.body_pos[:] = packet["body_pos"]
    env.model.body_quat[:] = packet["body_quat"]
    env.data = data
    env.current_step = step
    env.max_steps = metadata["horizon"]
    env.target_xy = None if metadata["target"] is None else np.asarray(metadata["target"], dtype=np.float64)
    env.np_random.bit_generator.state = metadata["env_rng"]
    if not np.array_equal(integration(env, mujoco), packet["integration"]):
        raise ValueError("restored integration state differs")
    # Re-render the current image on the restored data. Only the preceding
    # image is carried forward, since that physical observation already happened.
    frames, identity = prepare_history(previous, env.get_observation(), previous_step=step - 1, current_step=step)
    if (identity != metadata["input_sha256"]
            or not np.array_equal(integration(env, mujoco), packet["integration"])
            or not np.array_equal(env.model.body_pos, packet["body_pos"])
            or not np.array_equal(env.model.body_quat, packet["body_quat"])
            or env.np_random.bit_generator.state != metadata["env_rng"]):
        raise ValueError("fresh observation or state differs after restore")
    return frames, pending, metadata
