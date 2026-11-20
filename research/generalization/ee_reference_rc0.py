"""RC0 end-effector-anchored relative action adapter (L1 plan, admission M00 + implementation M01).

PushT serves ``observation.state`` as the five arm joint angles
(Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll) and records actions as the
absolute XY of the ``target_mocap`` command.  RC0 arm B trains on actions
re-expressed relative to the end-effector anchor of the current observation:

    dataset side   delta_t = action_xy_t - ee_fk(joint_state_t)
    executor side  action_t = ee_fk(joint_state_t) + delta_t

The anchor is forward kinematics of the five served joint angles under the
static robot XML alone.  No simulator truth (``xpos``, ``mocap_pos``, or any
``qpos`` entry beyond the five served values) may enter either direction;
``EeFK`` reads a scratch ``MjData`` it never steps.

One chunk, one anchor (plan section 5.2): every action of a 16-step chunk is
re-expressed against the anchor of the observation frame that produced the
chunk; the executor side reconstructs the whole chunk with that same stored
anchor and never re-anchors mid-chunk.

M01 additions over the M00 admission module, implementing the plan's "single
representation difference" without touching any frozen byte: the training side
converts each raw action window at batch time through the frozen contract's
injectable ``pre`` slot (``EeRelativePre``), fed by an EE-relative statistics
twin of the scoped bundle (``build_ee_relative_bundle`` - same caches, same
ids, recomputed action statistics on the shared physical per-axis scale); the
serving side binds the anchor exactly when the ACT action queue refills
(``EeRelativeActPolicy``).

Verified admission evidence (2026-09-30, reports/l1_model_master_20260929/entry_audit/):
on 12 recorded expert episodes / 1121 frames, ``ee_fk(joint_state)`` reproduces the
recorded ``ee_xy`` with max error 3.6e-04 m (a one-control-step recording artifact,
bounded and documented in RC0_ADMISSION.md); ``joint_state`` equals ``qpos[:, :5]``
exactly and the arm joint qpos addresses are 0..4 in actuator order.
"""
from __future__ import annotations

import json

import numpy as np

ARM_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")
EE_BODY = "Fixed_Jaw"
#: Frozen engineering gate (M01): FK(joint_state) vs recorded ee_xy. The residual is a
#: recording artifact - recorded xpos lags the integrated qpos by up to one 0.01 s physics
#: step of end-effector motion - not a mapping defect: FK from the served five joints and
#: FK from the full saved qpos agree to 0 m (12 episodes / 1121 frames, measured max
#: 3.6e-04 m). 1e-03 m keeps two orders of margin under the 15 mm task tolerance.
FK_TOLERANCE_M = 1e-3
#: Cached arrays store float32; round-trip error is float32 rounding on metre-scale values.
ROUND_TRIP_TOLERANCE_M = 1e-6
CHUNK_SIZE = 16  # CachedDataset.batch hard-codes the ACT training chunk horizon.


def _check_states(joint_state):
    array = np.asarray(joint_state, dtype=np.float64)
    if array.shape[-1] != len(ARM_JOINTS):
        raise ValueError(f"joint_state last dim must be {len(ARM_JOINTS)}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("joint_state has non-finite values")
    return array


def _check_xy(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.shape[-1] != 2:
        raise ValueError(f"{name} last dim must be 2, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} has non-finite values")
    return array


class EeFK:
    """Forward kinematics of the five served joint angles under a static robot XML.

    Constructs a private ``MjData`` scratch buffer used only for ``mj_kinematics``;
    nothing here steps physics, renders, or touches any run state.  The scratch
    starts from ``model.qpos0`` so unrelated joints hold valid default poses.
    """

    def __init__(self, xml_path):
        import mujoco

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.ee_body = self.model.body(EE_BODY).id
        self.arm_qposadr = [int(self.model.jnt_qposadr[self.model.actuator(name).id])
                            for name in ARM_JOINTS]
        self.data.qpos[:] = self.model.qpos0
        mujoco.mj_kinematics(self.model, self.data)

    def ee_xy(self, joint_state):
        """End-effector XY from served joint angles; (..., 5) -> (..., 2)."""
        states = _check_states(joint_state)
        single = states.ndim == 1
        flat = states.reshape(-1, len(ARM_JOINTS))
        out = np.empty((len(flat), 2), dtype=np.float64)
        import mujoco

        for row, state in enumerate(flat):
            self.data.qpos[:] = self.model.qpos0
            for adr, value in zip(self.arm_qposadr, state):
                self.data.qpos[adr] = value
            mujoco.mj_kinematics(self.model, self.data)
            out[row] = self.data.xpos[self.ee_body, :2]
        return out[0] if single else out.reshape(*states.shape[:-1], 2)


def _pair(anchor_xy, deltas, name_anchor, name_deltas):
    anchor = _check_xy(anchor_xy, name_anchor)
    delta = _check_xy(deltas, name_deltas)
    try:
        np.broadcast_shapes(anchor.shape[:-1], delta.shape[:-1])
    except ValueError:
        raise ValueError(f"{name_anchor} {anchor.shape} and {name_deltas} {delta.shape} "
                         "frames disagree") from None
    return anchor, delta


def relative_from_absolute(anchor_xy, action_xy):
    """Dataset-side conversion: absolute mocap commands -> EE-relative deltas.

    One anchor may cover a whole action chunk (anchor ``(2,)`` with actions
    ``(H, 2)``) - the plan's one-anchor-per-chunk rule - or pair frame-wise.
    """
    anchor, actions = _pair(anchor_xy, action_xy, "anchor_xy", "action_xy")
    return actions - anchor


def absolute_from_relative(anchor_xy, delta_xy):
    """Executor-side conversion: predicted EE-relative deltas -> absolute commands.

    Same broadcast rule as :func:`relative_from_absolute`; a whole chunk is
    reconstructed against the single stored anchor of its generating frame.
    """
    anchor, deltas = _pair(anchor_xy, delta_xy, "anchor_xy", "delta_xy")
    return anchor + deltas


def validate_against_episode(fk, episode_npz, frames=None):
    """Recompute the admission check on one recorded expert episode.

    Returns the max/mean absolute FK error in metres against the episode's
    recorded ``ee_xy``.  Read-only over the episode archive.
    """
    with np.load(episode_npz, allow_pickle=False) as arrays:
        joint_state = arrays["joint_state"]
        ee_xy = arrays["ee_xy"]
        qpos = arrays["qpos"]
    if frames is not None:
        joint_state, ee_xy, qpos = joint_state[:frames], ee_xy[:frames], qpos[:frames]
    if not np.array_equal(joint_state, qpos[:, :len(ARM_JOINTS)]):
        raise ValueError("served joint_state no longer equals qpos[:, :5]; mapping drift")
    error = np.abs(fk.ee_xy(joint_state) - ee_xy)
    return {"frames": len(joint_state), "max_error_m": float(error.max()),
            "mean_error_m": float(error.mean())}


# ---------------------------------------------------------------------------
# M01: the single ABS/EE_REL representation difference
# ---------------------------------------------------------------------------

def _spatial_core():
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from spatial import core

    return core


def _verify_cache(core, cache, expected_hash):
    """Mirror CachedDataset's integrity checks before reading a cache directory."""
    if core.file_hash(cache / "cache.json") != expected_hash:
        raise ValueError("cache metadata drift: " + str(cache))
    meta = core.read_json(cache / "cache.json")
    for name, expected in meta["files"].items():
        if core.file_hash(cache / name) != expected:
            raise ValueError("cache file drift: " + str(cache) + "/" + name)
    return meta


def window_relative_deltas(state, action, fk, chunk_size=CHUNK_SIZE):
    """Training targets under the plan's one-anchor-per-chunk rule.

    Returns ``(frames, chunk_size, 2)`` with ``out[t, h] = action[min(t+h, n-1)] - e_t``
    where ``e_t = fk(state[t])`` is the anchor of the observation frame that produced
    the window (plan section 5.2).  Padded tail rows repeat the last command, exactly
    like the frozen ``CachedDataset.batch`` window they replace.
    """
    state = _check_states(state)
    action = _check_xy(action, "action")
    if len(state) != len(action):
        raise ValueError(f"state {len(state)} and action {len(action)} frames disagree")
    anchor = fk.ee_xy(state)                                   # (frames, 2)
    index = np.minimum(np.arange(len(action))[:, None] + np.arange(chunk_size)[None, :],
                       len(action) - 1)                        # (frames, chunk)
    return action[index] - anchor[:, None, :]


def relative_action_stats(bundle, fk, chunk_size=CHUNK_SIZE):
    """Train-only statistics of window-anchored deltas over the bundle's train split.

    Caches are integrity-checked before reading.  The result carries the same
    mean/std/min/max schema the frozen ``prepare_bundle`` uses for absolute actions.
    """
    from pathlib import Path

    core = _spatial_core()
    data = core.read_json(Path(core.inside(core.ROOT, bundle)))
    deltas = []
    for episode_id in data["train_ids"]:
        row = data["catalog"][episode_id]
        cache = Path(core.inside(core.ROOT, row["cache"]))
        _verify_cache(core, cache, row["cache_hash"])
        state = np.load(cache / "joint_state.npy", mmap_mode="r")[:row["frames"]]
        action = np.load(cache / "action_xy.npy", mmap_mode="r")[:row["frames"]]
        deltas.append(window_relative_deltas(np.asarray(state, dtype=np.float64),
                                             np.asarray(action, dtype=np.float64),
                                             fk, chunk_size).reshape(-1, 2))
    x = np.concatenate(deltas)
    return {"mean": x.mean(0).tolist(), "std": np.maximum(x.std(0), 1e-6).tolist(),
            "min": x.min(0).tolist(), "max": x.max(0).tolist()}


def build_ee_relative_bundle(src_bundle, out_bundle, fk, chunk_size=CHUNK_SIZE):
    """Write the EE-relative stats twin of a scoped bundle.  Never overwrites.

    The twin reuses the source catalog byte-for-byte - same caches, same ids, same
    split lineage - and replaces only ``stats.action``: mean/min/max recomputed from
    window-anchored deltas, per-axis ``std`` inherited from the source bundle as the
    shared physical scale ``S`` (plan section 6.3 item 5: per-arm mean, one scale).
    """
    from pathlib import Path

    core = _spatial_core()
    src_path = Path(core.inside(core.ROOT, src_bundle))
    out_path = Path(core.inside(core.ROOT, out_bundle))
    if out_path.exists():
        raise FileExistsError("EE-relative bundle must not overwrite existing paths")
    source = core.read_json(src_path)
    if source.get("schema") not in ("student-data-v1", "student-data-v3-scoped"):
        raise ValueError("expected a student-data-v1 or student-data-v3-scoped bundle")
    rel = relative_action_stats(src_path, fk, chunk_size)
    stats = dict(source["stats"])
    stats["action"] = {"mean": rel["mean"], "std": list(source["stats"]["action"]["std"]),
                       "min": rel["min"], "max": rel["max"]}
    bundle = dict(source, stats=stats)
    core.write_json(out_path, bundle)
    return out_path


class EeRelativePre:
    """Training-side conversion injected through the frozen contract's ``pre`` slot.

    Wraps the arm's standard pre-processor.  On every raw batch it first re-expresses
    the absolute action window against the FK anchor of each row's own observation
    frame, then delegates to the inner pre-processor (normalization with the EE-relative
    statistics).  Runs exactly once per micro-batch inside ``preprocess_once``, after
    image augmentation and before any normalization; state, images and the pad mask
    pass through untouched.
    """

    def __init__(self, inner, fk):
        self.inner = inner
        self.fk = fk

    def save_pretrained(self, path):
        """Checkpoint artifact required by the frozen trainer's ``save_checkpoint``.

        Delegates to the inner REL-stats processor (the serving-relevant
        normalization) and adds an audit marker naming the wrapper's code identity.
        The wrapper itself is reconstructed deterministically at every process start
        by the RC0 ``build_model`` injection, so resume needs no stored wrapper
        state.
        """
        self.inner.save_pretrained(path)
        from pathlib import Path

        marker = Path(path) / "ee_relative_wrapper.json"
        marker.write_text(json.dumps({
            "wrapper": "research/generalization/ee_reference_rc0.py:EeRelativePre",
            "conversion": "delta_t = action_window_t - ee_fk(joint_state_t), one anchor per chunk",
            "module_note": "reconstructed by build_model at every training/resume process; "
                           "serving rebuilds it via EeRelativeActPolicy",
        }, indent=1), encoding="utf8")

    def __call__(self, batch):
        import torch

        state = batch["observation.state"]
        action = batch["action"]
        if action.ndim != 3 or action.shape[-1] != 2:
            raise ValueError(f"action window must be (batch, chunk, 2), got {tuple(action.shape)}")
        raw = state.detach().cpu().numpy().astype(np.float64)
        anchor = self.fk.ee_xy(raw)                            # (batch, 2)
        delta = action.detach().cpu().numpy().astype(np.float64) - anchor[:, None, :]
        converted = dict(batch)
        converted["action"] = torch.as_tensor(delta, dtype=action.dtype, device=action.device)
        return self.inner(converted)


class EeRelativeActBinding:
    """Anchor state for one EE-relative ACT rollout.

    ``observe_new_chunk`` stores the anchor of the observation frame whose forward
    pass generated the current chunk; ``decode`` adds that stored anchor to every
    denormalized delta popped from the chunk.  ``reset`` clears the anchor at episode
    boundaries; nothing here consumes RNG or touches the environment.
    """

    def __init__(self):
        self.anchor = None

    def observe_new_chunk(self, joint_state, fk):
        anchor = fk.ee_xy(_check_states(joint_state))
        if anchor.shape != (2,):
            raise ValueError("chunk anchor must come from a single observation frame")
        self.anchor = np.asarray(anchor, dtype=np.float64)
        return self.anchor

    def decode(self, delta_xy):
        if self.anchor is None:
            raise ValueError("no chunk anchor bound; call observe_new_chunk first")
        return absolute_from_relative(self.anchor, _check_xy(delta_xy, "delta_xy"))

    def reset(self):
        self.anchor = None


class EeRelativeActPolicy:
    """Duck-type wrapper around a loaded ACT policy for the EE-relative arm.

    Contract for serving assembly (frozen at M02): the wrapper is placed as the
    policy element of the serving bundle and applies ``post`` itself, so the
    caller's outer postprocessor must be an identity pass-through - otherwise
    denormalization would run twice.  On every ``select_action`` the wrapper
    recovers the raw joint state from the normalized tensor (affine inverse of the
    state statistics), refreshes the chunk anchor exactly when the underlying
    action queue is empty (i.e. that call generates a new chunk), denormalizes the
    popped delta with ``post``, and adds the stored chunk anchor.  Temporal
    ensembling re-anchors per step and is refused rather than silently
    mis-anchored.
    """

    def __init__(self, policy, post, stats, fk, binding=None):
        self.policy = policy
        self.post = post
        self.fk = fk
        self.binding = binding if binding is not None else EeRelativeActBinding()
        if not hasattr(policy, "_action_queue"):
            raise ValueError("EE-relative serving requires the queued ACT path "
                             "(temporal ensembling would re-anchor every step)")
        self._state_mean = np.asarray(stats["observation.state"]["mean"], dtype=np.float64)
        self._state_std = np.asarray(stats["observation.state"]["std"], dtype=np.float64)

    def reset(self):
        self.policy.reset()
        self.binding.reset()

    def _raw_joint_state(self, tensor):
        import torch

        state = tensor["observation.state"]
        array = state.detach().cpu().numpy().astype(np.float64).reshape(-1, len(ARM_JOINTS))
        raw = array * self._state_std + self._state_mean
        if len(raw) != 1:
            raise ValueError("serving batches must carry exactly one observation frame")
        return raw[0]

    def select_action(self, tensor):
        import torch

        raw_state = self._raw_joint_state(tensor)
        new_chunk = len(self.policy._action_queue) == 0
        value = self.post(self.policy.select_action(tensor))
        if isinstance(value, dict):
            value = value["action"]
        row = value[0]
        if hasattr(row, "detach"):
            row = row.detach().cpu().numpy()
        delta = np.asarray(row, dtype=np.float64)
        if new_chunk:
            self.binding.observe_new_chunk(raw_state, self.fk)
        action = self.binding.decode(delta)
        return torch.from_numpy(np.asarray(action, dtype=np.float32)).unsqueeze(0)
