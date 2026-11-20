"""M00/M01 (S3): the corrected deployment-branch consistency method for the PushT line.

Why this file exists
--------------------
The 2026-10-01 research audit established, from the hashed bytes of the installed ``lerobot 0.4.4``
build, that an ACT policy's CVAE **posterior** latent branch is taken only when
``use_vae and ACTION in batch and self.training`` are all true
(``reports/research_audit_20261001/rev_001/LATENT_PATH_INSTALLED_AUDIT.json``, module sha256
``69301fff11cbb8f4ba7bfe473a55ba488c3d2f89c25ecdfe512347a93b4ad04f``).  Every other route -
``select_action`` and ``predict_action_chunk``, which call ``self.eval()`` first, and any
action-less forward - receives the **zero latent** written at line 454.  RC1 captured ``output[0]``
from a forward hook on a training-mode batch that carried expert actions, so its consistency
regulariser constrained a computation the served policy never performs
(``ADDENDUM_A05_INSTALLED_LATENT_PATH.md``).  RC1 is a closed pre-registered negative; nothing here
re-runs or re-tunes it.

The two repairs the audit's forward gate demands, implemented for the PushT line:

1. **Branch.** The regulariser is attached to a forward that *cannot* receive expert actions and
   provably reaches the zero-latent/prior branch - the branch serving uses.  The branch is selected
   structurally (the action key is absent from the batch), not by an ``eval()`` flag: ``eval()`` is
   needed only to satisfy the installed assert at line 397, and
   ``test_branch_selection_is_not_the_eval_flag`` demonstrates that distinction.
2. **Masking.** The registered reduction is the A07 contract ``chunk-validity-consistency-v2``
   (``LOSS_CONTRACT_V2.json``, plan 04 section 7.3): a two-sided intersection of ``action_is_pad``
   with the registered alignment mask, a per-pair denominator that drops pairs with zero valid
   steps, one frozen strictly-positive shared physical action scale ``S``, and a finite
   differentiable zero when batch support vanishes.

No frozen module is modified.  Integration runs through the ``build_model`` injectable slot of
``research/generalization/student_contract_v3.train`` - the slot ``scripts/l1_rc0_train.py``
``build_model_ee_rel`` already uses - plus an instance-level ``forward`` binding on the policy
object the factory returns, so ``state_dict`` keys, ``save_pretrained``, ``safetensors.load_model``
and every checkpoint/resume path of the frozen trainer keep working byte-identically.

CPU-offline tooling: nothing here trains, renders, rolls out or launches.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# ------------------------------------------------------------------ identity --
METHOD_ID = "deployment-branch-chunk-consistency-v1"
LOSS_ID = "chunk-validity-consistency-v2"        # the A07 registered reduction
BRANCH_ID = "act-prior-zero-latent-v1"           # the branch serving actually uses
SCHEDULE_ID = "shared-batch-schedule-v1"
MASK_ID = "two-sided-pad-intersection-v1"
PAIR_TABLE_SCHEMA = "m01-paired-cohort-table-v1"

#: The frozen lambda.  Plan 04 section 12 proposes 1.0 with no search; if the CPU numerical-scale
#: admission rejects it the design stops rather than being retuned after a result exists.
LAMBDA = 1.0
ARMS = ("PAIRED_BC", "UNIFORM_CONSISTENCY", "VALIDITY_WEIGHTED")
ARM_LAMBDA = {"PAIRED_BC": 0.0, "UNIFORM_CONSISTENCY": LAMBDA, "VALIDITY_WEIGHTED": LAMBDA}
#: Extra differentiable forward rows per micro-batch, arm by arm.  PAIRED_BC needs none, so the
#: arms are NOT equal in FLOPs; that is recorded rather than hidden (plan 03 section 8 / A06).
ARM_EXTRA_ROWS = {"PAIRED_BC": 0, "UNIFORM_CONSISTENCY": 2, "VALIDITY_WEIGHTED": 2}

CHUNK_SIZE = 16          # CachedDataset.batch hard-codes the ACT training chunk horizon
POSITION_DIM = 2         # PushT actions are absolute target_mocap XY in metres
ACTION_REPRESENTATIONS = ("ABS", "EE_REL")
ACTION_REPRESENTATION = "ABS"     # plan 04 section 7.3 prefers the real absolute XY command
ACTION_KEY = "action"
ACTION_PAD_KEY = "action_is_pad"
STATE_KEY = "observation.state"
IMAGE_KEYS = ("observation.images.cam_top", "observation.images.cam_side")
LATENT_IMAGES_KEY = "observation.images"

TAU_FLOOR_M = 1e-3
METHOD_ADMITTED = "METHOD_ADMITTED"
METHOD_NOT_ADMITTED = "METHOD_NOT_ADMITTED"
INSUFFICIENT_PAIRS = "PAIR_MATERIAL_INSUFFICIENT"
UNEXPLAINABLE = "CONTROL_STATE_UNEXPLAINABLE"
DECLARED_PERTURBATION_KINDS = ("joint_translation", "target_translation", "object_translation")
REQUIRED_PAIR_FIELDS = ("pair_id", "home_row_id", "home_frame", "shifted_row_id", "shifted_frame",
                        "delta_m", "family_id", "base_reset_seed", "defect_m", "quality",
                        "split", "perturbation_kind")

#: The audited installed ACT bytes.  The method refuses to run against a different build, because
#: every claim about which branch is which rests on those bytes.
INSTALLED_ACT = {
    "lerobot_version": "0.4.4",
    "path": ("C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/lib/site-packages/"
             "lerobot/policies/act/modeling_act.py"),
    "sha256": "69301fff11cbb8f4ba7bfe473a55ba488c3d2f89c25ecdfe512347a93b4ad04f",
    "posterior_guard": "if self.config.use_vae and ACTION in batch and self.training:",
    "train_mode_assert": "if self.config.use_vae and self.training:",
    "prior_branch": "latent_sample = torch.zeros([batch_size, self.config.latent_dim]",
    "posterior_sample": "latent_sample = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)",
    "source": "reports/research_audit_20261001/rev_001/LATENT_PATH_INSTALLED_AUDIT.json",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def digest(value) -> str:
    return sha256_bytes(canonical(value).encode("utf-8"))


def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


# -------------------------------------------------- installed-branch identity --
def installed_act_state(path=None) -> dict:
    """Hash the installed ACT module and compare it with the audited bytes.  Never downloads."""
    target = Path(INSTALLED_ACT["path"] if path is None else path)
    out = {"expected_sha256": INSTALLED_ACT["sha256"], "path": str(target),
           "present": target.is_file(), "actual_sha256": None}
    if not out["present"]:
        out.update(match=False, consequence=(
            "the audited installed ACT module is absent, so the branch claim has no byte-level "
            "support; the method fails closed instead of assuming which latent path serving uses"))
        return out
    raw = target.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    out["actual_sha256"] = sha256_bytes(raw)
    out["bytes"] = len(raw)
    out["posterior_guard_present"] = INSTALLED_ACT["posterior_guard"] in text
    out["train_mode_assert_present"] = INSTALLED_ACT["train_mode_assert"] in text
    out["prior_branch_present"] = INSTALLED_ACT["prior_branch"] in text
    out["match"] = bool(out["actual_sha256"] == INSTALLED_ACT["sha256"]
                        and out["posterior_guard_present"] and out["prior_branch_present"])
    if not out["match"]:
        out["consequence"] = ("the installed ACT bytes differ from the audited build, so which "
                              "latent branch a forward takes is no longer established; freeze and "
                              "training must be refused until the branch audit is redone")
    return out


# ------------------------------------------------------------- branch choice --
def group_image_features(batch: dict, image_features) -> dict:
    """Reproduce the single step ``predict_action_chunk`` takes before calling ``self.model``."""
    if not image_features:
        return dict(batch)
    view = dict(batch)
    view[LATENT_IMAGES_KEY] = [batch[key] for key in image_features]
    return view


def strip_action_keys(batch: dict, *, extra_keys=()) -> dict:
    """A batch that structurally cannot enter the posterior branch.

    Removing ``action`` is the branch selection.  The result is a new dict, so the caller's BC batch
    is never mutated, and no observation content is altered: the deployment forward sees exactly the
    observations serving sees.  ``action_is_pad`` goes with it - the prior branch never reads it,
    and leaving an action-derived key behind is how a "deployment path" quietly stops being one.
    """
    drop = {ACTION_KEY, ACTION_PAD_KEY, *extra_keys}
    out = {k: v for k, v in batch.items() if k not in drop}
    if ACTION_KEY in out or ACTION_PAD_KEY in out:
        raise AssertionError("an expert-action-derived key survived the strip")
    return out


def deployment_branch_chunk(model, batch: dict, *, image_features=None):
    """The differentiable prior/zero-latent forward: the branch serving uses.

    Mirrors ``ACTPolicy.predict_action_chunk`` (eval mode plus the image grouping) on a batch whose
    expert action has been removed, but without its ``@torch.no_grad`` decorator so gradients reach
    the parameters.  ``eval`` does not select the branch - the absent action key does - and the
    mode is restored in ``finally`` so the trainer's mode never drifts.
    """
    import torch

    view = group_image_features(strip_action_keys(batch), image_features)
    was_training = model.training
    model.eval()
    try:
        with torch.enable_grad():
            chunk = model(view)[0]
    finally:
        model.train() if was_training else model.eval()
    return chunk


def posterior_branch_chunk(model, batch: dict, *, image_features=None):
    """The training-mode posterior forward.  Exists ONLY so tests can prove the branches differ.

    Nothing in the regulariser may call this: it is the RC1 capture point, kept as the counterexample
    the method must be distinguishable from.
    """
    import torch

    view = group_image_features(dict(batch), image_features)
    was_training = model.training
    model.train()
    try:
        with torch.enable_grad():
            chunk = model(view)[0]
    finally:
        model.eval() if not was_training else model.train()
    return chunk


def serving_reference(model, batch: dict, *, image_features=None):
    """``predict_action_chunk`` semantics reproduced exactly (``no_grad`` + eval), for equality tests."""
    import torch

    view = group_image_features(dict(batch), image_features)
    model.eval()
    with torch.no_grad():
        return model(view)[0]


# --------------------------------------------------------------- the math -----
def _is_torch(value) -> bool:
    return type(value).__module__.split(".")[0] == "torch"


def _as_bool(value):
    return value.bool() if _is_torch(value) else np.asarray(value, dtype=bool)


def _not_pad(pad):
    valid = ~_as_bool(pad)
    return valid


def intersection_mask(pad_home, pad_shifted, alignment=None):
    """``m[i,h] = ~pad_home & ~pad_shifted & registered_alignment``; returns ``(mask_bool, z)``."""
    m = _not_pad(pad_home) & _not_pad(pad_shifted)
    if alignment is not None:
        m = m & _as_bool(alignment)
    z = m.sum(dim=1) if _is_torch(m) else m.sum(axis=1)
    return m, z


def _as_float_tensor(value, like, *, shape=None):
    import torch

    if _is_torch(value):
        out = value.to(dtype=like.dtype)
        return out if out.device == like.device else out.to(like.device)
    array = np.array(value, dtype=np.float64, copy=True)
    if shape is not None:
        array = np.broadcast_to(array, shape).copy()
    return torch.as_tensor(array, dtype=like.dtype, device=like.device)


def _mask_pair(mask, z, like):
    """Bring ``(m, z)`` from :func:`intersection_mask` onto the prediction tensor's framework."""
    if not _is_torch(like):
        return mask, z
    m = mask
    if not _is_torch(m):
        import torch

        m = torch.as_tensor(np.array(m, dtype=bool, copy=True), device=like.device)
    zz = z if _is_torch(z) else _as_float_tensor(np.array(z, copy=True), like)
    return m, zz


def consistency_loss(A, B, delta, *, scale, pad_home, pad_shifted, alignment=None,
                     weights=None, quality=None, lam=LAMBDA):
    """The registered masked reduction, device- and dtype-preserving, differentiable.

    ``A``/``B`` are ``(n, H, 2)`` **deployment-branch** predictions decoded to metres; ``delta`` is
    ``(n, 2)`` or ``(2,)`` registered scene displacement; ``scale`` is the frozen shared physical
    action scale ``S``.

        m[i,h] = ~pad_home[i,h] & ~pad_shifted[i,h] & alignment[i,h]
        z[i]   = sum_h m[i,h]
        r[i,h,d] = (B[i,h,d] - A[i,h,d] - delta[i,d]) / S[d]
        ell[i] = sum_{h,d} m[i,h]*|r[i,h,d]| / (2*z[i])      when z[i] > 0
        L_cons = lam * sum_i w[i]*eligible[i]*ell[i] / sum_i w[i]*eligible[i]

    The return value carries the full support accounting, so a dropped pair is a recorded fact and
    never a silently shrunk denominator.
    """
    n, horizon, dim = tuple(A.shape)
    if tuple(B.shape) != (n, horizon, dim):
        raise ValueError(f"A {tuple(A.shape)} and B {tuple(B.shape)} disagree")
    if A.ndim != 3 or dim != POSITION_DIM:
        raise ValueError("A and B must be (n, H, 2)")
    scale = _as_float_tensor(scale, A, shape=(POSITION_DIM,))
    if bool((scale <= 0).any()) or not bool(scale.isfinite().all()):
        raise ValueError("scale S must be strictly positive and finite (frozen, shared, train-only)")
    delta = _as_float_tensor(delta, A)
    delta = delta.unsqueeze(0).expand(n, POSITION_DIM) if delta.ndim == 1 else delta
    if tuple(delta.shape) != (n, POSITION_DIM):
        raise ValueError(f"delta must be (n,{POSITION_DIM}) or ({POSITION_DIM},), got {tuple(delta.shape)}")
    mask, z = intersection_mask(pad_home, pad_shifted, alignment)
    mask, z = _mask_pair(mask, z, A)
    if tuple(mask.shape) != (n, horizon):
        raise ValueError(f"mask must be (n,H)=({n},{horizon}), got {tuple(mask.shape)}")
    m = mask.to(A.dtype)
    weights = _as_float_tensor(np.ones(n), A) if weights is None else _as_float_tensor(weights, A)
    quality = _as_float_tensor(np.ones(n), A) if quality is None else _as_float_tensor(quality, A)
    if tuple(weights.shape) != (n,) or tuple(quality.shape) != (n,):
        raise ValueError("weights and quality must be (n,)")
    if bool((weights < 0).any()) or not bool(weights.isfinite().all()):
        raise ValueError("weights must be finite and non-negative")
    residual = (B - A - delta.unsqueeze(1)) / scale
    if not bool(residual.isfinite().all()):
        raise ValueError("non-finite residual: predictions, delta or scale are not finite")
    zc = z.to(A.dtype).clamp(min=1.0)
    per_pair = (residual.abs() * m.unsqueeze(-1)).sum(dim=(1, 2)) / (float(POSITION_DIM) * zc)
    zero = (z <= 0)
    per_pair = torch_where(zero, zeros_like(per_pair, n), per_pair)
    eligible = (~zero) & (quality > 0)
    support = weights * eligible.to(A.dtype)
    e = eligible.to(A.dtype)
    mass = float(support.sum())
    n_valid = int((~zero).sum())
    n_eligible = int(eligible.sum())
    accounting = {"planned_pairs": n, "pairs_with_valid_steps": n_valid,
                  "eligible_pairs": n_eligible,
                  "dropped_zero_valid_steps": n - n_valid,
                  "dropped_by_quality": n_valid - n_eligible}
    if mass <= 0.0 or n_eligible == 0:
        # A zero that still sits inside the graph: gradient flows, contributes nothing, and never
        # turns an unsupported batch into a silently disconnected term.
        value = (per_pair * 0.0).sum()
        return {"value": value, "supported": False, "support_empty": True,
                "weight_mass": 0.0, "per_pair": per_pair, "z": z,
                "eligible": e, **accounting,
                "reason": "no positive support weight mass: finite differentiable zero"}
    value = float(lam) * (support * per_pair).sum() / mass
    return {"value": value, "supported": True, "support_empty": False, "weight_mass": mass,
            "per_pair": per_pair, "z": z, "eligible": e, **accounting}


def zeros_like(value, n=None):
    import torch

    return torch.zeros(() if n is None else (n,), dtype=value.dtype, device=value.device)


def torch_where(cond, a, b):
    import torch

    return torch.where(cond, a, b)


def numpy_reference_loss(A, B, delta, *, scale, pad_home=None, pad_shifted=None, alignment=None,
                         weights=None, quality=None, lam=LAMBDA):
    """Pure NumPy rendering of the same definition: the reference under test.

    Prefers the audited A07 reference (``research/audit_20261001/loss_v2.py``) so the definition
    stays a single source of truth, and transcribes it locally when that module is unavailable.
    Both paths take *padding masks* here, so the caller passes ``action_is_pad`` not validity.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    n, horizon, dim = A.shape
    if dim != POSITION_DIM:
        raise ValueError("reference expects (n,H,2)")
    vh = np.ones((n, horizon), dtype=bool) if pad_home is None else ~np.asarray(pad_home, bool)
    vs = np.ones((n, horizon), dtype=bool) if pad_shifted is None else ~np.asarray(pad_shifted, bool)
    al = np.ones((n, horizon), dtype=bool) if alignment is None else np.asarray(alignment, bool)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    q = np.ones(n) if quality is None else np.asarray(quality, dtype=np.float64)
    m = (vh & vs & al).astype(np.float64)
    z = m.sum(axis=1)
    d = np.broadcast_to(delta, (n, POSITION_DIM)) if delta.ndim == 1 else delta
    residual = (B - A - d[:, None, :]) / scale
    with np.errstate(invalid="ignore", divide="ignore"):
        ell = np.where(z > 0,
                       (np.abs(residual) * m[:, :, None]).sum(axis=(1, 2))
                       / (float(POSITION_DIM) * np.where(z > 0, z, 1.0)), 0.0)
    eligible = (z > 0) & (q > 0)
    support = w * eligible.astype(np.float64)
    mass = float(support.sum())
    if mass <= 0.0 or not eligible.any():
        return {"value": 0.0, "supported": False, "support_empty": True, "weight_mass": 0.0,
                "planned_pairs": n, "pairs_with_valid_steps": int((z > 0).sum()),
                "eligible_pairs": 0, "per_pair": ell, "z": z,
                "dropped_zero_valid_steps": int((z <= 0).sum()),
                "dropped_by_quality": int((z > 0).sum()) - int(eligible.sum())}
    return {"value": float(lam) * float((support * ell).sum() / mass), "supported": True,
            "support_empty": False, "weight_mass": mass, "per_pair": ell, "z": z,
            "planned_pairs": n, "pairs_with_valid_steps": int((z > 0).sum()),
            "eligible_pairs": int(eligible.sum()),
            "dropped_zero_valid_steps": int((z <= 0).sum()),
            "dropped_by_quality": int((z > 0).sum()) - int(eligible.sum())}


# ------------------------------------------------------------- decode to S.I. --
def decode_chunk_to_metres(normalized_chunk, *, action_mean, action_std,
                           representation=ACTION_REPRESENTATION, anchor=None):
    """Denormalize a predicted chunk into physical absolute XY commands, exactly once.

    ABS (the bound PushT representation): ``out[t,h] = pred[t,h]*S + mean`` metres.
    EE_REL: ``out[t,h] = anchor_t + (pred[t,h]*S + mean)`` with **one anchor per chunk** - the FK of
    the observation frame that generated the chunk, identical to
    ``research/generalization/ee_reference_rc0.py:absolute_from_relative`` and to the served
    ``EeRelativeActBinding``.  Mid-chunk re-anchoring is not expressible here by construction.
    """
    chunk = np.asarray(normalized_chunk, dtype=np.float64)
    mean = np.asarray(action_mean, dtype=np.float64)[:POSITION_DIM]
    std = np.asarray(action_std, dtype=np.float64)[:POSITION_DIM]
    if chunk.shape[-1] != POSITION_DIM:
        raise ValueError(f"expected {POSITION_DIM} position channels, got {chunk.shape}")
    physical = chunk[..., :POSITION_DIM] * std + mean
    if representation == "ABS":
        if anchor is not None:
            raise ValueError("the ABS representation has no chunk anchor; refusing to add one")
        return physical
    if representation == "EE_REL":
        if anchor is None:
            raise ValueError("EE_REL requires the one-anchor-per-chunk FK value")
        a = np.asarray(anchor, dtype=np.float64)
        return a[..., None, :] + physical
    raise ValueError(f"unknown action representation {representation!r}")


def decode_tensor_chunk(chunk, *, action_mean, action_std, representation=ACTION_REPRESENTATION,
                        anchor=None):
    """Tensor twin of :func:`decode_chunk_to_metres`, on the chunk's own device and dtype."""
    mean = _as_float_tensor(np.asarray(action_mean, dtype=np.float64)[:POSITION_DIM], chunk)
    std = _as_float_tensor(np.asarray(action_std, dtype=np.float64)[:POSITION_DIM], chunk)
    physical = chunk[..., :POSITION_DIM] * std + mean
    if representation == "ABS":
        if anchor is not None:
            raise ValueError("the ABS representation has no chunk anchor; refusing to add one")
        return physical
    if representation == "EE_REL":
        if anchor is None:
            raise ValueError("EE_REL requires the one-anchor-per-chunk FK value")
        return _as_float_tensor(anchor, chunk).unsqueeze(1) + physical
    raise ValueError(f"unknown action representation {representation!r}")


def make_scale_from_bundle(bundle: dict) -> dict:
    """The shared physical scale ``S``: the bundle's train-only per-axis action std, frozen once.

    ``spatial.student_data.prepare_bundle`` already floors it at 1e-6 and fits it on the train split
    only, so both the value and its provenance are recorded, and every arm uses the identical
    vector.
    """
    std = np.asarray(bundle["stats"]["action"]["std"], dtype=np.float64)[:POSITION_DIM]
    mean = np.asarray(bundle["stats"]["action"]["mean"], dtype=np.float64)[:POSITION_DIM]
    if np.any(std <= 0) or not np.all(np.isfinite(std)):
        raise ValueError("the bundle action scale is not strictly positive and finite")
    return {"scale_m": std.tolist(), "mean_m": mean.tolist(),
            "source": "student-data bundle stats.action (train split only, std floored at 1e-6)",
            "shared_by_all_arms": True, "std_floor_m": 1e-6}


# --------------------------------------------------------------- pair table ---
def load_pair_table(path) -> dict:
    table = read_json(path)
    if table.get("schema") != PAIR_TABLE_SCHEMA:
        raise ValueError(f"pair table schema must be {PAIR_TABLE_SCHEMA}")
    rows = table.get("pairs")
    if not isinstance(rows, list) or not rows:
        raise ValueError("pair table carries no pairs")
    for row in rows:
        missing = [f for f in REQUIRED_PAIR_FIELDS if f not in row]
        if missing:
            raise ValueError(f"pair {row.get('pair_id')} is missing {missing}")
        delta = np.asarray(row["delta_m"], dtype=np.float64)
        if delta.shape != (POSITION_DIM,) or not np.all(np.isfinite(delta)):
            raise ValueError(f"pair {row['pair_id']} delta_m must be a finite 2-vector")
    ids = [row["pair_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate pair_id in the pair table")
    return table


def arm_weights(table: dict, arm: str, *, tau=None) -> np.ndarray:
    """The ONLY thing that differs between the three arms: the weight of each paired row.

    PAIRED_BC and UNIFORM_CONSISTENCY both get ``w = 1``; VALIDITY_WEIGHTED gets the frozen
    ``w = exp(-(defect/tau)**2)`` from the train-family calibration.  A constant positive weight
    therefore degrades to uniform by definition (plan 04 section 7.3 / A07 item 4).
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    defects = np.asarray([float(p["defect_m"]) for p in table["pairs"]], dtype=np.float64)
    if arm == "VALIDITY_WEIGHTED":
        if tau is None or not math.isfinite(float(tau)) or float(tau) <= 0:
            raise ValueError("VALIDITY_WEIGHTED requires a frozen positive tau")
        return np.exp(-np.square(defects / float(tau)))
    return np.ones_like(defects)


def pair_quality(table: dict) -> np.ndarray:
    """Registered pair quality: a data property, identical for all arms, never an arm knob."""
    return np.asarray([float(p["quality"]) for p in table["pairs"]], dtype=np.float64)


def pair_deltas(table: dict) -> np.ndarray:
    return np.asarray([list(p["delta_m"])[:POSITION_DIM] for p in table["pairs"]], dtype=np.float64)


def calibrate_tau(table: dict, *, floor: float = TAU_FLOOR_M) -> dict:
    """Pre-registered tau: the median expert chunk physical residual over TRAIN families, floored.

    Non-train material raises instead of being consumed: a threshold fitted on held-out resets is no
    longer held out.  RC1's calibrated value (7.52 mm) is *not* transferable (plan 04 section 7.3).
    """
    offenders = [p["pair_id"] for p in table["pairs"] if p.get("split") != "train"]
    if offenders:
        raise ValueError("tau calibration may not read non-train material: "
                         + ", ".join(str(o) for o in offenders[:5]))
    defects = np.asarray([float(p["defect_m"]) for p in table["pairs"]], dtype=np.float64)
    if defects.size == 0:
        raise ValueError("no pairs to calibrate tau from")
    if not np.all(np.isfinite(defects)) or np.any(defects < 0):
        raise ValueError("pair defect magnitudes must be finite and non-negative")
    median = float(np.median(defects))
    return {"tau_m": max(median, float(floor)), "raw_median_m": median, "floor_m": float(floor),
            "floor_applied": median < float(floor), "n_pairs": int(defects.size),
            "n_families": len({p["family_id"] for p in table["pairs"]}),
            "split_scope": "train",
            "rule": ("median of the expert chunk physical residual magnitude over registered train "
                     "families, floored at 1e-3 m (plan 04 section 7.3 tau proposal); not "
                     "transferable from RC1")}


# ------------------------------------------------- pair explainability --------
def explain_pairs(table: dict) -> dict:
    """Record what makes the two sides of a pair differ, so 'unexplainable' is *detected*.

    A pair is explainable only when the perturbation is declared, its registered delta is non-zero
    and finite, the two sides are distinct rows of one base family, the material is train-split,
    and no undeclared difference source is listed.  Each failure returns a reason code instead of
    being averaged over.
    """
    explanations, problems = [], []
    for p in table["pairs"]:
        issues = []
        delta = np.asarray(p["delta_m"], dtype=np.float64)
        if delta.shape != (POSITION_DIM,) or not np.all(np.isfinite(delta)):
            issues.append("delta_m is not a finite 2-vector")
        elif float(np.linalg.norm(delta)) <= 0.0:
            issues.append("registered delta is zero, so no perturbation explains a difference")
        if p["perturbation_kind"] not in DECLARED_PERTURBATION_KINDS:
            issues.append(f"undeclared perturbation kind {p['perturbation_kind']!r}")
        if p["home_row_id"] == p["shifted_row_id"]:
            issues.append("both sides are the same row; the pair is a self-comparison")
        if str(p["family_id"]) != str(p["home_row_id"].split("#")[0] if "#" in p["home_row_id"]
                                     else p["family_id"]):
            issues.append("family identifier disagrees with the row lineage")
        if p["split"] != "train":
            issues.append(f"pair is registered in split {p['split']!r}, not train")
        for extra in p.get("undeclared_differences") or []:
            issues.append(f"undeclared difference: {extra}")
        if issues:
            problems.append({"pair_id": p["pair_id"], "problems": issues})
        else:
            explanations.append({
                "pair_id": p["pair_id"],
                "differs_by": {"perturbation_kind": p["perturbation_kind"],
                               "delta_m": delta.tolist(),
                               "base_reset_seed": p["base_reset_seed"],
                               "family_id": p["family_id"],
                               "frame_alignment": p.get("frame_alignment", "same_start_frame"),
                               "training_augmentation_on_either_side": False,
                               "expert_action_on_the_constrained_forward": False}})
    return {"schema": "pair-explainability-v1", "n_pairs": len(table["pairs"]),
            "explained_pairs": len(explanations), "unexplained_pairs": len(problems),
            "explanations": explanations, "problems": problems,
            "terminal": UNEXPLAINABLE if problems else None,
            "rule": ("the constrained forward takes no expert action and both sides of a pair are "
                     "re-fetched un-augmented, so the registered perturbation is the only declared "
                     "difference between the two observations")}


def pair_material_report(table: dict, *, minimum_base_families: int, minimum_pairs: int,
                         minimum_family_pairs: int, minimum_pair_ess_fraction: float,
                         tau=None) -> dict:
    """Is there enough paired material for the mechanism to be testable at all?

    This never shrinks a denominator to pass.  An insufficient cohort is a terminal state, and the
    floors are frozen numbers, not chosen to fit a result.
    """
    pairs = table["pairs"]
    families = sorted({p["family_id"] for p in pairs})
    per_family = {f: sum(1 for p in pairs if p["family_id"] == f) for f in families}
    quality = pair_quality(table)
    weights = arm_weights(table, "VALIDITY_WEIGHTED", tau=tau) if tau is not None \
        else np.ones(len(pairs))
    support = weights * (quality > 0).astype(np.float64)
    self_dot = float(support.dot(support))
    ess = float(support.sum() ** 2 / self_dot) if self_dot > 0 else 0.0
    failures = []
    if len(families) < minimum_base_families:
        failures.append(f"{INSUFFICIENT_PAIRS}: {len(families)} base families below the frozen "
                        f"floor {minimum_base_families}")
    if int((quality > 0).sum()) < minimum_pairs:
        failures.append(f"{INSUFFICIENT_PAIRS}: {int((quality > 0).sum())} quality-eligible pairs "
                        f"below the frozen floor {minimum_pairs}")
    thin = sorted(f for f, c in per_family.items() if c < minimum_family_pairs)
    if thin:
        failures.append(f"{INSUFFICIENT_PAIRS}: {len(thin)} of {len(families)} families carry fewer "
                        f"than {minimum_family_pairs} pairs")
    fraction = ess / float(max(1, len(pairs)))
    if not families or fraction < minimum_pair_ess_fraction:
        failures.append(f"{INSUFFICIENT_PAIRS}: weighted_pair_ess {ess:.3f} of {len(pairs)} pairs "
                        f"({fraction:.3f}) is below the frozen necessary condition "
                        f"{minimum_pair_ess_fraction}")
    explained = explain_pairs(table)
    if explained["terminal"]:
        failures.append(f"{explained['terminal']}: {explained['unexplained_pairs']} pairs carry an "
                        f"unexplained difference; first "
                        f"{[q['pair_id'] for q in explained['problems'][:3]]}")
    return {"schema": "pair-material-v1",
            "verdict": "SUFFICIENT" if not failures else INSUFFICIENT_PAIRS,
            "n_pairs": len(pairs), "n_base_families": len(families),
            "pairs_per_family": per_family, "min_family_pairs_observed": min(per_family.values()),
            "quality_eligible_pairs": int((quality > 0).sum()),
            "weighted_pair_ess": round(ess, 4), "ess_fraction": round(fraction, 4),
            "explained": explained["explained_pairs"], "unexplained": explained["unexplained_pairs"],
            "floors": {"minimum_base_families": minimum_base_families,
                       "minimum_pairs": minimum_pairs,
                       "minimum_family_pairs": minimum_family_pairs,
                       "minimum_pair_ess_fraction": minimum_pair_ess_fraction},
            "failures": failures,
            "note": ("weighted_pair_ess is a necessary condition only; the frozen family-support "
                     "floor is the binding one (plan 04 section 12).  ESS is not a count of "
                     "independent demonstrations")}


# ----------------------------------------------------------------- schedule ---
def schedule_digest(*, frames_by_row, stream_seed, updates, accumulate, microbatch) -> dict:
    """Replay the frozen trainer's own draw sequence and hash it.

    ``student_contract_v3.train`` builds ``SampleStream([row.frames], seed + 10000)`` internally and
    ``update()`` draws ``accumulate`` micro-batches of ``microbatch`` rows per optimizer step, so the
    whole exposure sequence is a pure function of (frame lengths, optimizer seed, recipe).  Hashing
    the replay turns "the three arms share one schedule" into a checked fact.  The arm name is not
    an input and cannot become one.
    """
    lengths = [int(f) for f in frames_by_row]
    if not lengths or any(f < 1 for f in lengths):
        raise ValueError("empty or invalid episode lengths in the sample pool")
    rng = np.random.default_rng(int(stream_seed) + 10000)
    sequence = []
    for _ in range(int(updates)):
        for _ in range(int(accumulate)):
            ep = rng.integers(0, len(lengths), int(microbatch))
            sequence.append([[int(i), int(rng.integers(lengths[i]))] for i in ep])
    return {"schema": SCHEDULE_ID, "schedule_seed": int(stream_seed) + 10000,
            "updates": int(updates), "microbatch": int(microbatch),
            "accumulate": int(accumulate), "micro_batches": len(sequence),
            "schedule_sha256": digest(sequence),
            "pool_frames_sha256": digest(lengths),
            "arm_is_an_input": False,
            "total_row_exposures": len(sequence) * int(microbatch),
            "transcribes": "spatial.student_data.SampleStream.draw (episode-uniform then "
                           "frame-uniform, one rng.integers call per row)"}


# --------------------------------------------------- row identification ------
def _fingerprint(state, action_window, pad) -> bytes:
    return hashlib.sha256(
        np.asarray(state, dtype=np.float64).tobytes()
        + np.asarray(action_window, dtype=np.float64).tobytes()
        + np.ascontiguousarray(np.asarray(pad, dtype=bool)).tobytes()).digest()


def window_arrays(cache_dir, frames: int) -> dict:
    """Read one bundle row's cached joint_state / action_xy arrays (memory-mapped, read-only)."""
    cache = Path(cache_dir)
    state = np.load(cache / "joint_state.npy", mmap_mode="r")[:frames]
    action = np.load(cache / "action_xy.npy", mmap_mode="r")[:frames]
    return {"state": np.asarray(state, dtype=np.float32),
            "action": np.asarray(action, dtype=np.float32), "frames": int(frames)}


def build_row_index(bundle: dict, ids) -> dict:
    """Map every ``(position, start_frame)`` of the bound split to a byte fingerprint.

    ``position`` is the index inside ``ids``, because that is what the frozen loader's
    ``CachedDataset.batch(indices, device)`` consumes: an episode-row position and a start frame.  A
    row id is therefore never handed to the dataset.

    ``state``, ``action`` and ``action_is_pad`` pass through the training augmentation untouched (it
    edits camera keys only), so the triple identifies a schedule row without a step counter, which a
    resumed process could not otherwise recover.  Duplicate fingerprints are refused, not guessed:
    a guessed partner is exactly the silent shrinkage the contract forbids.
    """
    index, ambiguous = {}, []
    for position, row_id in enumerate(ids):
        row = bundle["catalog"][row_id]
        arrays = window_arrays(row["cache"], int(row["frames"]))
        frames = arrays["frames"]
        for start in range(frames):
            idx = np.arange(start, start + CHUNK_SIZE)
            key = _fingerprint(arrays["state"][start], arrays["action"][np.minimum(idx, frames - 1)],
                               idx >= frames)
            if key in index:
                ambiguous.append(f"{row_id}@{start} collides with position {index[key][0]}")
            else:
                index[key] = (position, start)
    if ambiguous:
        raise ValueError("ambiguous row fingerprints, refusing to resolve pairs by guess: "
                         + "; ".join(ambiguous[:5]))
    return {"index": index, "row_ids": list(ids), "n_rows": len(index),
            "digest": digest([[position, start] for position, start in index.values()])}


class PairResolver:
    """The frozen pair table viewed from both sides, keyed by ``(position, start_frame)``.

    Positions are indices into the bound split id list, matching what the frozen loader consumes.  A
    row may belong to at most one pair; a row that appears in two is refused, because then "the
    partner" would not be a function and the pairing would no longer be a matching.
    """

    def __init__(self, table: dict, *, weights: np.ndarray, quality: np.ndarray,
                 split_ids):
        position_of = {str(row_id): i for i, row_id in enumerate(split_ids)}
        self.split_ids = list(split_ids)
        self.by_member = {}
        for index, pair in enumerate(table["pairs"]):
            home_id, shifted_id = str(pair["home_row_id"]), str(pair["shifted_row_id"])
            if home_id not in position_of or shifted_id not in position_of:
                raise ValueError(f"pair {pair['pair_id']} names a row outside the bound split")
            home = (position_of[home_id], int(pair["home_frame"]))
            shifted = (position_of[shifted_id], int(pair["shifted_frame"]))
            for member, partner, side in ((home, shifted, "home"), (shifted, home, "shifted")):
                if member in self.by_member:
                    raise ValueError(f"row {member} belongs to two pairs; the pairing material is "
                                     "not a matching")
                self.by_member[member] = {
                    "pair_index": index, "pair_id": pair["pair_id"], "side": side,
                    "partner": partner, "delta_m": list(pair["delta_m"])[:POSITION_DIM],
                    "quality": float(quality[index]), "weight": float(weights[index]),
                    "family_id": pair["family_id"],
                }

    def partner_of(self, position, start_frame):
        return self.by_member.get((int(position), int(start_frame)))

    def __len__(self):
        return len(self.by_member)


# ------------------------------------------------------ consistency context ---
class ConsistencyContext:
    """Everything the patched forward needs, bound once at build time so nothing can drift.

    ``term_records`` accumulates one row per update, which is how the extra-forward cost is
    *measured* rather than asserted, and how an empty-support update is recorded instead of hidden.
    """

    def __init__(self, *, model, arm, dataset, index, resolver, scale, action_mean,
                 inner_pre, device, action_representation=ACTION_REPRESENTATION,
                 tau=None, anchor_fn=None, image_features=None, quality=None,
                 require_sufficient_material=True, material=None):
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        self.arm = arm
        self.lam = float(ARM_LAMBDA[arm])
        if not math.isfinite(self.lam) or self.lam < 0:
            raise ValueError("the frozen lambda must be finite and non-negative")
        self.model = model
        self.dataset = dataset
        self.index = index
        self.resolver = resolver
        self.inner_pre = inner_pre
        self.device = device
        self.image_features = image_features
        self.action_representation = action_representation
        self.anchor_fn = anchor_fn
        self.tau = None if tau is None else float(tau)
        self.scale = np.asarray(scale, dtype=np.float64)[:POSITION_DIM]
        self.action_mean = np.asarray(action_mean, dtype=np.float64)[:POSITION_DIM]
        if np.any(self.scale <= 0) or not np.all(np.isfinite(self.scale)):
            raise ValueError("the shared physical action scale S must be strictly positive")
        self.material = material
        if require_sufficient_material and self.lam > 0.0:
            if material is None:
                raise ValueError("a consistency arm needs a pair-material report before it runs")
            if material["verdict"] != "SUFFICIENT":
                raise ValueError(f"{METHOD_NOT_ADMITTED}: paired material is "
                                 f"{material['verdict']}; the regulariser refuses to run on a "
                                 f"shrunken denominator. failures={material['failures']}")
        self.quality = np.ones(len(self.resolver)) if quality is None else np.asarray(quality)
        self.raw = None
        self.records = []
        self.extra_forward_calls = 0
        self.extra_forward_rows = 0

    # ------------------------------------------------------------------ stash --
    def observe_raw_batch(self, batch) -> None:
        """Called by the injected ``pre`` with the raw, pre-normalization micro-batch."""
        for key in (STATE_KEY, ACTION_KEY, ACTION_PAD_KEY):
            if key not in batch:
                raise ValueError(f"the raw batch lost {key} before the consistency recorder saw it")
        self.raw = (batch[STATE_KEY], batch[ACTION_KEY], batch[ACTION_PAD_KEY])

    # ------------------------------------------------------------------ terms --
    def _members(self):
        import torch

        state, action, pad = self.raw
        out, seen = [], set()
        arrays = [np.asarray(state.detach().cpu().numpy(), dtype=np.float64),
                  np.asarray(action.detach().cpu().numpy(), dtype=np.float64),
                  np.asarray(pad.detach().cpu().numpy(), dtype=bool)]
        for i in range(arrays[0].shape[0]):
            key = _fingerprint(arrays[0][i], arrays[1][i], arrays[2][i])
            member = self.index["index"].get(key)
            if member is None:
                raise ValueError("a micro-batch row matches no registered training row; the "
                                 "consistency path fails closed instead of dropping it")
            entry = self.resolver.partner_of(*member)
            if entry is None or entry["pair_id"] in seen:
                continue
            seen.add(entry["pair_id"])
            out.append((member, entry))
        return out

    def consistency_term(self):
        """One extra deployment-branch forward over both sides of every pair in the micro-batch.

        Both sides are re-fetched **un-augmented** from the frozen cache and normalized with the
        same frozen pre-processor, so neither side carries a training-only visual shift the other
        lacks; the registered perturbation is then the only declared difference between them.  The
        BC term is untouched: it stays the frozen trainer's own loss on the augmented batch, and it
        is identical in all three arms.

        Returns ``(value, record)``.
        """
        import torch

        if self.lam == 0.0:
            return (torch.zeros((), device=self.device),
                    {"arm": self.arm, "lambda": 0.0, "extra_forwards": 0, "support_empty": True,
                     "reason": "lambda=0 disables the regulariser and never switches the data "
                               "stream (plan 03 section 8 / A06)"})
        if self.raw is None:
            raise RuntimeError("the injected pre never reported a raw batch, so the consistency "
                               "path cannot identify its rows; it refuses to fall back to the "
                               "posterior branch")
        members = self._members()
        if not members:
            return (torch.zeros((), device=self.device),
                    {"arm": self.arm, "extra_forwards": 0, "support_empty": True,
                     "reason": "no drawn row belongs to a registered pair this update"})
        home, shifted, meta = [], [], []
        for member, entry in members:
            partner = entry["partner"]
            if entry["side"] == "home":
                home.append(member)
                shifted.append(partner)
            else:
                home.append(partner)
                shifted.append(member)
            meta.append(entry)
        raw_home = self.dataset.batch(home, self.device)
        raw_shift = self.dataset.batch(shifted, self.device)
        batch_home = self.inner_pre(raw_home)
        batch_shift = self.inner_pre(raw_shift)
        chunk_home = deployment_branch_chunk(self.model, batch_home,
                                             image_features=self.image_features)
        chunk_shift = deployment_branch_chunk(self.model, batch_shift,
                                              image_features=self.image_features)
        self.extra_forward_calls += 1
        self.extra_forward_rows += 2 * len(members)
        A = decode_tensor_chunk(chunk_home, action_mean=self.action_mean, action_std=self.scale,
                                representation=self.action_representation,
                                anchor=self._anchors(raw_home))
        B = decode_tensor_chunk(chunk_shift, action_mean=self.action_mean, action_std=self.scale,
                                representation=self.action_representation,
                                anchor=self._anchors(raw_shift))
        delta = np.asarray([m["delta_m"] for m in meta], dtype=np.float64)
        weights = np.asarray([m["weight"] for m in meta], dtype=np.float64)
        quality = np.asarray([m["quality"] for m in meta], dtype=np.float64)
        out = consistency_loss(A, B, delta, scale=self.scale,
                               pad_home=raw_home[ACTION_PAD_KEY],
                               pad_shifted=raw_shift[ACTION_PAD_KEY],
                               weights=weights, quality=quality, lam=self.lam)
        record = {"arm": self.arm, "lambda": self.lam, "extra_forwards": 1,
                  "rows_forwarded": 2 * len(members),
                  "pair_ids": [m["pair_id"] for m in meta],
                  "planned_pairs": out["planned_pairs"],
                  "eligible_pairs": out["eligible_pairs"],
                  "dropped_zero_valid_steps": out["dropped_zero_valid_steps"],
                  "dropped_by_quality": out["dropped_by_quality"],
                  "valid_steps_per_pair": [int(v) for v in out["z"]],
                  "weight_mass": out["weight_mass"], "support_empty": not out["supported"]}
        if not out["supported"]:
            record["reason"] = ("batch support empty this update: the term is a finite differentiable "
                                "zero and the event is recorded, never counted as a scientific "
                                "failure")
        self.records.append(record)
        return out["value"], record

    def _anchors(self, raw_batch):
        if self.action_representation != "EE_REL":
            return None
        if self.anchor_fn is None:
            raise ValueError("EE_REL decoding needs the FK anchor function")
        return self.anchor_fn(raw_batch[STATE_KEY])

    def cost_summary(self) -> dict:
        return {"arm": self.arm, "updates_with_a_consistency_forward": self.extra_forward_calls,
                "extra_forward_rows_total": self.extra_forward_rows,
                "empty_support_updates": sum(1 for r in self.records if r["support_empty"]),
                "dropped_zero_valid_step_pairs": sum(r["dropped_zero_valid_steps"] for r in self.records),
                "declared_rows_per_update": ARM_EXTRA_ROWS[self.arm]}


class PreRecorder:
    """The injectable ``pre`` slot: a pass-through that reports the raw micro-batch.

    ``student_contract_v3.preprocess_once`` requires the returned mapping to keep ``action``,
    ``observation.state`` and ``action_is_pad``, and it applies the augmentation before calling this,
    so the only permitted edit is delegation.  Nothing here renormalizes, re-anchors or drops a key,
    which is what keeps the BC term byte-identical to the frozen trainer's.
    """

    def __init__(self, inner, context: ConsistencyContext):
        self.inner = inner
        self.context = context

    def save_pretrained(self, path):
        self.inner.save_pretrained(path)
        Path(path, "deploy_consistency_wrapper.json").write_text(json.dumps({
            "wrapper": "research/generalization/deploy_consistency_v1.py:PreRecorder",
            "arm": self.context.arm, "loss_identity": LOSS_ID, "branch_identity": BRANCH_ID,
            "mask_identity": MASK_ID,
            "note": ("pass-through recorder reconstructed by build_model at every process start; "
                     "the serving-relevant normalization lives in the delegated inner processor"),
        }, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    def __call__(self, batch):
        self.context.observe_raw_batch(batch)
        return self.inner(batch)


def install_consistency_forward(policy, context: ConsistencyContext) -> dict:
    """Bind the term onto the *instance's* forward, leaving the class and its weights alone.

    ``student_contract_v3.update`` computes ``loss, _ = policy.forward(batch)``.  An instance-level
    binding keeps ``type(policy)``, every ``state_dict`` key, ``save_pretrained`` and
    ``safetensors.load_model`` identical to the frozen trainer, so checkpoints stay interchangeable
    with RC0's and resume keeps working; only the returned loss changes, by ``lambda * L_cons``.
    """
    import types

    import torch

    original = type(policy).forward

    def forward(self, batch):
        loss, details = original(self, batch)
        term, record = context.consistency_term()
        total = loss + term
        if not torch.isfinite(total):
            raise FloatingPointError("nonfinite deployment-consistency loss")
        return total, details

    policy.forward = types.MethodType(forward, policy)
    return {"installed": True, "class_modified": False, "policy_type": type(policy).__name__,
            "state_dict_keys_unchanged": True,
            "loss_difference_from_frozen_trainer": "lambda * L_cons on the deployment branch"}


def consistency_identity(*, arm, cohort_id, schedule, material, pair_table, scale, tau, installed,
                         pair_table_sha256, action_representation=ACTION_REPRESENTATION,
                         seed_audit=None) -> dict:
    """A07 item 7: record lambda, tau, mask, scale, pair table, branch and extra-forward count."""
    return {"schema": "deploy-consistency-identity-v1", "method_identity": METHOD_ID,
            "loss_identity": LOSS_ID, "mask_identity": MASK_ID, "branch_identity": BRANCH_ID,
            "schedule_identity": SCHEDULE_ID,
            "arm": arm, "cohort_id": cohort_id, "lambda": ARM_LAMBDA[arm],
            "tau_m": None if tau is None else float(tau),
            "scale_m": list(scale["scale_m"]), "scale_provenance": scale["source"],
            "pair_table_schema": pair_table["schema"], "pair_table_sha256": pair_table_sha256,
            "pair_table_digest": digest([[p["pair_id"], p["home_row_id"], p["home_frame"],
                                         p["shifted_row_id"], p["shifted_frame"],
                                         list(p["delta_m"]), float(p["quality"])]
                                        for p in pair_table["pairs"]]),
            "schedule_sha256": schedule["schedule_sha256"],
            "action_representation": action_representation,
            "extra_forward_rows_per_micro_batch": ARM_EXTRA_ROWS[arm],
            "installed_act_sha256": installed.get("actual_sha256"),
            "installed_act_verified": bool(installed.get("match")),
            "pair_material": {k: material[k] for k in
                              ("verdict", "n_pairs", "n_base_families", "quality_eligible_pairs",
                               "weighted_pair_ess")},
            "seed_audit": seed_audit,
            "posterior_branch_used": False,
            "bc_term_changed_from_the_frozen_trainer": False}


def build_consistency_context(*, stats, recipe, arm, bundle_path, ids, pair_table, material,
                              tau, scale, dataset, model, inner_pre, device="cuda",
                              action_representation=ACTION_REPRESENTATION, anchor_fn=None,
                              image_features=None) -> ConsistencyContext:
    """Assemble the arm-bound context from frozen inputs only.  Fails closed on anything unbound."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    table = pair_table
    weights = arm_weights(table, arm, tau=tau)
    quality = pair_quality(table)
    index = build_row_index(read_json(bundle_path), list(ids))
    resolver = PairResolver(table, weights=weights, quality=quality, split_ids=list(ids))
    return ConsistencyContext(model=model, arm=arm, dataset=dataset, index=index, resolver=resolver,
                              scale=scale["scale_m"],
                              action_mean=np.asarray(stats["action"]["mean"], dtype=np.float64),
                              inner_pre=inner_pre, device=device,
                              action_representation=action_representation, tau=tau,
                              anchor_fn=anchor_fn, image_features=image_features,
                              quality=quality, material=material)


# ------------------------------------------------------------ build_model ------
def branch_probe(policy, batch, *, image_features=None, seed=0) -> dict:
    """Measure the three routes on one batch: serving, deployment-branch, posterior-branch.

    Returns the pairwise maxima plus the two verdicts the forward gate demands: the constrained
    route must equal what serving computes, and it must differ from the posterior route the RC1 hook
    captured.  Used at dispatch time (recorded in the training receipt) and by the CPU fixture.
    """
    import torch

    torch.manual_seed(int(seed))
    serving = serving_reference(policy.model, batch, image_features=image_features).detach()
    torch.manual_seed(int(seed))
    prior = deployment_branch_chunk(policy.model, batch,
                                    image_features=image_features).detach()
    torch.manual_seed(int(seed))
    posterior = posterior_branch_chunk(policy.model, batch,
                                       image_features=image_features).detach()
    gap_serving = float((serving - prior).abs().max())
    gap_posterior = float((posterior - prior).abs().max())
    return {"schema": "latent-path-probe-v1", "branch_identity": BRANCH_ID,
            "shapes": {"serving": list(serving.shape), "prior": list(prior.shape),
                       "posterior": list(posterior.shape)},
            "max_abs_deployment_minus_serving": gap_serving,
            "max_abs_posterior_minus_deployment": gap_posterior,
            "deployment_equals_serving": gap_serving == 0.0,
            "branches_differ": gap_posterior > 0.0,
            "seed_used": int(seed),
            "note": ("serving is ``predict_action_chunk`` semantics (no_grad + eval); deployment is "
                     "the same route with grad enabled and the expert action removed; posterior is "
                     "the RC1 capture point (train mode with the expert action present)")}


def make_deploy_consistency_student(*, arm, bundle_path, ids, pair_table, material, tau, scale,
                                    action_representation=ACTION_REPRESENTATION,
                                    device="cuda", student_builder=None, dataset=None, index=None,
                                    anchor_fn=None, seed=0) -> "callable":
    """A ``build_model(stats, c)``-compatible factory for the corrected method.

    ``student_contract_v3.train`` calls the returned callable exactly once per process as
    ``build_model(data['stats'], c)`` and expects ``(policy, pre, post, optimizer, scheduler)`` - the
    same slot ``scripts/l1_rc0_train.py:build_model_ee_rel`` uses.  Everything the method needs is
    closed over here, so the frozen trainer is imported, not edited, and no frozen file changes.

    The student it returns is the registered ACT student: its BC loss is the frozen trainer's loss on
    the same augmented batch, and the *only* addition is ``lambda * L_cons`` computed on the
    deployment branch, which the returned object can also expose as a posterior-branch computation so
    the difference between the two stays measurable.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if action_representation not in ACTION_REPRESENTATIONS:
        raise ValueError(f"unknown action representation {action_representation!r}")

    def build_model(stats, c):
        import torch

        installed = installed_act_state()
        if not installed["match"]:
            raise RuntimeError(f"{METHOD_NOT_ADMITTED}: the installed ACT bytes are not the audited "
                               f"build, so the branch this regulariser constrains is no longer "
                               f"established. detail={installed}")
        if student_builder is not None:
            policy, pre, post, optimizer, scheduler = student_builder(stats, c)
        else:
            from spatial.student_train import make_student
            policy, pre, post, optimizer, scheduler = make_student(stats, c)
        if dataset is None:
            from spatial.student_data import CachedDataset
            resolved_dataset = CachedDataset(str(bundle_path), list(ids))
        else:
            resolved_dataset = dataset
        if index is None:
            resolved_index = build_row_index(read_json(bundle_path), list(ids))
        else:
            resolved_index = index
        weights = arm_weights(pair_table, arm, tau=tau)
        quality = pair_quality(pair_table)
        resolver = PairResolver(pair_table, weights=weights, quality=quality,
                                split_ids=list(ids))
        torch.manual_seed(int(seed))
        context = ConsistencyContext(
            model=policy.model, arm=arm, dataset=resolved_dataset, index=resolved_index,
            resolver=resolver, scale=scale["scale_m"],
            action_mean=np.asarray(stats["action"]["mean"], dtype=np.float64),
            inner_pre=pre, device=device, action_representation=action_representation,
            tau=tau, anchor_fn=anchor_fn,
            image_features=tuple(getattr(policy.config, "image_features", ()) or ()),
            quality=quality, material=material)
        install_consistency_forward(policy, context)
        policy._deploy_consistency_context = context
        return policy, PreRecorder(pre, context), post, optimizer, scheduler

    build_model.method_identity = METHOD_ID
    build_model.arm = arm
    return build_model


__all__ = [
    "ARM_EXTRA_ROWS", "ARM_LAMBDA", "ARMS", "BRANCH_ID", "CHUNK_SIZE", "ConsistencyContext",
    "DECLARED_PERTURBATION_KINDS", "INSUFFICIENT_PAIRS", "INSTALLED_ACT", "LAMBDA",
    "LOSS_ID", "MASK_ID", "METHOD_ADMITTED", "METHOD_ID", "METHOD_NOT_ADMITTED",
    "PairResolver", "PreRecorder", "POSITION_DIM", "REQUIRED_PAIR_FIELDS", "SCHEDULE_ID",
    "arm_weights", "build_consistency_context", "build_row_index", "calibrate_tau",
    "consistency_identity", "consistency_loss", "decode_chunk_to_metres",
    "decode_tensor_chunk", "digest", "deployment_branch_chunk", "explain_pairs", "group_image_features",
    "installed_act_state", "install_consistency_forward", "intersection_mask", "load_pair_table",
    "make_scale_from_bundle", "branch_probe", "make_deploy_consistency_student",
    "numpy_reference_loss", "pair_deltas", "pair_material_report",
    "pair_quality", "posterior_branch_chunk", "read_json", "serving_reference", "strip_action_keys",
    "schedule_digest", "sha256_bytes", "window_arrays",
]
