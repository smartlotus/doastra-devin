"""RC1 candidate mechanism: expert-supported local spatial consistency (plan §5.3).

Design contract (bound BEFORE any RC1 result exists; task card L1-M05):

* Real expert pairs only — a home episode and a small-translation episode recorded by the
  same audited expert under the same task contract, aligned by a preregistered progress
  rule.  No image editing, no synthetic counterfactuals.
* Translation-relation defect: ``d_i = (a_i^{E,delta} - a_i^E) - delta``.  A large defect
  is NOT an expert error; it marks pairs where the fixed robot must act differently
  (reachability, approach geometry).  The validity weight ``w_i = exp(-|d_i|^2 / tau^2)``
  therefore DOWN-weights exactly those pairs instead of forcing consistency there.
* Masks ``m_i`` carry preregistered quality flags (alignment hit, phase match).  Weights
  are computed from training experts only — never from student outcomes or test resets.
* The consistency term penalizes a policy whose decoded absolute action does not
  co-translate on weighted pairs: ``L = L_BC + lam * E[w_i * |(pi(o^d) - pi(o)) - d|_1]``.
  Uniform consistency (``w = 1``) and plain BC (``lam = 0``) are the registered controls.
* ``tau`` and ``lam`` are bound from training-queue material before any formal model
  result (one bounded calibration pass, cost recorded); ``ESS = (sum w)^2 / sum w^2`` is
  reported per pair-set and near-zero ESS rejects the candidate rather than being tuned
  away.

This module is CPU-offline machinery for design and fixture tests.  It trains nothing and
authorizes nothing.
"""
from __future__ import annotations

import numpy as np

#: Progress-matched pairing: quantile levels of normalized route progress at which a home
#: frame and a shifted frame are paired when both fall inside the matching window.
PAIR_QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
#: A frame counts as "in contact phase" when the block-to-target distance is below this
#: fraction of the episode's initial distance (preregistered; refine only via amendment).
CONTACT_PROGRESS = 0.7
#: ESS guard: a pair-set whose effective sample size falls below this fraction of the
#: nominal pair count cannot support the weighted arm (candidate rejection, not a tune knob).
ESS_FRACTION_FLOOR = 0.25
#: Preregistered tau floor (metres): defect magnitudes at or below this are treated as
#: perfectly translation-consistent, so a near-perfect expert pair-set cannot make tau
#: degenerate to zero.  Same order as the lab's normalization std floor.
TAU_FLOOR_M = 1e-3


def route_progress(dxy, dxy_start=None):
    """Normalized route progress from the block-target distance; 0 at start, 1 at end."""
    dxy = np.asarray(dxy, dtype=np.float64)
    if dxy.ndim != 1 or len(dxy) < 2:
        raise ValueError("dxy must be a per-frame distance sequence")
    start = float(dxy[0] if dxy_start is None else dxy_start)
    total = start - float(dxy[-1])
    if not np.isfinite(total) or total <= 0:
        raise ValueError("episode must reduce the block-target distance to pair by progress")
    return np.clip((start - dxy) / total, 0.0, 1.0)


def pair_by_progress(home, shifted, delta, quantiles=PAIR_QUANTILES,
                     window=0.05, contact_progress=CONTACT_PROGRESS):
    """Progress-matched expert pairs with preregistered masks.

    ``home``/``shifted`` are dicts with ``actions`` (n,2 absolute mocap XY), ``dxy``
    (n+1 per-frame distances) and ``goal_offset`` (2,) — the recorded rigid offset of the
    shifted episode's task frame relative to home (0 for home).  Returns a list of pair
    dicts with absolute actions, the applied translation ``delta`` and the mask flags.
    """
    delta = np.asarray(delta, dtype=np.float64)
    if delta.shape != (2,) or not np.isfinite(delta).all():
        raise ValueError("delta must be a finite 2-vector")
    progress = {name: route_progress(spec["dxy"]) for name, spec in
                (("home", home), ("shifted", shifted))}
    pairs = []
    for q in quantiles:
        picks = {}
        for name in ("home", "shifted"):
            prog = progress[name]
            idx = int(np.argmin(np.abs(prog - q)))
            if abs(prog[idx] - q) > window:
                break
            picks[name] = idx
        if len(picks) != 2:
            continue
        home_idx, shifted_idx = picks["home"], picks["shifted"]
        phase_match = (prog_phase(progress["home"][home_idx], contact_progress)
                       == prog_phase(progress["shifted"][shifted_idx], contact_progress))
        pairs.append({
            "quantile": q,
            "home_index": home_idx, "shifted_index": shifted_idx,
            "action_home": np.asarray(home["actions"][home_idx], dtype=np.float64),
            "action_shifted": np.asarray(shifted["actions"][shifted_idx], dtype=np.float64),
            "delta": delta,
            "mask_alignment": True,
            "mask_phase": bool(phase_match)})
    if not pairs:
        raise ValueError("no progress-matched pairs inside the window; pair validity fails")
    return pairs


def prog_phase(progress, contact_progress):
    return "contact" if progress >= contact_progress else "approach"


def translation_defects(pairs):
    """d_i = (a^{E,delta} - a^E) - delta per pair; (n, 2)."""
    defects = []
    for pair in pairs:
        raw = pair["action_shifted"] - pair["action_home"]
        defects.append(raw - pair["delta"])
    return np.asarray(defects)


def calibrate_tau(defects):
    """Preregistered tau rule: the median defect magnitude over the TRAINING pairs.

    One bounded calibration computed from training experts only; it must be frozen
    before any formal model result and never refit on outcomes.
    """
    defects = np.asarray(defects, dtype=np.float64)
    if defects.ndim != 2 or defects.shape[0] < 4:
        raise ValueError("need at least four training pairs to calibrate tau")
    magnitudes = np.linalg.norm(defects, axis=1)
    return float(max(np.median(magnitudes), TAU_FLOOR_M))


def validity_weights(defects, tau, masks):
    """w_i = exp(-|d_i|^2 / tau^2) * m_i; refuses non-finite or non-positive tau."""
    defects = np.asarray(defects, dtype=np.float64)
    masks = np.asarray(masks, dtype=np.float64)
    tau = float(tau)
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive")
    if defects.shape[0] != masks.shape[0]:
        raise ValueError("defects and masks must pair up")
    magnitudes = np.linalg.norm(defects, axis=1)
    weights = np.exp(-(magnitudes ** 2) / (tau ** 2)) * masks
    return weights


def effective_sample_size(weights):
    weights = np.asarray(weights, dtype=np.float64)
    total = float(weights.sum())
    if total <= 0:
        return 0.0
    return float(total ** 2 / float((weights ** 2).sum()))


def ess_gate(weights, floor=ESS_FRACTION_FLOOR):
    """Candidate rejection: near-zero ESS means the weighted arm degenerates to BC."""
    n = len(np.asarray(weights))
    ess = effective_sample_size(weights)
    return {"ess": ess, "nominal": n, "fraction": ess / max(n, 1),
            "pass": ess / max(n, 1) >= floor, "floor": floor}


def consistency_residual(policy_home, policy_shifted, delta):
    """(pi(o^delta) - pi(o)) - delta; supports per-frame (n,2) or chunk (n,H,2) outputs."""
    delta = np.asarray(delta, dtype=np.float64)
    home = np.asarray(policy_home, dtype=np.float64)
    shifted = np.asarray(policy_shifted, dtype=np.float64)
    if home.shape != shifted.shape:
        raise ValueError("policy outputs must share one shape")
    if delta.shape != (2,):
        raise ValueError("delta must be a 2-vector")
    return shifted - home - delta


def consistency_loss(policy_home, policy_shifted, delta, weights, lam,
                     reduction="weighted_mean"):
    """The weighted L1 consistency term; lam = 0 is the registered BC control."""
    residual = consistency_residual(policy_home, policy_shifted, delta)
    weights = np.asarray(weights, dtype=np.float64)
    lam = float(lam)
    if lam < 0:
        raise ValueError("lam must be non-negative")
    if residual.ndim == 2:
        per_pair = np.linalg.norm(residual, ord=1, axis=1)
    elif residual.ndim == 3:
        per_pair = np.linalg.norm(residual, ord=1, axis=(1, 2))
    else:
        raise ValueError("outputs must be (n,2) or (n,H,2)")
    if reduction != "weighted_mean":
        raise ValueError("only the weighted mean reduction is registered")
    total = float(weights.sum())
    if total <= 0:
        return 0.0
    return lam * float((weights * per_pair).sum() / total)
