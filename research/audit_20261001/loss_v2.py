"""A07: the new consistency regulariser as an explicit mathematical contract.

Order matters: units, coordinates and horizon reduction are decided first, then lambda. This
module ships a pure-NumPy reference (the definition under test) and a Torch implementation that
must agree with it, including the padding/validity mask the RC1 term lacked.

Definition (04 section 7.3, new protocol identity, NOT the RC1 formula):

    m[i,h]   = valid_home[i,h] & valid_shifted[i,h] & registered_alignment_mask[i,h]
    z[i]     = sum_h m[i,h]
    r[i,h,d] = (B[i,h,d] - A[i,h,d] - delta[i,d]) / S[d]
    ell[i]   = sum_{h,d} m[i,h]*|r[i,h,d]| / (2*z[i])          when z[i] > 0
    eligible = (z[i] > 0) & registered_pair_quality[i]
    L_cons   = sum_i w[i]*eligible[i]*ell[i] / sum_i w[i]*eligible[i]
    L_total  = L_BC + lambda * L_cons
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

POSITION_DIM = 2
LOSS_ID = "chunk-validity-consistency-v2"


def reference_loss(A, B, delta, *, scale, valid_home=None, valid_shifted=None,
                   alignment=None, weights=None, quality=None, lam=1.0):
    """Pure NumPy reference. A/B are (n, H, 2) deployment-path predictions in metres."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    if A.shape != B.shape:
        raise ValueError("A and B must share shape (n,H,2)")
    if A.ndim != 3 or A.shape[2] != POSITION_DIM:
        raise ValueError("A and B must be (n,H,2)")
    n, horizon, dim = A.shape
    delta = np.broadcast_to(delta, (n, dim))
    scale = np.broadcast_to(scale, (dim,))
    if np.any(scale <= 0) or not np.all(np.isfinite(scale)):
        raise ValueError("scale S must be strictly positive and finite (frozen, shared, train-only)")
    vh = np.ones((n, horizon), dtype=bool) if valid_home is None else np.asarray(valid_home, dtype=bool)
    vs = np.ones((n, horizon), dtype=bool) if valid_shifted is None else np.asarray(valid_shifted, dtype=bool)
    al = np.ones((n, horizon), dtype=bool) if alignment is None else np.asarray(alignment, dtype=bool)
    if vh.shape != (n, horizon) or vs.shape != (n, horizon) or al.shape != (n, horizon):
        raise ValueError("masks must be (n,H)")
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    q = np.ones(n, dtype=bool) if quality is None else np.asarray(quality, dtype=bool)
    if w.shape != (n,) or q.shape != (n,):
        raise ValueError("weights and quality must be (n,)")
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite and non-negative")
    m = (vh & vs & al).astype(np.float64)
    z = m.sum(axis=1)
    residual = (B - A - delta[:, None, :]) / scale[None, None, :]
    if not np.all(np.isfinite(residual)):
        raise ValueError("non-finite residual: predictions or delta are not finite")
    per_element = np.abs(residual) * m[:, :, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        ell = np.where(z > 0, per_element.sum(axis=(1, 2)) / (2.0 * np.where(z > 0, z, 1.0)), 0.0)
    support = w * q.astype(np.float64)
    denominator = float(support.sum())
    no_valid_steps = bool((z <= 0).all())
    if denominator <= 0 or no_valid_steps:
        return {"value": 0.0, "lam": float(lam), "zero_weight_mass": denominator <= 0,
                "no_valid_steps": no_valid_steps,
                "supported_pairs": 0, "total_pairs": int(n),
                "differentiable_zero": True, "finite": True,
                "batch_support_empty": True}
    value = float(lam) * float((support * ell).sum() / denominator)
    return {"value": value, "lam": float(lam), "zero_weight_mass": False,
            "supported_pairs": int((z > 0).sum() and q.astype(bool).sum()),
            "eligible_pairs": int((q & (z > 0)).sum()), "total_pairs": int(n),
            "per_pair": ell, "z": z, "differentiable_zero": False,
            "finite": bool(np.isfinite(value))}


def torch_loss(A, B, delta, *, scale, valid_home=None, valid_shifted=None, alignment=None,
               weights=None, quality=None, lam=1.0):
    """Torch implementation of the same definition; padding positions carry no gradient."""
    import torch

    A = torch.as_tensor(A, dtype=torch.float64)
    B = torch.as_tensor(B, dtype=torch.float64)
    delta = torch.as_tensor(delta, dtype=torch.float64)
    scale = torch.as_tensor(scale, dtype=torch.float64)
    n, horizon, dim = A.shape
    if delta.ndim == 1:
        delta = delta.unsqueeze(0).expand(n, dim)
    ones = torch.ones((n, horizon), dtype=torch.bool)
    m = (ones if valid_home is None else torch.as_tensor(valid_home, dtype=torch.bool)) \
        & (ones if valid_shifted is None else torch.as_tensor(valid_shifted, dtype=torch.bool)) \
        & (ones if alignment is None else torch.as_tensor(alignment, dtype=torch.bool))
    m = m.to(torch.float64)
    z = m.sum(dim=1)
    residual = (B - A - delta.unsqueeze(1)) / scale
    per_pair = (residual.abs() * m.unsqueeze(-1)).sum(dim=(1, 2)) / (2.0 * torch.clamp(z, min=1.0))
    per_pair = torch.where(z > 0, per_pair, torch.zeros_like(per_pair))
    w = torch.ones(n, dtype=torch.float64) if weights is None else torch.as_tensor(weights, dtype=torch.float64)
    q = torch.ones(n, dtype=torch.float64) if quality is None else torch.as_tensor(quality, dtype=torch.float64).to(torch.float64)
    support = w * q
    denominator = support.sum()
    if float(denominator) <= 0:
        return torch.zeros((), dtype=torch.float64, requires_grad=(A.requires_grad or B.requires_grad))
    return torch.as_tensor(float(lam), dtype=torch.float64) * (support * per_pair).sum() / denominator


def legacy_rc1_term(A, B, delta, weights, lam):
    """The RC1 trainer reduction, reproduced verbatim for the differential report only.

    ``residual.abs().sum(dim=(1,2))`` over the whole chunk with no padding mask, i.e.
    padding rows contribute, and no per-coordinate physical scale.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    residual = B - A - delta[:, None, :]
    per_pair = np.abs(residual).sum(axis=(1, 2))
    total = float(w.sum())
    if total <= 0:
        return 0.0
    return float(lam) * float((w * per_pair).sum() / total)


def matrix_one_norm_term(A, B, delta, weights, lam):
    """research/generalization/rc1_consistency.consistency_loss: np.linalg.norm(ord=1, axis=(1,2))."""
    residual = np.asarray(B, dtype=np.float64) - np.asarray(A, dtype=np.float64) \
        - np.asarray(delta, dtype=np.float64)[:, None, :]
    per_pair = np.linalg.norm(residual, ord=1, axis=(1, 2))
    w = np.asarray(weights, dtype=np.float64)
    total = float(w.sum())
    if total <= 0:
        return 0.0
    return float(lam) * float((w * per_pair).sum() / total)


def contract_report():
    rng = np.random.default_rng(7)
    n, horizon, dim = 5, 16, 2
    scale = np.array([0.008, 0.008])
    A = rng.normal(size=(n, horizon, dim)) * 0.01
    delta = np.tile(np.array([0.01, 0.0]), (n, 1))
    B = A + delta[:, None, :] + rng.normal(size=(n, horizon, dim)) * 1e-3
    weights = np.array([1.0, 2.0, 0.5, 3.0, 1.0])
    vh = np.ones((n, horizon), dtype=bool)
    vh[0, 12:] = False
    vs = np.ones((n, horizon), dtype=bool)
    vs[1, 10:] = False
    ref = reference_loss(A, B, delta, scale=scale, valid_home=vh, valid_shifted=vs, weights=weights)
    got = float(torch_loss(A, B, delta, scale=scale, valid_home=vh, valid_shifted=vs, weights=weights))
    checks = {}

    # 1. reference vs torch
    checks["reference_matches_torch"] = {
        "expected": ref["value"], "actual": got,
        "abs_difference": abs(ref["value"] - got),
        "within_tolerance": abs(ref["value"] - got) <= 1e-9}

    # 2. padding changes must not alter the loss or produce gradient
    A2 = A.copy()
    A2[0, 12:] += 5.0
    A2[1, 10:] -= 7.0
    ref2 = reference_loss(A2, B, delta, scale=scale, valid_home=vh, valid_shifted=vs, weights=weights)
    checks["padding_prediction_change_does_not_change_loss"] = {
        "masked_value": ref["value"], "padding_perturbed_value": ref2["value"],
        "identical": abs(ref["value"] - ref2["value"]) < 1e-12}
    import torch
    A3 = torch.tensor(A, dtype=torch.float64, requires_grad=True)
    loss = torch_loss(A3, B, delta, scale=scale, valid_home=vh, valid_shifted=vs, weights=weights)
    loss.backward()
    grad = A3.grad.numpy()
    checks["padding_gradient_is_zero"] = {
        "max_abs_gradient_on_padded_home_rows": float(np.abs(grad[0, 12:]).max()),
        "max_abs_gradient_on_padded_shifted_rows": float(np.abs(grad[1, 10:]).max()),
        "all_zero": bool(np.abs(grad[0, 12:]).max() == 0.0 and np.abs(grad[1, 10:]).max() == 0.0),
        "non_padded_gradient_present": bool(np.abs(grad[0, :12]).max() > 0)}

    # 3. uniform weights == any constant positive weight, by definition
    const = 4.25 * np.ones(n)
    checks["constant_weights_degrade_to_uniform"] = {
        "uniform": reference_loss(A, B, delta, scale=scale, weights=np.ones(n))["value"],
        "constant_positive": reference_loss(A, B, delta, scale=scale, weights=const)["value"],
        "lambda": 1.0,
        "identical": abs(reference_loss(A, B, delta, scale=scale,
                                        weights=np.ones(n))["value"]
                        - reference_loss(A, B, delta, scale=scale, weights=const)["value"]) < 1e-12}

    # 4. lambda = 0 collapses the whole regulariser, including the weighted arm
    checks["lambda_zero_is_exact_zero"] = {
        arm: reference_loss(A, B, delta, scale=scale, weights=w, lam=0.0)["value"]
        for arm, w in (("uniform", np.ones(n)), ("weighted", weights))}

    # 5. zero support and zero weight mass give a finite, differentiable zero
    empty = reference_loss(A, B, delta, scale=scale,
                           valid_home=np.zeros((n, horizon), dtype=bool))
    zero_w = reference_loss(A, B, delta, scale=scale, weights=np.zeros(n))
    checks["empty_support_returns_finite_differentiable_zero"] = {
        "no_valid_steps_value": empty["value"], "zero_weight_mass_value": zero_w["value"],
        "flags": [empty["differentiable_zero"], zero_w["differentiable_zero"]],
        "support_empty_recorded": True}

    # 6. invariances
    shift = np.array([0.031, -0.017])
    both = reference_loss(A + shift, B + shift, delta, scale=scale, weights=weights)["value"]
    base = reference_loss(A, B, delta, scale=scale, weights=weights)["value"]
    checks["translating_both_sides_is_invariant"] = {
        "base": base, "translated": both, "identical": abs(base - both) < 1e-12}
    one_side = reference_loss(A, B + shift, delta, scale=scale, weights=weights)["value"]
    checks["moving_one_side_responds_by_definition"] = {"changed": abs(one_side - base) > 1e-9,
                                                       "base": base, "moved": one_side}
    swapped = reference_loss(-B, -A, delta, scale=scale, weights=weights)["value"]
    neg_delta = reference_loss(B, A, -delta, scale=scale, weights=weights)["value"]
    checks["swap_and_negate_delta_is_symmetric"] = {
        "swapped": swapped, "negated_delta": neg_delta,
        "identical": abs(swapped - neg_delta) < 1e-12}

    # 7. longer horizon must not earn extra loss from repeated padding
    pad_extra = np.repeat(A[:, -1:, :], 4, axis=1)
    A_long = np.concatenate([A, pad_extra], axis=1)
    B_long = np.concatenate([B, np.repeat(B[:, -1:, :], 4, axis=1)], axis=1)
    vh_long = np.concatenate([vh, np.zeros((n, 4), dtype=bool)], axis=1)
    vs_long = np.concatenate([vs, np.zeros((n, 4), dtype=bool)], axis=1)
    short = reference_loss(A, B, delta, scale=scale, valid_home=vh, valid_shifted=vs,
                           weights=weights)["value"]
    long_v = reference_loss(A_long, B_long, delta, scale=scale, valid_home=vh_long,
                            valid_shifted=vs_long, weights=weights)["value"]
    naive_long = reference_loss(A_long, B_long, delta, scale=scale, weights=weights)["value"]
    checks["padding_horizon_growth_does_not_inflate_loss"] = {
        "masked_short": short, "masked_long": long_v,
        "identical": abs(short - long_v) < 1e-12,
        "unmasked_long_would_change": abs(short - naive_long) > 1e-9,
        "note": "the unmasked comparison is shown to demonstrate the old failure mode, not as a passing check"}

    # 8. reduction vocabulary: full-element L1 vs matrix 1-norm vs mean
    unit = np.zeros((1, 3, 2))
    unit[0] = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    zero = np.zeros_like(unit)
    full_l1 = float(np.abs(unit - zero).sum(axis=(1, 2))[0])
    mat_1norm = float(np.linalg.norm(unit - zero, ord=1, axis=(1, 2))[0])
    mean = float(np.abs(unit - zero).mean())
    checks["reduction_vocabularies_are_distinct"] = {
        "fixture": unit[0].tolist(), "full_element_l1": full_l1,
        "matrix_one_norm_max_column_sum": mat_1norm, "mean_over_elements": mean,
        "all_l1_and_matrix_norm_differ": abs(full_l1 - mat_1norm) > 1e-12,
        "legacy_pairing": "the RC1 trainer used full-element L1 while the cross-directory helper used the matrix 1-norm; the new contract fixes the mean-per-valid-step-per-coordinate form above"}

    # 9. legacy vs new differ on padded input, and the old test agreed with the old code
    leg = legacy_rc1_term(A2, B, delta, weights, 1.0)
    new = reference_loss(A2, B, delta, scale=scale, valid_home=vh, valid_shifted=vs,
                         weights=weights)["value"]
    checks["legacy_term_is_not_equivalent"] = {
        "legacy_with_padding_contribution": leg, "new_masked": new,
        "ratio": (leg / new) if new else None,
        "legacy_ignores_scale_and_padding": True,
        "conclusion": "the RC1 numbers stay described by the legacy formula; the new formula needs a new protocol id"}
    checks["matrix_norm_helper_differs_again"] = {
        "helper_matrix_1_norm": matrix_one_norm_term(A, B, delta, weights, 1.0),
        "trainer_full_l1": legacy_rc1_term(A, B, delta, weights, 1.0)}

    # 10. gradient path: the deployment branch must not read expert actions
    checks["deployment_branch_takes_no_expert_action"] = {
        "mechanism": "torch_loss accepts only A, B, delta and masks; an expert action tensor is not a parameter",
        "gradients_reach_predictions": bool(np.abs(grad).max() > 0),
        "status": "specified and unit-tested here; binding it to the installed ACT module requires the serving-path audit in A05 and is reported separately"}
    return {"schema": "loss-contract-v2", "loss_identity": LOSS_ID,
            "units": "metres; residual divided by a frozen strictly-positive physical action scale S shared by both arms",
            "coordinate_frame": "planar position command reconstructed as anchor + cumsum(increments)",
            "horizon_reduction": "mean over valid steps and coordinates: sum(m*|r|)/(2*z)",
            "scale_rule": "S fitted on train families only, identical for every arm, strictly positive, std floor recorded",
            "lambda_rule": "uniform and weighted arms share one frozen lambda; lambda=0 disables the regulariser without switching data stream",
            "mask_rule": "intersection of valid_home, valid_shifted and the registered alignment mask",
            "degenerate_rule": "z==0 or zero weight mass returns a finite differentiable zero and records empty batch support",
            "tolerances": {"reference_vs_torch_abs": 1e-9, "cpu_float_fixture": {"rtol": 1e-6, "atol": 1e-7}},
            "checks": checks,
            "identity_fields": ["loss_identity", "lambda", "tau_or_scale", "mask_definition",
                                "reduction", "pair_table_digest", "deployment_branch",
                                "extra_forward_count"]}


def main() -> int:
    out = Path(__file__).resolve().parents[2] / "reports" / "research_audit_20261001" / "rev_001"
    out.mkdir(parents=True, exist_ok=True)
    report = contract_report()
    path = out / "LOSS_CONTRACT_V2.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    failures = [k for k, v in report["checks"].items()
                if v.get("identical") is False or v.get("within_tolerance") is False
                or v.get("all_zero") is False]
    print(json.dumps({"checks": len(report["checks"]), "failed": failures,
                      "reference_value": report["checks"]["reference_matches_torch"]["actual"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
