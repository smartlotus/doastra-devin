"""Single intervention: 4x L1 on valid raw abs(dx)>0.2 labels.

The existing ACT forward is called exactly once, preserving its posterior,
KL term and padded-slot denominator. A temporary output hook observes its
already computed prediction; it does not make another model call.
"""
import numpy as np


def weights(raw_targets, is_pad, multiplier=4.0):
    raw = np.asarray(raw_targets)
    pad = np.asarray(is_pad)
    if raw.ndim != 3 or raw.shape[1:] != (16, 4) or pad.shape != raw.shape[:2]:
        raise ValueError('Expected B*16*4 targets and B*16 pad mask')
    if pad.dtype != np.bool_ or not np.isfinite(raw).all() or multiplier not in (1.0, 4.0):
        raise ValueError('Finite raw labels, bool mask and registered multiplier required')
    result = np.ones(raw.shape, dtype=np.float64)
    selected = (np.abs(raw[:, :, 0]) > .2) & ~pad
    result[:, :, 0][selected] = multiplier
    return result


def reference_loss(prediction, normalized_target, raw_target, is_pad, kl, multiplier=4.0):
    """CPU arithmetic oracle only; denominator includes every padded slot."""
    pred, target = np.asarray(prediction), np.asarray(normalized_target)
    w = weights(raw_target, is_pad, multiplier)
    if pred.shape != w.shape or target.shape != w.shape:
        raise ValueError('Prediction/target shape differs')
    if not np.isfinite(pred).all() or not np.isfinite(target).all() or not np.isfinite(kl):
        raise ValueError('Nonfinite objective input')
    return float((np.abs(pred-target) * (~is_pad)[:, :, None] * w).mean() + 10.0*kl)


def weighted_forward(policy, batch, raw_target, multiplier=4.0):
    """Autograd-preserving delta to the unchanged original ACTPolicy.forward."""
    import torch
    if policy.config.kl_weight != 10.0 or not policy.config.use_vae:
        raise ValueError('Original VAE and KL10 required')
    raw = raw_target.detach().cpu().numpy()
    pad = batch['action_is_pad'].detach().cpu().numpy()
    # Predicate uses the original raw labels, never de-normalized float32 labels.
    selected = weights(raw, pad, multiplier)[:, :, 0] != 1.0
    captured = []
    def capture(_module, _inputs, output):
        captured.append(output[0])
    handle = policy.model.register_forward_hook(capture)
    try:
        original_loss, original_metrics = policy(batch)
    finally:
        handle.remove()
    if len(captured) != 1 or tuple(captured[0].shape) != tuple(batch['action'].shape):
        raise ValueError('Expected one unchanged ACT model forward')
    if multiplier == 1.0:
        return original_loss, original_metrics
    mask = torch.as_tensor(selected, device=batch['action'].device)
    errors = torch.nn.functional.l1_loss(batch['action'], captured[0], reduction='none')
    # Same 256 denominator at B=4: no divide by valid labels or sum of weights.
    extra = ((multiplier-1.0)*errors[:, :, 0]*mask).sum() / batch['action'].numel()
    return original_loss+extra, {**original_metrics, 'dx_weight_extra':float(extra.detach())}
