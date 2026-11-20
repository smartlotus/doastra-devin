"""Execution-aligned losses for dense six-frame temporal groups."""
import torch


def aligned_predictions(predictions):
    """Select the prediction from each context that targets the group's time t.

    ``predictions`` is [B, 6 contexts, 6 lanes, 2 actions]. Context i starts at
    t-5+i, so its lane (5-i) predicts the common physical target t.
    """
    if predictions.ndim != 4 or predictions.shape[1:] != (6, 6, 2):
        raise ValueError('expected [B,6,6,2] predictions')
    return torch.stack([predictions[:, i, 5 - i] for i in range(6)], dim=1)


def ensemble_weights(device, dtype, decay=0.01):
    ages = torch.arange(5, -1, -1, device=device, dtype=dtype)
    return torch.exp(-float(decay) * ages).div(torch.exp(-float(decay) * ages).sum())


def losses(predictions, labels, *, beta=0.02, decay=0.01, execution_lambda=1.0):
    """Return dense supervised and common-time execution losses.

    Labels are [B,6 contexts,6 lanes,2], in normalized action coordinates.
    ``execution_lambda`` is frozen by the F4 contract and is not a search axis.
    """
    if labels.shape != predictions.shape:
        raise ValueError('predictions and labels shape mismatch')
    smooth = torch.nn.functional.smooth_l1_loss(predictions, labels, beta=beta, reduction='none')
    supervised = smooth.mean()
    aligned = aligned_predictions(predictions)
    weights = ensemble_weights(predictions.device, predictions.dtype, decay)
    executed = (aligned * weights.view(1, 6, 1)).sum(dim=1)
    target = labels[:, 5, 0]  # context t's first lane is the actual action at t
    execution = torch.nn.functional.smooth_l1_loss(executed, target, beta=beta)
    total = (supervised + float(execution_lambda) * execution) / (1.0 + float(execution_lambda))
    return {'total': total, 'supervised': supervised, 'execution': execution,
            'executed': executed, 'weights': weights}
