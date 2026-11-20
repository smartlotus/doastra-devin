"""Pure rejected-action telemetry builder for a FUTURE CubePlace run.

Never modify the action, physics, reward, success check, or a frozen contract.
The caller explicitly chooses whether to serialize this diagnostic under a
new run identity. All input arrays are copied to JSON-safe primitive lists.
"""
from __future__ import annotations

import numpy as np

INITIAL_TARGET = [0.22, -0.04, 0.09]
BOX_LOW = np.asarray([0.13, -0.12, 0.012], dtype=np.float64)
BOX_HIGH = np.asarray([0.32, 0.13, 0.21], dtype=np.float64)


def _vec(name, value, shape):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f'{name} must have shape {shape} and all finite entries')
    return a.copy()


def capture_attempt(*, step: int, raw_model_action, post_clip_pre_feedback_action,
                    executed_candidate_action, control_target_before, max_delta: float,
                    accepted: bool, rejection_reason: str | None = None) -> dict:
    """Capture exactly the action attempted by the environment after feedback.

    Pass control_target_before=env.target immediately before env.step(action).
    No policy inference or env.step is run here.
    """
    raw = _vec('raw_model_action', raw_model_action, (4,))
    clipped = _vec('post_clip_pre_feedback_action', post_clip_pre_feedback_action, (4,))
    candidate = _vec('executed_candidate_action', executed_candidate_action, (4,))
    before = _vec('control_target_before', control_target_before, (3,))
    if not np.isfinite(max_delta) or max_delta <= 0:
        raise ValueError('positive finite max_delta required')
    if accepted and rejection_reason is not None:
        raise ValueError('cannot mark an accepted step as rejected')
    if not accepted and not rejection_reason:
        raise ValueError('rejection_reason required for a rejected action')
    if (np.abs(clipped) > 1 + 1e-9).any() or (np.abs(candidate) > 1 + 1e-9).any():
        raise ValueError('post-clip/candidate actions must be bounded')
    target = before + candidate[:3] * float(max_delta)
    margin = np.minimum(target - BOX_LOW, BOX_HIGH - target)
    return {
        'schema': 'doastra-cubeplace-action-attempt-v1',
        'attempt_step_index': int(step),
        'accepted': bool(accepted),
        'rejection_reason': rejection_reason,
        'raw_model_action': raw.tolist(),
        'raw_action_clipped': bool((np.abs(raw) > 1).any()),
        'post_clip_pre_feedback_action': clipped.tolist(),
        'env_step_candidate_action': candidate.tolist(),
        'control_target_before_xyz_m': before.tolist(),
        'control_target_candidate_xyz_m': target.tolist(),
        'workspace_min_signed_margin_mm': float(margin.min() * 1000.0),
        'workspace_violation_predicted': bool((margin < 0).any()),
        'note': ('Action evidence only; IK rejection must be read from the actual exception. '
                 'This is not a replacement for physical success or accepted-step logging.'),
    }
