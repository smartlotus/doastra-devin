"""Rejected-action telemetry for a FUTURE CubePlace identity. Pure; changes nothing.

Mirrors the handed `research/diagnostics_20261010/attempt_capture.py`; the parity test loads that file by
path and requires identical output, so the two copies cannot drift apart silently. The lab keeps its own
copy because this module must live inside the branch source closure that the run identity hashes.
"""
import numpy as np

INITIAL_TARGET = [0.22, -0.04, 0.09]
BOX_LOW = np.asarray([0.13, -0.12, 0.012], dtype=np.float64)
BOX_HIGH = np.asarray([0.32, 0.13, 0.21], dtype=np.float64)
SCHEMA = 'doastra-cubeplace-action-attempt-v1'


def _vector(name, value, shape):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'{name} must have shape {shape} and all finite entries')
    return array.copy()


def workspace_margin(target):
    """Signed distance from the control target to the nearest development-workspace face, in metres."""
    return np.minimum(np.asarray(target, dtype=np.float64) - BOX_LOW, BOX_HIGH - np.asarray(target, dtype=np.float64))


def capture_attempt(*, step, raw_model_action, post_clip_pre_feedback_action, executed_candidate_action,
                    control_target_before, max_delta, accepted, rejection_reason=None):
    """Record the action the environment was actually asked to execute, before it was rejected.

    Pass `control_target_before` as env.target read immediately before env.step. Nothing here infers a
    rejected command from accepted history: if the caller lacks the candidate, it must not call this.
    """
    raw = _vector('raw_model_action', raw_model_action, (4,))
    clipped = _vector('post_clip_pre_feedback_action', post_clip_pre_feedback_action, (4,))
    candidate = _vector('executed_candidate_action', executed_candidate_action, (4,))
    before = _vector('control_target_before', control_target_before, (3,))
    if not np.isfinite(max_delta) or max_delta <= 0:
        raise ValueError('positive finite max_delta required')
    if accepted and rejection_reason is not None:
        raise ValueError('cannot mark an accepted step as rejected')
    if not accepted and not rejection_reason:
        raise ValueError('rejection_reason required for a rejected action')
    if (np.abs(clipped) > 1 + 1e-9).any() or (np.abs(candidate) > 1 + 1e-9).any():
        raise ValueError('post-clip/candidate actions must be bounded')
    target = before + candidate[:3] * float(max_delta)
    margin = workspace_margin(target)
    return {
        'schema': SCHEMA,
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
