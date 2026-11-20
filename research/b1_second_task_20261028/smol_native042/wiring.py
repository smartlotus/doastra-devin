"""B1 loss entry for an already-loaded, caller-owned native SmolVLAPolicy.

Call after the native processor. This bypasses only policy.forward reduction;
native image/state/action preparation and model.forward remain authoritative.
No weights, environment, provider, optimizer, or training loop is created here.
"""
import torch
from research.b1_second_task_20261028.smol_adapter041.adapter import task_loss


def forward_task_loss(policy, batch, *, noise=None, time=None):
    """Return B per-sample four-coordinate valid-time means of native errors.

    The exact 0.4.4 native model.forward returns B x H16 x 32 MSE values.
    policy.forward(reduction='none') is NOT this interface: it returns B values.
    batch must retain action_is_pad through the processor; reject its absence.
    The caller uses result.mean() for an equally weighted batch scalar.
    """
    c = policy.config
    expected = dict(chunk_size=16, n_action_steps=4, n_obs_steps=1,
                    max_state_dim=32, max_action_dim=32)
    if c.type != 'smolvla' or any(getattr(c, k) != v for k, v in expected.items()):
        raise ValueError('Expected configured B1 Smol11/4 H16/H4 policy')
    if c.adapt_to_pi_aloha or c.use_delta_joint_actions_aloha:
        raise ValueError('Aloha action conversion is outside the B1 contract')
    if tuple(c.input_features['observation.state'].shape) != (11,) or tuple(c.output_features['action'].shape) != (4,):
        raise ValueError('Expected native unpadded state11/action4 feature declarations')
    if any(getattr(c.normalization_mapping[k], 'value', c.normalization_mapping[k]) != 'IDENTITY'
           for k in ('VISUAL', 'STATE', 'ACTION')):
        raise ValueError('B1 inputs are normalized already; require IDENTITY')
    state, action = batch['observation.state'], batch['action']
    pad = batch['action_is_pad']
    if state.ndim != 2 or state.shape[-1] != 11 or action.shape != (state.shape[0], 16, 4):
        raise ValueError('Expected processed B x 11 state and B x 16 x 4 actions')
    if pad.shape != action.shape[:2] or pad.dtype != torch.bool or pad.all(1).any():
        raise ValueError('Explicit nonempty valid-time mask required')
    if not torch.isfinite(state).all() or not torch.isfinite(action).all():
        raise ValueError('Nonfinite native inputs')
    images, image_masks = policy.prepare_images(batch)
    padded_state = policy.prepare_state(batch)
    padded_actions = policy.prepare_action(batch)
    losses = policy.model.forward(images, image_masks,
                                  batch['observation.language.tokens'],
                                  batch['observation.language.attention_mask'],
                                  padded_state, padded_actions, noise, time)
    return task_loss(losses, pad)
