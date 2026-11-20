"""MX-01 adjacent-time supervision on native ACT, without posterior inputs."""
import math


def configure(policy, anchor=False):
    policy.eval()  # eval disables dropout; autograd remains available.
    for name, parameter in policy.named_parameters():
        parameter.requires_grad_(not anchor and not name.startswith(('model.backbone.', 'model.vae_encoder')))
    trainable = [n for n, p in policy.named_parameters() if p.requires_grad]
    if not anchor and not all(any(n.startswith(prefix) for n in trainable) for prefix in
            ('model.encoder.', 'model.decoder.', 'model.action_head.', 'model.encoder_robot_state_input_proj.')):
        raise ValueError('Actual ACT transformer/projection parameters missing')
    return trainable


def zero_latent_forward(policy, batch):
    from lerobot.utils.constants import OBS_IMAGES
    # Deliberately exclude action, mask and any posterior/teacher information.
    obs = {k: batch[k] for k in policy.config.input_features}
    obs[OBS_IMAGES] = [obs[k] for k in policy.config.image_features]
    if policy.model.training:
        raise ValueError('Native zero-latent path requires eval mode')
    actions, posterior = policy.model(obs)
    if posterior != (None, None) or actions.shape[1:] != (16, 2):
        raise ValueError('Native ACT did not return z0 real2D H16 actions')
    return actions


def losses(p, q, target, pad, lam):
    import torch
    if lam not in (0., .1) or p.shape != q.shape or p.shape != target.shape or p.shape[1:] != (16, 2):
        raise ValueError('Fixed MX-01 shapes/lambda required')
    if pad.dtype != torch.bool or pad.shape != p.shape[:2] or q.requires_grad:
        raise ValueError('Boolean time mask and detached anchor required')
    if not torch.isfinite(p).all() or not torch.isfinite(q).all():
        raise FloatingPointError('Nonfinite predictions')
    valid = ~pad
    pair = valid[:, :15]
    if not valid.any(1).all() or not pair.any(1).all():
        raise ValueError('Each sample must have real BC/pair targets')
    def mean_abs(error, mask):
        error = torch.where(mask.unsqueeze(-1), error, 0.)
        if not torch.isfinite(error).all():
            raise FloatingPointError('Nonfinite valid targets')
        return (error.abs().sum((1, 2)) / (mask.sum(1) * 2)).mean()
    bc = mean_abs(p - target, valid)
    mixed = .5 * p[:, :15] + .5 * q[:, 1:16]
    paired = 2 * mean_abs(mixed - target[:, :15], pair)
    total = bc if lam == 0 else .9 * bc + .1 * paired
    return total, bc, paired


def optimizer(policy):
    import torch
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],
                           lr=1e-5, betas=(.9, .999), weight_decay=1e-4)
    # Keep the scientific 250-step schedule even for the first three engineering steps.
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: .1 + .9 * .5 * (1 + math.cos(math.pi * min(s, 250) / 250)))
    return opt, schedule
