"""Whole-chunk Gaussian mixture: one component spans all six controls.

This is an established mixture-density baseline, not a novelty claim.
Highest-weight component selection is NOT the global mode of a GMM.
"""


def build(input_dim=266, hidden=256, components=5, min_std=.01):
    import torch
    if input_dim <= 0 or hidden <= 0 or components < 2 or min_std <= 0:
        raise ValueError('invalid mixture architecture')
    nn = torch.nn

    class ChunkMixture(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                       nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
            self.output = nn.Linear(hidden, components * 25)

        def forward(self, z):
            raw = self.output(self.trunk(z))
            logits = raw[:, :components]
            means = raw[:, components:components * 13].reshape(-1, components, 6, 2)
            scales = torch.nn.functional.softplus(raw[:, components * 13:]).reshape(-1, components, 6, 2) + min_std
            return logits, means, scales

    return ChunkMixture()


def distribution(parameters):
    import torch
    logits, means, scales = parameters
    if means.ndim != 4 or means.shape[-2:] != (6, 2) or scales.shape != means.shape or logits.shape != means.shape[:2]:
        raise ValueError('expected B,K logits and B,K,6,2 mean/scale')
    components = torch.distributions.Independent(torch.distributions.Normal(means, scales), 2)
    return torch.distributions.MixtureSameFamily(torch.distributions.Categorical(logits=logits), components)


def loss(parameters, target):
    # Twelve coordinates share one latent component. Averaging coordinate NLL
    # only changes the loss scale, not the joint mixture likelihood.
    if target.shape != (parameters[0].shape[0], 6, 2):
        raise ValueError('whole executed chunk target required')
    return -distribution(parameters).log_prob(target).mean() / 12


def choose(parameters, rule):
    import torch
    logits, means, _ = parameters
    if rule == 'mean':
        return (logits.softmax(-1)[:, :, None, None] * means).sum(1)
    if rule == 'component':
        # torch.argmax chooses the first component on a tie. No lane-wise
        # re-selection, Gaussian sampling, evaluator state or online adaptation.
        return means[torch.arange(len(means), device=means.device), logits.argmax(-1)]
    raise ValueError('unknown whole-chunk selection rule')
