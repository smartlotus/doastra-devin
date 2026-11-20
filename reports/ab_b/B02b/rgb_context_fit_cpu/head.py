"""Offline H6 action heads over pinned conditions; no encoder or policy loading."""
from __future__ import annotations

import copy

import torch
from torch import nn


def make_head(width, seed):
    """Fresh original head architecture, with an isolated CPU RNG stream."""
    if width not in (256, 384):
        raise ValueError("head width must be 256 or 384")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return nn.Sequential(
            nn.Linear(266, width), nn.LayerNorm(width), nn.GELU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.GELU(),
            nn.Linear(width, 12),
        )


class CachedActionHead(nn.Module):
    """Original 266->256->256->12 head, optionally with 12 RGB inputs.

    ``base_head`` is copied in full, never shared or modified. If omitted, the
    original seeded initialization is used. The augmented arm adds a bias-free
    12->256 projection before the first LayerNorm. Keeping the old GEMM intact
    avoids the rounding change from enlarging its input dimension to 278.
    ``forward`` returns unbounded normalized [B,6,2] actions, without clipping.
    """

    def __init__(self, minimum, span, seed, *, context=False, base_head=None):
        super().__init__()
        self.context = bool(context)
        self.base = make_head(256, seed) if base_head is None else copy.deepcopy(base_head)
        expected = (nn.Linear, nn.LayerNorm, nn.GELU, nn.Linear,
                    nn.LayerNorm, nn.GELU, nn.Linear)
        if (not isinstance(self.base, nn.Sequential) or len(self.base) != 7
                or any(type(layer) is not kind for layer, kind in zip(self.base, expected))
                or [(self.base[i].in_features, self.base[i].out_features)
                    for i in (0, 3, 6)] != [(266, 256), (256, 256), (256, 12)]
                or any(self.base[i].normalized_shape != (256,) for i in (1, 4))):
            raise ValueError("base_head must have the original 266->256->256->12 architecture")
        reference = self.base[0].weight
        self.register_buffer("minimum", torch.as_tensor(
            minimum, dtype=reference.dtype, device=reference.device).detach().clone())
        self.register_buffer("span", torch.as_tensor(
            span, dtype=reference.dtype, device=reference.device).detach().clone())
        if (self.minimum.shape != (2,) or self.span.shape != (2,)
                or not torch.isfinite(self.minimum).all() or not torch.isfinite(self.span).all()
                or not (self.span > 0).all()):
            raise ValueError("invalid original action normalization")
        if self.context:
            # Linear initialization is isolated and immediately replaced by zeros.
            with torch.random.fork_rng(devices=[]):
                self.context_projection = nn.Linear(12, 256, bias=False)
                nn.init.zeros_(self.context_projection.weight)
            self.context_projection.to(device=reference.device, dtype=reference.dtype)

    def _validate(self, value, shape, label):
        if (not isinstance(value, torch.Tensor) or value.ndim != len(shape)
                or tuple(value.shape[1:]) != shape[1:] or value.shape[0] < 1):
            raise ValueError(f"expected nonempty {label} with shape {shape}")
        if value.dtype != self.minimum.dtype or value.device != self.minimum.device:
            raise ValueError(f"{label} must match model floating dtype and device")
        if not torch.isfinite(value).all():
            raise ValueError(f"{label} must be finite")

    def forward(self, condition):
        self._validate(condition, (None, 278 if self.context else 266), "conditions")
        if self.context:
            # Materialize the same contiguous 266-wide baseline GEMM operand.
            hidden = self.base[0](condition[:, :266].contiguous())
            hidden = hidden + self.context_projection(condition[:, 266:].contiguous())
            for layer in list(self.base.children())[1:]:
                hidden = layer(hidden)
        else:
            hidden = self.base(condition)
        return hidden.reshape(-1, 6, 2)

    def normalize_actions(self, physical):
        self._validate(physical, (None, 6, 2), "physical actions")
        return (physical - self.minimum) / self.span * 2 - 1

    def denormalize_actions(self, normalized):
        self._validate(normalized, (None, 6, 2), "normalized actions")
        return (normalized + 1) / 2 * self.span + self.minimum

    def physical_actions(self, condition):
        return self.denormalize_actions(self(condition))
