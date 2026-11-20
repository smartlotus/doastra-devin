"""Three controlled FTE heads; cached tensors retain time/camera order.

Cache inputs are processor-normalized images, before encoder resize/crop.
This module does not qualify a new runtime or instantiate a diffusion teacher.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .native_policy import _conditioning


ARMS = ("FTE256", "FTE384", "FTE256-V")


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


class ResidualAdapter(nn.Module):
    def __init__(self, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.down = nn.Conv2d(512, 115, 1, bias=False)
            self.up = nn.Conv2d(115, 512, 1, bias=False)
            nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x + self.up(torch.nn.functional.gelu(self.down(x)))


class AdaptedEncoder(nn.Module):
    def __init__(self, original, adapter):
        super().__init__()
        self.original = original
        self.adapter = adapter

    def train(self, mode=True):
        super().train(mode)
        self.original.eval()
        return self

    def forward(self, x):
        x = _encoder_images(self.original, x)
        return _pooled(self.original, self.adapter(self.original.backbone(x)))


def _encoder_images(encoder, images):
    if encoder.resize is not None:
        images = encoder.resize(images)
    if encoder.do_crop:
        images = encoder.center_crop(images)
    return images


def _pooled(encoder, features):
    return encoder.relu(encoder.out(torch.flatten(encoder.pool(features), start_dim=1)))


class BottleneckModel(nn.Module):
    """Own an independent frozen encoder and a fresh trainable action head.

    ``reference_fte`` is an already identity-checked FTE6. Only model tensors
    enter state_dict; reconstruct using the same pinned reference/config/stats
    before strict load_state_dict. No pretrained action-head weights are used.
    """
    def __init__(self, reference_fte, arm, seed):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown bottleneck arm: {arm}")
        self.arm = arm
        self.config = reference_fte.model.config
        self.pre, self.features = reference_fte.pre, reference_fte.features
        encoder = copy.deepcopy(reference_fte.model.rgb_encoder)
        encoder.requires_grad_(False).eval()
        if arm == "FTE256-V":
            self.rgb_encoder = AdaptedEncoder(encoder, ResidualAdapter(seed))
        else:
            self.rgb_encoder = encoder
        self.head = make_head(384 if arm == "FTE384" else 256, seed)
        self.register_buffer("minimum", torch.as_tensor(reference_fte.minimum, dtype=torch.float32).clone())
        self.register_buffer("span", torch.as_tensor(reference_fte.span, dtype=torch.float32).clone())
        if (self.minimum.shape != (2,) or self.span.shape != (2,)
                or not torch.isfinite(self.minimum).all() or not torch.isfinite(self.span).all()
                or not (self.span > 0).all()):
            raise ValueError("invalid original action normalization")
        self.to(reference_fte.device)
        self.train()

    @property
    def device(self):
        return self.minimum.device

    @property
    def frozen_encoder(self):
        return self.rgb_encoder.original if self.arm == "FTE256-V" else self.rgb_encoder

    @property
    def encoder(self):
        """Original frozen encoder, exposed for preprocessing/cache inspection."""
        return self.frozen_encoder

    def train(self, mode=True):
        super().train(mode)
        self.frozen_encoder.eval()
        return self

    def backbone_features(self, preprocessed_images):
        """[B,2,2,3,H,W] -> [B,2,2,512,h,w], ordinary detached tensors.

        The two inner axes are time then camera, matching original conditioning.
        Caller supplies processor-normalized images; resize/center crop happen here.
        """
        if preprocessed_images.ndim != 6 or preprocessed_images.shape[1:4] != (2, 2, 3):
            raise ValueError("expected B,time=2,camera=2,RGB=3,H,W")
        b = preprocessed_images.shape[0]
        encoder = self.frozen_encoder
        with torch.no_grad():
            images = _encoder_images(encoder, preprocessed_images.flatten(0, 2))
            result = encoder.backbone(images)
        if result.ndim != 4 or result.shape[1] != 512:
            raise ValueError("qualified ResNet18 must expose 512 channels")
        return result.reshape(b, 2, 2, *result.shape[1:])

    def condition_from_backbone(self, features, joint_states):
        """Frozen normalized states [B,2,5] and cached backbone -> [B,266]."""
        if features.ndim != 6 or features.shape[1:4] != (2, 2, 512):
            raise ValueError("expected B,2,2,512,h,w backbone cache")
        b = features.shape[0]
        if joint_states.shape != (b, 2, 5):
            raise ValueError("expected normalized joint states B,2,5")
        x = features.flatten(0, 2)
        if self.arm == "FTE256-V":
            x = self.rgb_encoder.adapter(x)
        x = _pooled(self.frozen_encoder, x)
        if x.shape != (4 * b, 64):
            raise ValueError("qualified shared encoder must yield 64 features")
        visual = x.reshape(b, 2, 2 * 64)
        return torch.cat((joint_states, visual), dim=-1).flatten(start_dim=1)

    def forward_cached(self, features, joint_states):
        return self.head(self.condition_from_backbone(features, joint_states)).reshape(-1, 6, 2)

    def forward(self, features, joint_states):
        return self.forward_cached(features, joint_states)

    def chunk(self, frames):
        """Original processor/conditioning path, returning physical float32 H6."""
        model = SimpleNamespace(config=self.config, rgb_encoder=self.rgb_encoder)
        with torch.inference_mode():
            cond = _conditioning(model, self.pre, self.features, frames, self.device)
            output = self.head(cond).reshape(6, 2)
            actions = ((output + 1) / 2 * self.span + self.minimum).cpu().numpy()
        if actions.dtype != np.float32 or not np.isfinite(actions).all():
            raise ValueError("nonfinite or malformed FTE action")
        return actions
