"""RBC-SPATIAL-20261006: the recovery student and its own normalization.

This is a *combined engineering recipe*, not a single-factor causal experiment
(the recovery plan says so explicitly). The differences from the frozen
CompactACT-2F, all present at once:

* the ResNet18 backbone keeps its layer4 **7x7 spatial grid** (fallback 4x4
  under VRAM pressure) instead of the global-average-pooled single token;
* 2D positional, camera and temporal encodings are added to the grid tokens;
* **both** observation frames' joint states are encoded (the old student saw
  the current frame only);
* the student owns a normalization suited to its own initialization - ImageNet
  mean/std by default (configurable to train-estimated pixel statistics) - and
  train-only state/action min-max stats. Since the 2026-10-07 plan the image
  statistics are ROUTED at config build time (``StudentNormalization.
  from_train_statistics`` inside ``train.build_config``), so an ``imagenet``
  config document actually carries the ImageNet constants; documents written
  before that fix carry train-estimated pixel stats and remain the authority
  for their own checkpoints. The teacher keeps its own processor;
  knowledge distillation was never about element-wise identical pixel inputs;
* the loss is masked SmoothL1 in **normalized action units** with beta=0.02,
  whose physical meaning (mm) is computed from the train span and recorded;
* backbone and head learn in separate parameter groups (1e-5 / 1e-4).

The model is a standard ``nn.Module`` whose ``state_dict`` carries plain
tensors, so ``g05_student.save_checkpoint``/``load_checkpoint`` (atomic,
receipt-hashed, full training state) work unchanged for exact resume.

Torch is imported lazily so the normalization/config layers stay importable
without a torch runtime.
"""
from __future__ import annotations

from pathlib import Path

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

#: Fixed 5000-update cosine timeline. A 1000-update pilot runs the *first
#: 1000 steps of this timeline*; it is not a re-parameterized 1000-step cosine.
TIMELINE_UPDATES = 5000

HEAD_LR = 1e-4
BACKBONE_LR = 1e-5

#: SmoothL1 beta in normalized action units. With ``u = 2(a-min)/span - 1``,
#: one normalized unit is span/2 in physical metres, so the physical meaning
#: of beta is computed per dimension from the train statistics and recorded
#: next to every run config instead of being asserted here.
BETA_NORMALIZED = 0.02


def _torch():
    import torch
    return torch


class StudentNormalization:
    """The R-BC student's own input/output normalization.

    Images: ``(x - mean) / (std + eps)`` with ImageNet or train-estimated
    per-camera channel stats (chosen at config time, recorded in checkpoints).
    State/action: ``2 * (x - min) / (max - min) - 1`` from train-only min/max.
    The train min/max are *not* physical action bounds; unnormalization at
    serving inverts the loss coordinates only, and the executable range remains
    whatever the environment defines.
    """

    def __init__(self, document):
        self.document = dict(document)
        stats = document['stats']
        self.image_mode = document['image_mode']
        self.eps = float(document.get('eps', 1e-8))
        self.image_stats = stats['images']
        self.state_stats = stats['state']
        self.action_stats = stats['action']

    @classmethod
    def from_train_statistics(cls, train_stats, *, image_mode='imagenet'):
        """Build the document from :func:`common.compute_train_statistics`."""
        if image_mode == 'imagenet':
            images = {'cam_top': {'mean': list(IMAGENET_MEAN), 'std': list(IMAGENET_STD)},
                      'cam_side': {'mean': list(IMAGENET_MEAN), 'std': list(IMAGENET_STD)}}
        elif image_mode == 'train':
            images = train_stats['images']
        else:
            raise ValueError(f'unknown image_mode {image_mode!r}')
        document = {
            'schema': 'rbc-normalization-v1',
            'image_mode': image_mode,
            'eps': 1e-8,
            'stats': {'images': images,
                      'state': train_stats['state'],
                      'action': train_stats['action']},
        }
        return cls(document)

    def beta_physical_m(self):
        """The loss beta's physical meaning, per action dimension, in metres."""
        torch = _torch()
        beta = torch.full((2,), BETA_NORMALIZED)
        span = self._span('action')
        return (beta * span / 2.0).tolist()

    def _span(self, kind):
        torch = _torch()
        entry = self.action_stats if kind == 'action' else self.state_stats
        minimum = torch.as_tensor(entry['min'], dtype=torch.float32)
        maximum = torch.as_tensor(entry['max'], dtype=torch.float32)
        span = maximum - minimum
        return torch.where(span == 0, torch.full_like(span, self.eps), span)

    def normalize_images(self, camera, tensor):
        torch = _torch()
        mean = torch.as_tensor(self.image_stats[camera]['mean'],
                               dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
        std = torch.as_tensor(self.image_stats[camera]['std'],
                              dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
        return (tensor - mean) / (std + self.eps)

    def normalize_state(self, tensor):
        """``tensor``: (..., 5) raw joint states -> normalized."""
        torch = _torch()
        minimum = torch.as_tensor(self.state_stats['min'], dtype=tensor.dtype,
                                  device=tensor.device)
        maximum = torch.as_tensor(self.state_stats['max'], dtype=tensor.dtype,
                                  device=tensor.device)
        span = maximum - minimum
        span = torch.where(span == 0, torch.full_like(span, self.eps), span)
        return 2 * (tensor - minimum) / span - 1

    def normalize_action(self, tensor):
        torch = _torch()
        minimum = torch.as_tensor(self.action_stats['min'], dtype=tensor.dtype,
                                  device=tensor.device)
        maximum = torch.as_tensor(self.action_stats['max'], dtype=tensor.dtype,
                                  device=tensor.device)
        span = maximum - minimum
        span = torch.where(span == 0, torch.full_like(span, self.eps), span)
        return 2 * (tensor - minimum) / span - 1

    def unnormalize_action(self, tensor):
        torch = _torch()
        minimum = torch.as_tensor(self.action_stats['min'], dtype=tensor.dtype,
                                  device=tensor.device)
        maximum = torch.as_tensor(self.action_stats['max'], dtype=tensor.dtype,
                                  device=tensor.device)
        span = maximum - minimum
        span = torch.where(span == 0, torch.full_like(span, self.eps), span)
        return (tensor + 1) / 2 * span + minimum

    def to_dict(self):
        return dict(self.document)


def resolve_backbone_path(spec, root=None):
    """Same pinned ImageNet cache rule as the frozen student."""
    from research.deployment_efficiency.g05_student import resolve_backbone_path \
        as resolve
    return resolve(spec, root=root)


def build_model(spec, normalization, *, backbone_path=None, device='cpu'):
    """Instantiate the R-BC student.

    ``backbone_path``: explicit path to the pinned ImageNet file, ``'pinned'``
    to resolve from ``spec['backbone_weights']``, or ``None`` for random
    initialization (unit tests that replace the encoder only).
    """
    torch = _torch()
    nn = torch.nn

    class RBCSpatial(nn.Module):
        """Two-camera / two-frame spatial-grid chunk transformer (BC head)."""

        CAMERAS = ('cam_top', 'cam_side')

        def __init__(self):
            super().__init__()
            self.spec = dict(spec)
            self.normalization = normalization
            self.hidden_dim = int(spec['hidden_dim'])
            self.horizon = int(spec.get('horizon', 16))
            self.grid = int(spec.get('grid', 7))
            if self.grid not in (7, 4):
                raise ValueError('grid must be 7 (default) or 4 (VRAM fallback); '
                                 'falling back to a single pooled token is refused')
            self.n_obs_steps = 2
            self.backbone = self._make_backbone()
            self.grid_proj = nn.Conv2d(512, self.hidden_dim, kernel_size=1)
            self.grid_pool = nn.AdaptiveAvgPool2d(self.grid)
            self.pos_embed = nn.Embedding(self.grid * self.grid, self.hidden_dim)
            self.temporal_embed = nn.Embedding(self.n_obs_steps, self.hidden_dim)
            self.camera_embed = nn.Embedding(len(self.CAMERAS), self.hidden_dim)
            self.state_proj = nn.Linear(5, self.hidden_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.hidden_dim, nhead=int(spec['n_heads']),
                dim_feedforward=int(spec['ffn_dim']),
                dropout=float(spec.get('dropout', 0.1)),
                activation='relu', batch_first=True)
            self.encoder = nn.TransformerEncoder(
                encoder_layer, num_layers=int(spec['encoder_layers']))
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=self.hidden_dim, nhead=int(spec['n_heads']),
                dim_feedforward=int(spec['ffn_dim']),
                dropout=float(spec.get('dropout', 0.1)),
                activation='relu', batch_first=True)
            self.decoder = nn.TransformerDecoder(
                decoder_layer, num_layers=int(spec['decoder_layers']))
            self.action_query = nn.Embedding(self.horizon, self.hidden_dim)
            self.action_head = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim), nn.ReLU(),
                nn.Linear(self.hidden_dim, 2))
            self._init_heads()

        def _make_backbone(self):
            from torchvision.models import ResNet18_Weights, resnet18
            if backbone_path is None:
                net = resnet18(weights=None)
            else:
                path = Path(resolve_backbone_path(self.spec)) if backbone_path == 'pinned' \
                    else Path(backbone_path)
                if not path.is_file():
                    raise RuntimeError(
                        f'ResNet18 ImageNet weights unavailable at {path}')
                pin = self.spec.get('backbone_weights')
                if pin is not None:
                    from research.deployment_efficiency.g05_probe import (
                        local_backbone_cache, verify_backbone_pin)
                    root = None
                    for candidate in [path.parent, *path.parents]:
                        if (candidate / pin['cache']).is_dir():
                            root = candidate
                            break
                    if root is None:
                        raise RuntimeError('could not locate the pinned backbone cache root')
                    verify_backbone_pin(self.spec, root=root)
                    local_backbone_cache(root)
                net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            net.fc = nn.Identity()
            return net

        def _init_heads(self):
            generator = torch.Generator().manual_seed(0)
            nn.init.trunc_normal_(self.action_query.weight, std=0.02,
                                  generator=generator)
            for module in (self.state_proj, self.grid_proj):
                for parameter in module.parameters():
                    if parameter.ndim > 1:
                        nn.init.xavier_uniform_(parameter)
                    else:
                        nn.init.zeros_(parameter)

        def _backbone_grid(self, flat):
            """Layer4 output (N, 512, 7, 7) - the spatial grid the old student pooled away."""
            backbone = self.backbone
            features = backbone.conv1(flat)
            features = backbone.bn1(features)
            features = backbone.relu(features)
            features = backbone.maxpool(features)
            features = backbone.layer1(features)
            features = backbone.layer2(features)
            features = backbone.layer3(features)
            return backbone.layer4(features)

        def encode(self, batch, *, return_features=False):
            """Tokens from normalized images (B,2,3,H,W) and raw states (B,2,5)."""
            images = batch['images']
            states_raw = batch['states_raw']
            first = images[self.CAMERAS[0]]
            batch_size, steps = first.shape[0], first.shape[1]
            tokens, grid_out, gap_out = [], [], []
            for camera_index, camera in enumerate(self.CAMERAS):
                tensor = images[camera]
                flat = tensor.reshape(batch_size * steps, *tensor.shape[2:])
                grid = self._backbone_grid(flat)               # (N, 512, 7, 7)
                gap = grid.mean(dim=(2, 3))                    # (N, 512)
                projected = self.grid_proj(self.grid_pool(grid))
                n, c, h, w = projected.shape
                grid_tokens = projected.flatten(2).transpose(1, 2)  # (N, g*g, hidden)
                grid_tokens = grid_tokens.reshape(batch_size, steps, h * w, c)
                for step in range(steps):
                    tokens.append(grid_tokens[:, step])
                    grid_out.append(grid.reshape(batch_size, steps, *grid.shape[1:])[:, step])
                    gap_out.append(gap.reshape(batch_size, steps, -1)[:, step])
            memory = torch.cat(tokens, dim=1)                  # (B, cam*2*g*g, hidden)
            tokens_per_frame_cam = tokens[0].shape[1]
            camera_ids = torch.as_tensor(
                [camera_index for camera_index in range(len(self.CAMERAS))
                 for _step in range(self.n_obs_steps)
                 for _position in range(tokens_per_frame_cam)],
                device=memory.device)
            temporal_ids = torch.as_tensor(
                [step for _camera in range(len(self.CAMERAS))
                 for step in range(self.n_obs_steps)
                 for _position in range(tokens_per_frame_cam)],
                device=memory.device)
            memory = memory + self.camera_embed(camera_ids).unsqueeze(0) \
                + self.temporal_embed(temporal_ids).unsqueeze(0)
            positions = torch.arange(tokens_per_frame_cam, device=memory.device)
            # the same 2D position table is shared by every (camera, frame)
            # block: 49 positions tiled across cam*step blocks
            pos = self.pos_embed(positions).repeat(
                len(self.CAMERAS) * self.n_obs_steps, 1)
            memory = memory + pos.unsqueeze(0)
            # both frames' joint states, each carrying its temporal identity
            state_tokens = self.state_proj(states_raw)         # (B, 2, hidden)
            state_tokens = state_tokens + self.temporal_embed(
                torch.tensor([0, 1], device=memory.device)).unsqueeze(0)
            memory = torch.cat([memory, state_tokens], dim=1)
            encoded = self.encoder(memory)
            if not return_features:
                return encoded
            features = {'grid': torch.stack(grid_out, dim=1),    # (B, cam*2, 512, g, g)
                        'gap': torch.stack(gap_out, dim=1)}      # (B, cam*2, 512)
            return encoded, features

        def forward(self, batch):
            encoded = self.encode(batch)
            batch_size = encoded.shape[0]
            queries = self.action_query.weight.unsqueeze(0).expand(batch_size, -1, -1)
            decoded = self.decoder(queries, encoded)
            return self.action_head(decoded)                   # (B, horizon, 2)

        def parameter_groups(self):
            """Backbone at BACKBONE_LR, everything else at HEAD_LR."""
            backbone_ids = {id(parameter) for parameter in self.backbone.parameters()}
            backbone = [p for p in self.parameters() if id(p) in backbone_ids]
            head = [p for p in self.parameters() if id(p) not in backbone_ids]
            return [{'params': backbone, 'lr': BACKBONE_LR, 'name': 'backbone'},
                    {'params': head, 'lr': HEAD_LR, 'name': 'head'}]

    model = RBCSpatial()
    return model.to(device)


def masked_smooth_l1_normalized(prediction, target_u, mask, *, beta=BETA_NORMALIZED):
    """Masked SmoothL1 in normalized units; returns (loss, lanes)."""
    torch = _torch()
    if prediction.shape != target_u.shape:
        raise ValueError('prediction/target shape mismatch')
    if mask.shape != prediction.shape[:2]:
        raise ValueError('mask must be (batch, horizon)')
    weights = mask.to(prediction.dtype).unsqueeze(-1)
    per_step = torch.nn.functional.smooth_l1_loss(prediction, target_u,
                                                  reduction='none', beta=beta)
    total = (per_step * weights).sum()
    lanes = weights.sum() * prediction.shape[-1]
    if float(lanes) == 0.0:
        zero = torch.zeros((), dtype=prediction.dtype, device=prediction.device)
        return zero, 0.0
    return total / lanes, float(lanes)
