"""Matched compact ImageNet BC recipes; shared GAP backbone and explicit BN mode."""
import numpy as np
from .data import observations


def build(cfg, arm, *, device='cpu', load_pretrained=True):
    import torch
    from torchvision.models import resnet18
    if arm not in cfg['arms']: raise ValueError('unknown BC recipe')
    nn = torch.nn
    class BC(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = resnet18(weights=None)
            if load_pretrained:
                self.backbone.load_state_dict(torch.load(cfg['backbone_path'], map_location='cpu', weights_only=True))
            self.backbone.fc = nn.Identity()
            self.head = nn.Sequential(nn.Linear(2058, 256), nn.LayerNorm(256), nn.GELU(),
                nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 12))
            for p in self.backbone.parameters(): p.requires_grad_(arm == 'imagenet_finetuned')
            self.train()

        def train(self, mode=True):
            super().train(mode)
            self.backbone.eval()  # Both arms use identical frozen ImageNet BN running statistics.
            return self

        def encode(self, batch):
            b = batch['images'].shape[0]
            z = self.backbone(batch['images'].flatten(0, 1)).reshape(b, -1)
            return torch.cat([z, batch['states'].reshape(b, -1)], -1)

        def forward(self, batch):
            return self.head(self.encode(batch)).reshape(-1, 6, 2)
    return BC().to(device)


class Server:
    def __init__(self, cfg, arm, checkpoint, device='cuda'):
        import torch
        from research.skill_recovery import teacher_feature_bridge as bridge
        from .contract import FTE_RUNS, read
        from .training import load_checkpoint
        self.torch, self.device = torch, device
        self.model = build(cfg, arm, device=device, load_pretrained=False)
        payload = load_checkpoint(checkpoint)
        self.model.load_state_dict(payload['model']); self.model.eval()
        self.state_min = payload['state_min']; self.state_span = payload['state_span']
        self.stats = bridge.ActionStats(read(FTE_RUNS[0] / 'ACTION_STATS.json'))

    def chunk(self, window):
        batch = observations([window], self.state_min, self.state_span, self.device)
        with self.torch.inference_mode():
            result = self.model(batch)[0].cpu().numpy()
        return self.stats.unnormalize(result).astype(np.float32)

    def synchronize(self):
        if str(self.device).startswith('cuda'): self.torch.cuda.synchronize()

    def close(self):
        self.model.cpu()
