"""Frozen G1 serving with recorded categorical choices and proposed noise."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge
from research.p1_closeout.long_term import build_mixture
from research.action_effect.model import require_gpu, assert_cuda
from research.angular_supervision.runtime import Paused
from research.perception_lifecycle.probe import bound_release
from .readout import decode


class Server:
    def __init__(self, cfg, name, run):
        import torch
        self.torch = torch; self.cfg = cfg; self.run = Path(run)
        self.rule, seed = name.rsplit('_', 1)
        if self.rule not in ('sample','component_center'): raise ValueError('unknown noise arm')
        self.gpu = require_gpu(); self.trace = []
        item = cfg['endpoints'][seed]
        if common.sha256_file(item['file']) != item['sha256']: raise ValueError('G1 endpoint changed')
        payload = torch.load(item['file'], map_location='cpu', weights_only=False)
        if payload['step'] != 3000: raise ValueError('not G1 terminal endpoint')
        self.head = build_mixture(266, components=4).to('cuda:0')
        self.head.load_state_dict(payload['model']); self.head.eval()
        self.head.requires_grad_(False)
        self.stats = bridge.ActionStats(common.read_json(cfg['action_stats']))
        self.teacher = bridge.TeacherConditioningServer(bridge.load_protocol(), device='cuda:0')
        self.teacher.load()
        if hasattr(self.teacher.policy.diffusion, 'unet'): raise ValueError('unused denoiser retained')

    def chunk(self, window):
        path = self.run/'CALLS.json'
        count = common.read_json(path)['attempted'] if path.exists() else 0
        if count >= self.cfg['max_forward_attempts']: raise Paused('fixed G1 readout call cap reached')
        common.write_json(path, {'attempted':count+1, 'cap':self.cfg['max_forward_attempts']})
        z = self.teacher.conditioning(window)
        with self.torch.inference_mode():
            x = self.torch.as_tensor(z, device='cuda:0')[None]
            assert_cuda(self.head, x)
            output, detail = decode(self.head, x, self.rule)
            normalized = output[0].cpu().numpy()
            trace = {k:v[0].cpu().numpy().copy() for k,v in detail.items() if k!='rule'}
        physical = self.stats.unnormalize(normalized).astype(np.float32)
        if not np.isfinite(physical).all(): raise ValueError('nonfinite G1 action')
        self.trace.append(dict(trace,z=z.copy(),normalized=normalized.copy(),out=physical.copy()))
        return physical

    def synchronize(self): self.torch.cuda.synchronize()

    def close(self):
        if self.teacher._server.backend is not None:
            bound_release(self.teacher._server.backend); self.teacher._server.backend=None
        self.head.cpu(); del self.head; self.torch.cuda.empty_cache()
