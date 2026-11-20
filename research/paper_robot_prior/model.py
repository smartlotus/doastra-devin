import numpy as np
from research.p1_closeout import model as original
from research.p1_closeout.data import observations
from . import config


def build(cfg,arm='imagenet_frozen',device='cuda',**ignored):
    import torch
    model=original.build(cfg,'imagenet_frozen',device=device,load_pretrained=False)
    state=torch.load(config.MODEL,map_location='cpu',weights_only=True)
    model.backbone.load_state_dict(state,strict=True)
    old_forward=model.forward
    model.forward=lambda batch:model.head(batch['cached_z']).reshape(-1,6,2) if 'cached_z' in batch else old_forward(batch)
    return model


class Server:
    def __init__(self,cfg,run,device='cuda'):
        import torch
        from research.p1_closeout.training import load_checkpoint
        from research.skill_recovery.teacher_feature_bridge import ActionStats
        self.torch=torch;self.device=device;self.model=build(cfg,device=device)
        saved=load_checkpoint(run/'CHECKPOINT.json')
        self.model.load_state_dict(saved['model']);self.model.eval()
        self.minimum=saved['state_min'];self.span=saved['state_span']
        self.stats=ActionStats(config.read(config.ROOT/'runs/fte_bridge_20261007/ACTION_STATS.json'))
    def chunk(self,window):
        x=observations([window],self.minimum,self.span,self.device)
        with self.torch.inference_mode():p=self.model(x)[0].cpu().numpy()
        return self.stats.unnormalize(p).astype(np.float32)
    def synchronize(self):self.torch.cuda.synchronize()
    def close(self):
        import gc
        self.model.cpu();del self.model;gc.collect();self.torch.cuda.empty_cache()
