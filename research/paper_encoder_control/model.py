import hashlib
import numpy as np
from research.skill_recovery import teacher_feature_bridge as bridge,common
from research.perception_lifecycle.probe import bound_release
from . import config

def tensor_digest(state):
    h=hashlib.sha256()
    for key,v in sorted(state.items()):
        h.update(key.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class Conditioning(bridge.TeacherConditioningServer):
    def load(self,untrained=True):
        info=super().load()
        if untrained:
            torch=self.torch;old=self.policy.diffusion.rgb_encoder
            if self.policy.config.pretrained_backbone_weights is not None:
                raise ValueError('untrained constructor must not download a pretrained backbone')
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                torch.manual_seed(42001)
                fresh=type(old)(self.policy.config)
            if [(k,tuple(v.shape)) for k,v in fresh.state_dict().items()]!=[(k,tuple(v.shape)) for k,v in old.state_dict().items()]:
                raise ValueError('same-graph encoder layout differs')
            if config.MODEL.exists():
                identity=config.read(config.REPORT/'ENCODER_IDENTITY.json')
                if common.sha256_file(config.MODEL)!=identity['file_sha256']:raise ValueError('untrained encoder drift')
                fresh.load_state_dict(torch.load(config.MODEL,map_location='cpu',weights_only=True),strict=True)
                if tensor_digest(fresh.state_dict())!=identity['untrained_tensor_sha256']:raise ValueError('untrained tensor drift')
            else:
                config.REPORT.mkdir(parents=True,exist_ok=True)
                torch.save(fresh.state_dict(),config.MODEL)
                common.write_json(config.REPORT/'ENCODER_IDENTITY.json',{
                    'encoder_seed':42001,'file_sha256':common.sha256_file(config.MODEL),
                    'trained_tensor_sha256':tensor_digest(old.state_dict()),
                    'untrained_tensor_sha256':tensor_digest(fresh.state_dict()),
                    'keys_shapes':[(k,list(v.shape)) for k,v in fresh.state_dict().items()],
                    'parameters':sum(p.numel() for p in fresh.parameters()),
                    'config':{k:getattr(self.policy.config,k) for k in ('vision_backbone',
                        'use_group_norm','spatial_softmax_num_keypoints','resize_shape','crop_shape',
                        'pretrained_backbone_weights','n_obs_steps')},
                    'scope':'complete rgb_encoder including spatial projection; original observation processors retained'})
            self.policy.diffusion.rgb_encoder=fresh.to(self.device)
            for p in self.policy.parameters():p.requires_grad_(False)
            self.policy.eval()
            if self.device.startswith('cuda'):torch.cuda.empty_cache()
        return info
    def close(self):
        if hasattr(self,'policy'):self.policy.cpu()
        backend=self._server.backend
        if backend is not None:bound_release(backend);self._server.backend=None

class Server:
    def __init__(self,cfg,run,device='cuda'):
        import torch
        self.torch=torch;self.device=device;self.run=run
        self.teacher=Conditioning(bridge.load_protocol(),device=device);self.teacher.load()
        try:
            self.head=bridge.build_head(266,config.read(run/'BRIDGE_CONFIG.json')).to(device)
            bridge.load_head(run,self.head);self.head.eval()
            self.stats=bridge.ActionStats(config.read(run/'ACTION_STATS.json'))
        except BaseException:self.teacher.close();raise
    def chunk(self,window):
        z=self.teacher.conditioning(window)
        with self.torch.inference_mode():p=self.head(self.torch.from_numpy(z).to(self.device)[None])[0].cpu().numpy()
        result=self.stats.unnormalize(p).astype(np.float32)
        if result.shape!=(6,2) or not np.isfinite(result).all():raise ValueError('invalid control chunk')
        return result
    def synchronize(self):self.torch.cuda.synchronize()
    def close(self):
        self.head.cpu();self.teacher.close();self.torch.cuda.empty_cache()
