"""Exact ACT construction and normalized-input training for short-term task01."""
from pathlib import Path
import math
import os
import random
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CONFIG = None


def seed_all(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_state():
    import torch
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    import torch
    random.setstate(state['python']);np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])


def make_model(seed, config, backbone):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    global CONFIG
    CONFIG = Path(config)
    import shutil
    cache = Path(torch.hub.get_dir()) / 'checkpoints' / 'resnet18-f37072fd.pth'
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        import hashlib
        if hashlib.sha256(cache.read_bytes()).digest() != hashlib.sha256(Path(backbone).read_bytes()).digest():
            raise ValueError('Offline backbone cache mismatch')
    else:
        shutil.copyfile(backbone, cache)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    def deny(*args,**kwargs):raise RuntimeError('No runtime model download permitted')
    torch.hub.download_url_to_file=deny
    cfg=PreTrainedConfig.from_pretrained(str(CONFIG.parent))
    cfg.device='cuda';cfg.use_amp=False;cfg.push_to_hub=False;cfg.pretrained_path=None
    cfg.n_action_steps=6;cfg.chunk_size=16;cfg.temporal_ensemble_coeff=None
    if cfg.n_obs_steps!=1 or list(cfg.image_features)!=['observation.images.cam_top','observation.images.cam_side']:
        raise ValueError('Native ACT singleframe/camera contract differs')
    if cfg.output_features['action'].shape!=(2,) and list(cfg.output_features['action'].shape)!=[2]:
        raise ValueError('ACT action dimension differs')
    if list(cfg.input_features['observation.state'].shape)!=[5] or any(list(v.shape)!=[3,224,224] for v in cfg.image_features.values()):
        raise ValueError('ACT state/camera shapes differ')
    expected=dict(vision_backbone='resnet18',pretrained_backbone_weights='ResNet18_Weights.IMAGENET1K_V1',
        dim_model=512,n_heads=8,dim_feedforward=3200,n_encoder_layers=4,n_decoder_layers=1,
        use_vae=True,latent_dim=32,n_vae_encoder_layers=4,kl_weight=10.,dropout=.1)
    if any(getattr(cfg,key)!=value for key,value in expected.items()):
        raise ValueError('Pinned native ACT architecture/CVAE configuration differs')
    mapping={getattr(k,'value',k):getattr(v,'value',v) for k,v in cfg.normalization_mapping.items()}
    if any(mapping.get(key)!='MEAN_STD' for key in ('VISUAL','STATE','ACTION')):
        raise ValueError('ACT normalization configuration differs')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8',':16:8'):
        raise RuntimeError('Missing deterministiccuBLASworkspace before modelconstruction')
    cfg.optimizer_lr=1e-4;cfg.optimizer_lr_backbone=1e-5;cfg.optimizer_weight_decay=1e-4
    seed_all(seed)
    policy=ACTPolicy(cfg).cuda().float()
    # Dataset adapter already applies train-only action/state and fixed image
    # normalization. ACTPolicy.forward does not apply processors internally.
    return policy


def optimizer_and_scheduler(policy,updates=5000):
    import torch
    backbone=[p for n,p in policy.named_parameters() if n.startswith('model.backbone') and p.requires_grad]
    other=[p for n,p in policy.named_parameters() if not n.startswith('model.backbone') and p.requires_grad]
    if not backbone or not other:raise ValueError('Missing actual backbone/policy parameter group')
    optimizer=torch.optim.AdamW([dict(params=other,lr=1e-4,name='policy'),dict(params=backbone,lr=1e-5,name='backbone')],
                                weight_decay=1e-4)
    def multiplier(step):
        if step<500:return max(1,step)/500
        return max(0.,.5*(1+math.cos(math.pi*min(1.,(step-500)/max(1,updates-500)))))
    return optimizer,torch.optim.lr_scheduler.LambdaLR(optimizer,multiplier)


class Sampler:
    def __init__(self,lengths,seed):
        self.lengths=list(lengths);self.rng=np.random.default_rng(seed);self.exposure=np.zeros(len(lengths),dtype=np.int64)
    def draw(self,count):
        episodes=self.rng.integers(0,len(self.lengths),size=count)
        samples=[]
        for episode in episodes:
            self.exposure[episode]+=1;samples.append((int(episode),int(self.rng.integers(self.lengths[episode]))))
        return samples
    def state(self):return dict(rng=self.rng.bit_generator.state,exposure=self.exposure.tolist())
    def restore(self,state):self.rng.bit_generator.state=state['rng'];self.exposure=np.asarray(state['exposure'],dtype=np.int64)


def update(policy,optimizer,scheduler,dataset,sampler,guard=lambda:None):
    import torch
    import time
    started=time.monotonic();policy.train();optimizer.zero_grad(set_to_none=True)
    total,l1,kl,valid_labels=0.,0.,0.,0
    for _ in range(4):
        guard();batch=dataset.batch(sampler.draw(4),'cuda')
        # Apply exactly once: batch is already normalized by the source adapter.
        loss,details=policy(batch)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite ACT CVAE loss')
        (loss/4).backward();total+=float(loss.detach())/4
        l1+=details['l1_loss']/4;kl+=details.get('kld_loss',0.)/4
        valid_labels+=int((~batch['action_is_pad']).sum().item())
    norm=torch.nn.utils.clip_grad_norm_(policy.parameters(),10.,error_if_nonfinite=True)
    guard()
    optimizer.step();scheduler.step();torch.cuda.synchronize()
    return dict(stochastic_cvae_loss=total,padding_masked_l1_native_mean=l1,mean_kld=kl,
                valid_action_vectors=valid_labels,drawn_windows=16,gradient_norm=float(norm),
                group_lrs=[g['lr'] for g in optimizer.param_groups],elapsed_s=time.monotonic()-started)


def validation(policy,dataset,guard=lambda:None):
    import torch
    state=rng_state();policy.eval();groups=[];total_abs=0.;total_elements=0
    try:
        with torch.inference_mode():
            for episode,row in enumerate(dataset.rows):
                error_sum=0.;elements=0
                for anchor in range(0,row['steps'],4):
                    guard();indices=[(episode,t) for t in range(anchor,min(anchor+4,row['steps']))]
                    batch=dataset.batch(indices,'cuda');prediction=policy.predict_action_chunk(batch)
                    if prediction.shape!=batch['action'].shape:raise ValueError('Validation action shape')
                    mask=(~batch['action_is_pad']).unsqueeze(-1)
                    error_sum+=float(((prediction-batch['action']).abs()*mask).double().sum())
                    elements+=int(mask.sum())*2
                groups.append(dict(episode_id=row['episode_id'],absolute_error_sum=error_sum,valid_scalar_elements=elements,
                                   deterministic_zero_latent_valid_l1=error_sum/elements))
                total_abs+=error_sum;total_elements+=elements
        return dict(deterministic_zero_latent_valid_l1=total_abs/total_elements,
                    equal_trajectory_valid_l1=float(np.mean([v['deterministic_zero_latent_valid_l1'] for v in groups])),
                    valid_scalar_elements=total_elements,windows=sum(v['steps'] for v in dataset.rows),trajectories=groups)
    finally:restore_rng(state);policy.train()


def tensor_digest(state):
    import hashlib
    h=hashlib.sha256()
    for key,value in sorted(state.items()):
        h.update(key.encode());a=value.detach().cpu().contiguous().numpy();h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()
