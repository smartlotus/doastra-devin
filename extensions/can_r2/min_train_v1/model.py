"""Explicit current Can ACT factory. Torch/LeRobot only inside admitted CUDA job."""
import os,random,json
from pathlib import Path
import numpy as np
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
def construct(unit,output,mode):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Actual CUDA required; no local/CPU model fallback')
    from extensions.can_r2.act_adapter import make_config,CanACTSpec
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.configs.types import NormalizationMode
    seed=unit['optimizer_seed'];recipe=unit['recipe']
    cfg=make_config(CanACTSpec());cfg.use_amp=False;cfg.pretrained_path=None
    cfg.normalization_mapping={name:NormalizationMode.IDENTITY for name in ('VISUAL','STATE','ACTION')}
    cfg.optimizer_lr=recipe['learning_rate'];cfg.optimizer_lr_backbone=recipe['learning_rate'];cfg.optimizer_weight_decay=recipe['weight_decay']
    output=Path(output);directory=output/('config_'+mode);cfg.save_pretrained(directory)
    loaded=ACTConfig.from_pretrained(directory,local_files_only=True);loaded.validate_features()
    if loaded.device!='cuda' or loaded.pretrained_backbone_weights is not None or loaded.pretrained_path is not None or loaded.use_amp or loaded.n_obs_steps!=1 or loaded.chunk_size!=16 or loaded.n_action_steps!=4:raise ValueError('Actual registered ACT config changed')
    expected=dict(dim_model=128,n_heads=4,dim_feedforward=512,n_encoder_layers=2,n_decoder_layers=1,latent_dim=16,n_vae_encoder_layers=1,use_vae=True,dropout=0.,kl_weight=10.,vision_backbone='resnet18')
    if any(getattr(loaded,k)!=v for k,v in expected.items()):raise ValueError('Explicit Can architecture differs')
    if loaded.input_features['observation.state'].shape!=(9,) or loaded.output_features['action'].shape!=(7,) or any(v.shape!=(3,84,84) for v in loaded.image_features.values()):raise ValueError('Actual registered Can features differ')
    if set(loaded.image_features)!= {'observation.images.agentview','observation.images.robot0_eye_in_hand'} or any(v!=NormalizationMode.IDENTITY for v in loaded.normalization_mapping.values()):raise ValueError('External processor would be duplicated')
    roundtrip=output/('config_'+mode+'_roundtrip');loaded.save_pretrained(roundtrip)
    config=json.loads((directory/'config.json').read_bytes())
    if json.loads((roundtrip/'config.json').read_bytes())!=config:raise ValueError('Actual ACT config registry roundtrip differs')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    policy=ACTPolicy(loaded).to('cuda').float()
    optimizer=torch.optim.AdamW(policy.parameters(),lr=recipe['learning_rate'],weight_decay=recipe['weight_decay'],foreach=False,fused=False)
    return policy,optimizer,config
