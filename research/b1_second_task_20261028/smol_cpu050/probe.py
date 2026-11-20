"""Offline genuine CPU interfaces only; no weights, training or model forward.

Run with Anaconda python -I -B -X utf8. Only the new050 dependency directory
has precedence over the host. This never calls042.setup or copies NumPy.
"""
from pathlib import Path
import os
import sys
import hashlib
import importlib.metadata as metadata
import json

ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'.runtime/smol_cpu050'
SITE=RUN/'site'
TOKENIZER=ROOT/'.runtime/smolvla_portable_processor_r1_20261021/fresh_a_d4ed1f02a0694988a9c1d18be97f5ba0/vlm/7b375e1b73b11138ff12fe22c8f2822d8fe03467'

def main():
    assert sys.flags.isolated and sys.flags.no_user_site and sys.dont_write_bytecode
    if not (SITE/'lerobot').is_dir():
        raise RuntimeError('New050 genuine dependency site is not installed; no fallback to042 overlay')
    for key in ('HF_HOME','HF_HUB_CACHE','HF_DATASETS_CACHE','TORCH_HOME','XDG_CACHE_HOME'):
        os.environ[key]=str(RUN/'cache')
    os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    sys.path[:0]=[str(SITE),str(ROOT)]
    assert not any('smol_native042' in p or 'AppData\\Roaming' in p for p in sys.path)
    import torch
    import torchvision
    import pyarrow
    import numpy
    assert torchvision.extension._has_ops(), 'torchvision native operators unavailable'
    print('NATIVE_EXTENSION_CHECK',torchvision.ops.nms(torch.tensor([[0.,0.,1.,1.]]),torch.tensor([1.]),.5).tolist())
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from research.b1_second_task_20261028.smol_adapter041.adapter import configure,IMAGE_KEYS,TASK
    config=configure(SmolVLAConfig(device='cpu'))
    config.validate_features()
    assert config.input_features['observation.state'].shape==(11,)
    assert config.output_features['action'].shape==(4,)
    assert (config.chunk_size,config.n_action_steps,config.n_obs_steps)==(16,4,1)
    assert all(v.value=='IDENTITY' for v in config.normalization_mapping.values())
    print('REAL_CONFIG_PASS')
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
    config.vlm_model_name=str(TOKENIZER)
    pre,post=make_smolvla_pre_post_processors(config)
    print('REAL_PROCESSOR_CONSTRUCTED')
    batch={'observation.state':torch.arange(11,dtype=torch.float32)[None],
        'action':torch.arange(64,dtype=torch.float32).reshape(1,16,4),
        'action_is_pad':torch.zeros(1,16,dtype=torch.bool),'task':[TASK],
        **{k:torch.full((1,3,128,128),.25) for k in IMAGE_KEYS}}
    processed=pre(batch)
    for key in ('observation.state','action','action_is_pad',*IMAGE_KEYS):
        assert torch.equal(processed[key],batch[key]),key
    assert processed['observation.language.tokens'].ndim==2
    assert torch.equal(post(batch['action']),batch['action'])
    print('REAL_PROCESSOR_EXECUTED_SYNTHETIC_TENSORS_PASS')
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    print('REAL_POLICY_CLASS_IMPORT_PASS',SmolVLAPolicy)
    print(json.dumps({n:metadata.version(n) for n in ['torch','torchvision','numpy','pyarrow','lerobot','transformers','tokenizers','huggingface-hub']},indent=2))
    print('SCOPE: Windows CP311 CPU config/processor/class import only; no model forward, Linux qualification or learning evidence')

if __name__=='__main__': main()

