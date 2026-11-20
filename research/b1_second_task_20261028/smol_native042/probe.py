"""Offline real-package import/config/processor probe; never loads model weights."""
from pathlib import Path
import os
import sys
import zipfile
import shutil

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
WHEEL = ROOT / 'webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/environment_payload/lerobot-0.4.4-1doastra565be0384b32-py3-none-any.whl'
TOKENIZER = ROOT / '.runtime/smolvla_portable_processor_r1_20261021/fresh_a_d4ed1f02a0694988a9c1d18be97f5ba0/vlm/7b375e1b73b11138ff12fe22c8f2822d8fe03467'

def setup():
    for key in ('HF_HOME', 'HF_HUB_CACHE', 'HF_DATASETS_CACHE', 'TORCH_HOME', 'XDG_CACHE_HOME'):
        os.environ[key] = str(HERE / '_cache')
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
    sys.dont_write_bytecode = True
    vendor = HERE / '_vendor'
    if not (vendor / 'lerobot').exists():
        with zipfile.ZipFile(WHEEL) as z:
            z.extractall(vendor)
    npbase = ROOT / '.runtime/branch3_runtime_candidate_r1/venv/Lib/site-packages'
    if not (vendor / 'numpy').exists():
        for name in ('numpy', 'numpy.libs', 'numpy-1.26.4.dist-info'):
            shutil.copytree(npbase / name, vendor / name, ignore=shutil.ignore_patterns('__pycache__'))
    sys.path.insert(0, str(vendor))
    sys.path.append(str(ROOT / '.runtime/can_act_config_repair_v1/deps'))

def main():
    setup()
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from research.b1_second_task_20261028.smol_adapter041.adapter import configure, IMAGE_KEYS, TASK
    import torch
    config = configure(SmolVLAConfig(device='cpu'))
    config.validate_features()
    print('REAL_CONFIG_PASS', config)
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
    config.vlm_model_name = str(TOKENIZER)
    pre, post = make_smolvla_pre_post_processors(config)
    print('REAL_PROCESSOR_CONSTRUCTED', pre, post)
    batch = {'observation.state': torch.arange(11, dtype=torch.float32)[None],
             'action': torch.arange(64, dtype=torch.float32).reshape(1,16,4),
             'action_is_pad': torch.zeros(1,16,dtype=torch.bool), 'task': [TASK],
             **{k: torch.full((1,3,128,128),.25) for k in IMAGE_KEYS}}
    processed = pre(batch)
    for key in ('observation.state','action','action_is_pad',*IMAGE_KEYS):
        assert torch.equal(processed[key], batch[key]), key
    assert processed['observation.language.tokens'].ndim == 2
    assert torch.equal(post(batch['action']),batch['action'])
    print('REAL_PROCESSOR_EXECUTED_ON_SYNTHETIC_INPUT_PASS')
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    print('REAL_POLICY_IMPORTED', SmolVLAPolicy)

if __name__ == '__main__':
    main()
