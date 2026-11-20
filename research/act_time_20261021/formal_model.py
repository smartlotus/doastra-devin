"""Load one pinned final training capsule, without constructing an optimizer."""
from pathlib import Path
from .formal_contract import file_sha, read, validate_model_manifest


def load(contract, root, event):
    import importlib.metadata as md
    import torch
    from lerobot.policies.act import modeling_act
    from research.pusht_act_pool_20261021.portable_unit.vendor_act import make_model, tensor_digest
    root=Path(root);bindings=contract['bindings']
    def path(key):return root/bindings[key]['path']
    manifest=read(path('model_manifest'));validate_model_manifest(manifest,contract,root)
    if not torch.cuda.is_available():raise RuntimeError('Formal cloud CUDA required')
    if md.version('lerobot')!='0.4.4' or file_sha(modeling_act.__file__)!='69301fff11cbb8f4ba7bfe473a55ba488c3d2f89c25ecdfe512347a93b4ad04f':
        raise ValueError('Qualified native ACT implementation differs')
    event('model_load_entered',dict(checkpoint_sha256=bindings['checkpoint']['sha256']))
    saved=torch.load(path('checkpoint'),map_location='cpu',weights_only=False)
    if (saved['step']!=5000 or saved['identity']!=manifest['identity']
            or saved['platform']!=manifest['platform'] or saved['precision']!='fp32'
            or saved['scaler'] is not None):
        raise ValueError('Final capsule metadata differs')
    model=make_model(7101,path('config'),path('backbone'))
    model.load_state_dict(saved['model'],strict=True);del saved
    from research.pusht_act_pool_20261021.portable_unit.state import fingerprint
    if fingerprint(model.state_dict())!=manifest['tensor_fingerprint']:
        raise ValueError('Actual model tensors differ from formal producer fingerprint')
    model.eval();model.requires_grad_(False)
    identity=dict(scope='FORMAL_LARGE96',seed=7101,step=5000,dose=96,
                  checkpoint_sha256=bindings['checkpoint']['sha256'],
                  stats_sha256=bindings['statistics']['sha256'],tensor_sha256=tensor_digest(model.state_dict()))
    event('strict_model_load_returned',identity)
    statistics=read(path('statistics'))
    return model,statistics.get('stats',statistics),identity
