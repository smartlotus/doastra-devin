"""Formal data/Base12-to-fixed250 composition. No work runs on import."""
from pathlib import Path
import random
from .state import REAL,digest,Checkpoints,Provider
from .backend import Pi0Backend
from .engine import run
from research.pi0_min_train_20261021.core import read,sha,Processor,load_tokenizer,make_config,policy_class,strict_load,verify_environment
from research.pi0_min_train_20261021.science_next.data import CommonData


def admitted_data(root,expected_sha):
    root=Path(root);m=read(root/'manifest.json')
    if m.get('synthetic') or m.get('execution_kind')=='SYNTHETIC_INTERFACE_ONLY':
        raise ValueError('Synthetic input cannot be a formal source')
    return CommonData(root,expected_sha,seed=7101)


def seed_training():
    import numpy as np
    import torch
    random.seed(7101);np.random.seed(7101);torch.manual_seed(7101);torch.cuda.manual_seed_all(7101)


def prepare_base(root,data):
    """Future GPU call only: constructs official Base before native/Base evaluation."""
    import os
    import torch
    from research.pi0_min_train_20261021.worker import tensor_sha
    if not isinstance(data,CommonData):raise ValueError('Actual admitted common96 reader required')
    root=Path(root);verify_environment(root)
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':raise ValueError('Deterministic CUBLAS not set')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise ValueError('BF16 CUDA required')
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    seed_training();assets=read(root/'ASSET_REVISIONS.json')
    processor=Processor(data.stats,load_tokenizer(root/'tokenizer',read(root/'TOKENIZER_FILES.json')))
    cfg=make_config(root/'base/config.json','cpu');cfg.scheduler_warmup_steps=25;cfg.scheduler_decay_steps=250
    model=policy_class()(cfg)
    loading=strict_load(model,root/'base/model.safetensors',assets['weight_sha256'])
    model.to('cuda');model.config.device='cuda';model.eval()
    hashes={n:tensor_sha(p) for n,p in model.named_parameters() if p.requires_grad}
    return dict(model=model,processor=processor,loading=loading,official_trainable_hashes=hashes)


def validate_base_rows(rows,roots,identity):
    expected={(root,c) for root in roots for c in ('home','target_x_p030')}
    if len(rows)!=12 or {(r['root'],r['condition']) for r in rows}!=expected:
        raise ValueError('All12 fixed Base cases required before adaptation')
    for row in rows:
        if (row['status'] not in ('VALID_SUCCESS','VALID_FAILURE','INVALID')
                or row['identity']!=dict(identity,endpoint='official_Base_common_stats')
                or not row.get('initial_fingerprint')):
            raise ValueError('Base endpoint incomplete, UNKNOWN or identity differs')


def train_after_base(root,data,base,identity,base_rows,roots,*,output,checkpoints,storage,resume=None):
    """Weights are the unchanged official Base already used for Base12.

    Native unit JSON contains full identity and initial fingerprint; its durable
    CLOSED/SHA and provider evidence must be checked by the outer owner caller.
    """
    from research.pi0_min_train_20261021.worker import tensor_sha
    if (identity['data_manifest_sha256']!=data.manifest_sha256
            or identity['stats_sha256']!=digest(data.stats)):
        raise ValueError('Actual reader/stats differ from frozen identity')
    validate_base_rows(base_rows,roots,identity)
    if resume is None:
        current={n:tensor_sha(p) for n,p in base['model'].named_parameters() if p.requires_grad}
        if current!=base['official_trainable_hashes']:raise ValueError('Engineering/adapted weights cannot initialize formal run')
        seed_training()
    backend=Pi0Backend(base['model'],base['processor'],identity,base['loading'])
    store=Checkpoints(checkpoints,identity,REAL,Provider(storage))
    return run(output,backend,data,store,resume=resume,stop_requested=lambda:(Path(root)/'STOP').exists())
