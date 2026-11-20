"""Exact B1 state and source reuse for the separately scoped exposure screen."""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace
from research.pusht_formal_act_20261024.portable_unit import state as capsule

STATE_SHA = '2eb78e324777dd6c22e60aaa6c4e24e69483a6c3679ada72d502601210ae1e59'
MEMBER_SHA = '3076af95e006d57167f1e0dd725beb5876e68e6d5005ed0b8475f970a6fc0d14'


def load_original(path):
    import torch
    with Path(path).open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=STATE_SHA:
            raise ValueError('Original full-state archive differs')
    with tarfile.open(path) as t:
        members=[m for m in t if m.name.endswith('.pt')]
        if len(members)!=1:raise ValueError('Ambiguous state archive')
        raw=t.extractfile(members[0]).read()
    if hashlib.sha256(raw).hexdigest()!=MEMBER_SHA:raise ValueError('Original state member differs')
    value=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
    if value['step']!=10000 or value['sampled_windows']!=40000:
        raise ValueError('Original fixed endpoint required')
    return value


def restore_pair_state(policy, optimizer, original):
    """Deep copies prevent optimizer.load_state_dict from aliasing the next arm."""
    policy.load_state_dict(deepcopy(original['model']),strict=True)
    optimizer.load_state_dict(deepcopy(original['optimizer']))
    capsule.restore_rng(deepcopy(original['rng']))
    actual={'model':policy.state_dict(),'optimizer':optimizer.state_dict(),'rng':capsule.rng()}
    identity={k:capsule.fingerprint(v) for k,v in actual.items()}
    if any(identity[k]!=capsule.fingerprint(original[k]) for k in actual):
        raise ValueError('Restored model/optimizer/RNG differs')
    return identity


class Backend:
    def __init__(self, dataset_root, inference_package, expected_model, environment_source, state_archive):
        import importlib.metadata
        import numpy as np
        import torch
        from research.kaggle_adapter_20261024.b1_execution import qualify_runtime
        from research.b1_cloud_eval_20261021.adapter import modules
        from .staging import verify_staged
        self.runtime=qualify_runtime()
        self.root=Path(dataset_root).resolve()
        self.contract,self.manifest=verify_staged(self.root)
        for name,expected in self.manifest['runtime']['versions'].items():
            if importlib.metadata.version(name)!=expected:
                raise ValueError('Original training dependency differs: '+name)
        source_root=Path(importlib.metadata.distribution('lerobot').locate_file('lerobot'))
        for relative, expected in self.manifest['runtime']['lerobot_source_hashes'].items():
            if hashlib.sha256((source_root/relative).read_bytes()).hexdigest()!=expected:
                raise ValueError('Original lerobot source differs')
        self.original=load_original(state_archive)
        if torch.cuda.device_count()!=len(self.original['rng']['cuda']):
            raise ValueError('Expose only original CUDA device count before importing torch')
        self.model_module,self.data_module,_=modules(inference_package,expected_model,environment_source)
        self.recipe=json.loads((Path(inference_package)/'RECIPE.json').read_text())
        if self.recipe!=self.original['recipe'] or self.contract['stats']!=self.original['stats']:
            raise ValueError('Original recipe/statistics differ')
        bundle={k:self.contract[k] for k in ('task_contract','stats','episodes')}
        bundle['splits']={'train':self.contract['data']['expanded_ids']}
        self.dataset=self.data_module.ChunkDataset(self.root,'train',16,bundle=bundle,
            episode_ids=bundle['splits']['train'],task_reference='goal_position_v1',control_memory='executed_target_v1')
        self.indices={r['id']:i for i,r in enumerate(self.dataset.rows)}
        self.mean=np.asarray(self.original['stats']['action']['mean'])
        self.std=np.asarray(self.original['stats']['action']['std'])
        self.policy=self.optimizer=None;self.arm=None;self.step=0;self.restored=set()

    def restore_initial(self,arm):
        import torch
        if arm not in ('uniform','mixed') or arm in self.restored:
            raise ValueError('Only one construction per arm')
        self.close();self.restored.add(arm);self.arm=arm;self.step=0
        self.model_module.seed_all(886101)
        self.policy=self.model_module.model(SimpleNamespace(**self.recipe,device='cuda'),128).float()
        self.optimizer=torch.optim.AdamW(self.policy.parameters(),lr=1e-4,weight_decay=1e-4)
        return restore_pair_state(self.policy,self.optimizer,self.original)

    def predict_raw(self,anchor):
        import torch
        i=self.indices[anchor['episode_id']];frame=anchor['frame']
        saved=capsule.rng();was_training=self.policy.training
        try:
            batch=self.dataset.batch([(i,frame)],'cuda');self.policy.eval()
            with torch.no_grad():prediction=self.policy.predict_action_chunk(batch)[0,0].cpu().numpy()
            return (prediction*self.std+self.mean).tolist(),self.dataset.arrays[i]['action'][frame].tolist()
        finally:
            capsule.restore_rng(saved);self.policy.train(was_training)

    def update(self,windows):
        import torch
        if len(windows)!=4 or self.step>=1000:raise ValueError('Fixed batch/update cap exceeded')
        indices=[(self.indices[w['episode_id']],w['start_frame']) for w in windows]
        batch=self.dataset.batch(indices,'cuda');self.policy.train();self.optimizer.zero_grad(set_to_none=True)
        loss,_=self.policy(batch)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss before update')
        loss.backward();torch.nn.utils.clip_grad_norm_(self.policy.parameters(),10.,error_if_nonfinite=True)
        self.optimizer.step();self.step+=1
        return float(loss.detach())

    def save(self,path):
        if self.policy is None or self.optimizer is None:raise ValueError('No restorable model')
        from .worker import SCHEDULE_SHA
        capsule.save(path,{'schema':'b1.exposure-screen.state.v1','arm':self.arm,'step':self.step,
            'model':self.policy.state_dict(),'optimizer':self.optimizer.state_dict(),'rng':capsule.rng(),
            'schedule_sha256':SCHEDULE_SHA,'original_checkpoint_sha256':MEMBER_SHA,
            'recipe':self.recipe,'stats':self.original['stats'],'runtime':self.runtime,
            'resume_authorized':False})

    def close(self):
        self.policy=self.optimizer=None
