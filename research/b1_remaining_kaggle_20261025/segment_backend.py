"""Original B1 update recipe with explicit complete-state segment restoration.

No CLI/launch admission. The prospective controller must bind sources, budget,
provider predecessor and qualification before constructing this backend.
"""
from copy import deepcopy
import importlib
import importlib.metadata
from pathlib import Path
import sys
from research.pusht_formal_act_20261024.portable_unit import state
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha
from .restore_inputs import audit
from .host_commit import MODELS


def restore_state(value, policy, optimizer, stream, *, identity, platform, stats, recipe):
    if (value['identity'] != identity or value['platform'] != platform
            or value['stats'] != stats or value['recipe'] != recipe
            or value['precision'] != 'fp32' or value['scheduler'] is not None
            or value['scaler'] is not None or type(value['step']) is not int
            or not 0 <= value['step'] <= 10000 or value['sampled_windows'] != value['step']*4):
        raise ValueError('Full-state identity/recipe/cursor differs')
    if len(value['sampler']['sample_trace']) != value['step']:
        raise ValueError('Incomplete sampler history')
    policy.load_state_dict(deepcopy(value['model']), strict=True)
    optimizer.load_state_dict(deepcopy(value['optimizer']))
    stream.restore(deepcopy(value['sampler']))
    state.restore_rng(deepcopy(value['rng']))
    actual = dict(model=policy.state_dict(),optimizer=optimizer.state_dict(),
                  sampler=stream.state(),rng=state.rng())
    for key,v in actual.items():
        if state.fingerprint(v) != state.fingerprint(value[key]):
            raise ValueError('Restored state differs: '+key)
    return value['step']


class Backend:
    def __init__(self, root, model, identity, *, qualification=False):
        self.root=Path(root).resolve(); audit(self.root)
        self.contract=read(self.root/'cubeplace_contract.json')
        outer=read(self.root/'manifest.json')
        expected_models={r['id']:r for r in self.contract['experiment']['model_order']}
        if qualification:
            if model != dict(id='qualification',dose=30,seed=886102):
                raise ValueError('Separate fixed qualification model required')
        elif model.get('id') not in MODELS or expected_models.get(model['id']) != model:
            raise ValueError('Only original remaining models allowed')
        # A fresh subprocess is required if frozen package names were used elsewhere.
        for name,module in list(sys.modules.items()):
            if name.split('.')[0] in ('portable_unit','cubeplace_unit'):
                path=getattr(module,'__file__',None)
                if path is None or not Path(path).resolve().is_relative_to(self.root):
                    raise ValueError('Foreign frozen package already imported')
        sys.path.insert(0,str(self.root))
        self.original=importlib.import_module('cubeplace_unit.model_backend')
        self.adapter=importlib.import_module('cubeplace_unit.adapter')
        index={a['relative_path']:a['sha256'] for a in outer['assets']}
        for name,module in list(sys.modules.items()):
            if name.split('.')[0] in ('portable_unit','cubeplace_unit') and getattr(module,'__file__',None):
                p=Path(module.__file__).resolve();rel=p.relative_to(self.root).as_posix()
                if index.get(rel) != sha(p):raise ValueError('Executing original source differs')
        for name,version in outer['runtime']['versions'].items():
            if importlib.metadata.version(name)!=version:raise ValueError('Training dependency differs: '+name)
        lr=Path(importlib.metadata.distribution('lerobot').locate_file('lerobot'))
        for rel,expected in outer['runtime']['lerobot_source_hashes'].items():
            if sha(lr/rel)!=expected:raise ValueError('LeRobot source differs')
        from research.kaggle_adapter_20261024.b1_execution import qualify_runtime
        self.platform=qualify_runtime()
        import torch
        if torch.cuda.device_count()!=1:raise ValueError('Expose exactly one CUDA device')
        self.adapter.verify(self.root,self.contract,formal=True)
        self.dataset=self.adapter.dataset(self.root,self.contract,model['dose'])
        self.validation=self.adapter.dataset(self.root,self.contract,model['dose'],'validation')
        self.policy,self.optimizer=self.original.construct(self.contract,model['seed'],qualification)
        self.stream=self.original.SamplingStream(self.dataset,model['seed'])
        self.identity=identity;self.step=0;self.history=[];self.prior_elapsed=0.

    def update(self):
        result=self.original.update(self.policy,self.optimizer,self.dataset,self.stream)
        self.step+=1
        return result

    def validate(self):
        result=self.original.vendor_model.validation(self.policy,self.validation,'cuda')
        self.history.append(dict(step=self.step,l1=result))
        return result

    def save(self,path,elapsed):
        value=self.original.capsule(self.step,self.policy,self.optimizer,self.stream,
            self.identity,elapsed,self.platform,self.contract['stats'])
        value['validation_history']=deepcopy(self.history)
        state.save(path,value)
        return dict(step=self.step,sha256=sha(path),bytes=Path(path).stat().st_size)

    def restore(self,path,expected_sha):
        if sha(path)!=expected_sha:raise ValueError('Explicit capsule hash required')
        import torch
        value=torch.load(path,map_location='cpu',weights_only=False)
        self.step=restore_state(value,self.policy,self.optimizer,self.stream,
            identity=self.identity,platform=self.platform,stats=self.contract['stats'],recipe=self.original.RECIPE)
        self.history=deepcopy(value['validation_history']);self.prior_elapsed=value['elapsed']
        return self.step
