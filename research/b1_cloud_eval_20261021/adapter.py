"""Generic fresh six-model inference; exact source/model/stats binding, no launcher."""
import hashlib,importlib.util,json,sys
from pathlib import Path,PurePosixPath
from types import SimpleNamespace
OBS_KEYS={"observation.state","observation.images.cam_top","observation.images.cam_side"}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(1024**2):h.update(block)
    return h.hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def verify_package(package,expected,environment_source):
    package=Path(package).resolve();m=read(package/'manifest.json')
    if expected['source_profile']!='FRESH_SAME_CLOUD120_MAX133':raise ValueError('Only the new fresh-source experiment is accepted')
    if (m.get('schema'),m.get('bundle_kind'),m.get('line_id'),m.get('status'))!=('doastra.round2.portable.v1','cubeplace_inference','branch1_cubeplace','TRAINED_FINAL_INFERENCE_ONLY_NOT_RECOVERY_CAPSULE'):raise ValueError('Wrong inference package type or line')
    if sha(package/'manifest.json')!=expected['manifest_sha256'] or m['contract_id']!=digest({k:v for k,v in m.items() if k!='contract_id'}):raise ValueError('Frozen inference manifest differs')
    if m['contract_id']!=expected['inference_contract_id'] or m['step']!=10000 or m['registered_model']!=expected['item']:raise ValueError('Only the registered fixed10000 endpoint is accepted')
    seen=set()
    for a in m['assets']:
        name=a['relative_path'];rel=PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts or '\\' in name or ':' in name or name in seen:raise ValueError('Unsafe or duplicate model package asset')
        p=(package/name).resolve();p.relative_to(package)
        if p.is_symlink() or p.stat().st_size!=a['size_bytes'] or sha(p)!=a['sha256']:raise ValueError('Inference asset byte mismatch')
        seen.add(name)
    required={'model.safetensors','RECIPE.json','STATS.json','TASK_CONTRACT.json','TRAINING_CONTRACT.json',
        'frozen_model/__init__.py','frozen_model/vendor_model.py','frozen_model/vendor_data.py','frozen_model/control_memory.py',
        'portable_unit/__init__.py','portable_unit/manifest.py','TRAINING_RESULT.json','SOURCE_CHECKPOINT.json'}
    if not required<=seen:raise ValueError('Inference package incomplete')
    t=read(package/'TRAINING_CONTRACT.json');recipe=read(package/'RECIPE.json');stats=read(package/'STATS.json')
    if t.get('schema')!='doastra.b1.r2.fixed_final_training.v1' or t['contract_id']!=digest({k:v for k,v in t.items() if k!='contract_id'}) or t['contract_id']!=m['training_contract']:raise ValueError('New fixed-final training provenance required; legacy model cannot substitute')
    item=expected['item']
    if (t['dose'],t['seed'],t['updates'])!=(item['dose'],item['seed'],10000):raise ValueError('Dose/seed/step binding differs')
    result=read(package/'TRAINING_RESULT.json');checkpoint=read(package/'SOURCE_CHECKPOINT.json')
    if result.get('status')!='COMPLETE_FIXED_FINAL' or result.get('step')!=10000 or result.get('identity')!=t['identity']:raise ValueError('Training result is not the exact fixed-final identity')
    if checkpoint['sha256']!=t['checkpoint_sha256'] or m['source_checkpoint_sha256']!=t['checkpoint_sha256']:raise ValueError('Original recovery checkpoint provenance differs')
    if t['data_contract']!=expected['data_contract_id'] or t['outer_contract']!=expected['outer_input_contract_id']:raise ValueError('Model trained on a different dataset/source')
    if t['normalization_fit_ids']!=expected['base30_fit_ids'] or t['stats_sha256']!=expected['shared_stats_sha256'] or digest(stats)!=expected['shared_stats_sha256']:raise ValueError('Shared base30-fit normalization differs')
    if recipe!=expected['recipe'] or recipe!=t['recipe']:raise ValueError('Frozen ACT recipe differs')
    if (recipe['chunk_size'],recipe['action_steps'],recipe['control_memory'],recipe['task_reference'],recipe['image_size'],recipe['max_delta'])!=(16,4,'executed_target_v1','goal_position_v1',128,.008):raise ValueError('Unregistered observation/action/chunk semantics')
    if sha(package/'model.safetensors')!=expected['model_sha256'] or sha(environment_source)!=read(package/'TASK_CONTRACT.json')['environment']:raise ValueError('Checkpoint or exact environment source differs')
    return dict(status='FRESH_FIXED_MODEL_BYTES_AND_SOURCE_BINDING_PASS',model_id=item['id'],
        data_contract_id=t['data_contract'],inference_contract_id=m['contract_id'],training_contract_id=t['contract_id'],model_sha256=expected['model_sha256'])


def modules(package,expected,environment_source):
    verify_package(package,expected,environment_source)
    from importlib import import_module
    package=Path(package).resolve();portable=package/'portable_unit';existing=sys.modules.get('portable_unit')
    if existing is None:
        spec=importlib.util.spec_from_file_location('portable_unit',portable/'__init__.py',submodule_search_locations=[str(portable)])
        value=importlib.util.module_from_spec(spec);sys.modules['portable_unit']=value;spec.loader.exec_module(value)
    else:
        actual=Path(existing.__file__).resolve().parent
        for name in ('__init__.py','manifest.py'):
            if sha(actual/name)!=sha(portable/name):raise ValueError('Ambient portable helper source differs')
    name='_b1_fresh_fixed_'+expected['inference_contract_id'][:16]
    if name not in sys.modules:
        source=package/'frozen_model';spec=importlib.util.spec_from_file_location(name,source/'__init__.py',submodule_search_locations=[str(source)])
        value=importlib.util.module_from_spec(spec);sys.modules[name]=value;spec.loader.exec_module(value)
    return tuple(import_module(name+'.'+key) for key in ('vendor_model','vendor_data','control_memory'))


class FreshStudent:
    def __init__(self,package,expected,environment_source,*,device,policy=None):
        import numpy as np
        if device!='cuda' and expected.get('execution_mode')!='OFFLINE_ADAPTER_FIXTURE':raise ValueError('Formal new cloud evaluation requires CUDA; no silentCPU fallback')
        self.package=Path(package);self.identity=verify_package(package,expected,environment_source)
        self.model_module,self.data_module,self.memory_module=modules(package,expected,environment_source)
        self.recipe,self.stats=read(self.package/'RECIPE.json'),read(self.package/'STATS.json');self.device,self.policy=device,policy
        if self.policy is None:
            import torch
            if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('RESOURCE_UNAVAILABLE_CUDA')
            from safetensors.torch import load_file
            self.policy=self.model_module.model(SimpleNamespace(**self.recipe,device=device),128)
            self.policy.load_state_dict(load_file(str(self.package/'model.safetensors'),device=device),strict=True);self.policy.eval()
        self.generated_H16_chunks=0
        original=self.policy.predict_action_chunk
        def chunk(*args,**kwargs):
            self.generated_H16_chunks+=1
            return original(*args,**kwargs)
        self.policy.predict_action_chunk=chunk
        self.memory=self.memory_module.ControlMemory('executed_target_v1',max_delta=.008)
        self.mean,self.std=np.asarray(self.stats['action']['mean']),np.asarray(self.stats['action']['std'])
        self.goal=self.pending=None;self.rejected=False

    def reset(self, known_goal):
            import numpy as np
            goal = np.array(known_goal, dtype=np.float32, copy=True)
            if goal.shape != (2,) or not np.isfinite(goal).all():
                raise ValueError('Invalid reset goal')
            self.policy.reset()
            self.generated_H16_chunks = 0
            self.memory.reset()
            self.goal, self.pending, self.rejected = goal, None, False
    def propose(self, observation):
            import numpy as np
            import torch
            if self.goal is None or self.pending is not None or self.rejected:
                raise RuntimeError('Reset required, unacknowledged action or terminal rejection')
            batch = observation_batch(observation, self.goal, self.memory, self.stats, self.device,
                                      self.data_module, self.memory_module)
            with torch.no_grad():
                prediction = self.policy.select_action(batch).detach().cpu().numpy()
            if prediction.shape != (1, 4) or not np.isfinite(prediction).all():
                raise RuntimeError('Nonfinite or malformed policy action')
            raw = prediction[0] * self.std + self.mean
            self.pending = np.clip(raw, -1, 1)
            return {'raw_action': raw.copy(), 'action': self.pending.copy(),
                    'memory_before': self.memory.channel().copy(), 'accepted': False}
    def accepted(self, action):
            import numpy as np
            if self.pending is None or not np.array_equal(np.asarray(action), self.pending):
                raise ValueError('Only the exact pending accepted command can be committed')
            self.memory.commit(self.pending)
            self.pending = None
    def reject(self):
            if self.pending is None:
                raise RuntimeError('No pending command')
            self.pending, self.rejected = None, True


def observation_batch(observation, known_goal, memory, stats, device, data_module, memory_module):
    """The caller supplies reset-known goal; truth objects cannot enter this API."""
    import numpy as np
    import torch
    if set(observation) != OBS_KEYS:
        raise ValueError('Expected only dual RGB and six joints')
    joints = np.asarray(observation['observation.state'])
    goal = np.asarray(known_goal)
    if joints.shape != (6,) or goal.shape != (2,) or not np.isfinite(joints).all() or not np.isfinite(goal).all():
        raise ValueError('Invalid joints or reset-known goal')
    batch = {'observation.state': torch.as_tensor(np.r_[joints, goal][None].copy(), device=device)}
    for camera in ('cam_top', 'cam_side'):
        key = 'observation.images.' + camera
        image = np.asarray(observation[key])
        if image.shape != (128, 128, 3) or image.dtype != np.uint8:
            raise ValueError('Expected raw uint8 RGB128')
        batch[key] = torch.as_tensor(image.transpose(2, 0, 1)[None].copy(), device=device)
    return memory_module.append_channels(data_module.normalize(batch, stats, 'goal_position_v1'), memory.channel()[None])
