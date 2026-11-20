"""CPU checkpoint metadata and NumPy sampler replay only; no model forward."""
import os,sys,json,hashlib
from pathlib import Path
from copy import deepcopy
root=Path(__file__).resolve().parents[2]
for name,value in {'HF_HOME':'.runtime/cache/hf','HF_HUB_CACHE':'.runtime/cache/hf/hub',
 'HF_DATASETS_CACHE':'.runtime/cache/datasets','TORCH_HOME':'.runtime/cache/torch',
 'TORCH_EXTENSIONS_DIR':'.runtime/torch_extensions','MPLCONFIGDIR':'.runtime/matplotlib',
 'XDG_CACHE_HOME':'.runtime/cache','TEMP':'.runtime/tmp','TMP':'.runtime/tmp','TMPDIR':'.runtime/tmp',
 'CUDA_CACHE_PATH':'.runtime/cuda','NUMBA_CACHE_DIR':'.runtime/numba'}.items():os.environ[name]=str(root/value)
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
sys.path[:0]=[str(root),str(root/'src')]
import numpy as np
import torch
from research.recovery_learning.training import FiveSamplers,recovery_indices
from research.coupled_learning.training import FourSamplers
from research.late_supervision.training import late_indices
from research.f4_learning.dense_cache import load_pool
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
canon=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'))
cfg=read(root/'plans/20261012_recovery_learning/CONTRACT.json')
deps=('research/recovery_learning/training.py','research/coupled_learning/training.py',
 'research/late_supervision/training.py','research/baseline_stability/training.py',
 'research/angular_supervision/training.py','research/masked_terminal_v2/training.py',
 'research/f4_learning/dense_cache.py','research/skill_recovery/teacher_feature_bridge.py')
source_map={k.replace('\\','/'):v for k,v in cfg['sources'].items()}
for name in deps:assert sha(root/name)==source_map[name],name
dense=load_pool(cfg['dense_cache'],'train')
def seeds(folder):
    with np.load(Path(folder)/'FEATURES.npz',allow_pickle=False) as z:
        return z['reset_seeds'].copy(),len(z['z'])
old,_=seeds(cfg['old_features']);angular,_=seeds(cfg['angular_features']);_,coupled_n=seeds(cfg['coupled_features'])
recovery,_=seeds(root/'runs/recovery_learning_20261012/features')
def checkpoint(folder):
    folder=Path(folder);pointer=read(folder/'CHECKPOINT.json')['current'];path=folder/pointer['file']
    assert sha(path)==pointer['sha256']
    return torch.load(path,map_location='cpu',weights_only=False),pointer,path
def steps(optimizer):return sorted({int(v['step'].item()) for v in optimizer['state'].values()})
rows=[]
for seed in (6101,6102):
    source,sp,sfile=checkpoint(cfg['initial'][str(seed)]['run'])
    folder=root/f'runs/recovery_learning_20261012/training/control_{seed}'
    saved,ep,efile=checkpoint(folder);result=read(folder/'RESULT.json')
    assert sp['sha256']==cfg['initial'][str(seed)]['sha256']==result['initialization']['source_endpoint_sha256']
    assert steps(source['optimizer'])==[3600] and steps(saved['optimizer'])==[3800]
    assert result['status']=='COMPLETE' and result['updates']==200 and ep['step']==200
    assert ep['sha256']==result['endpoint_sha256']
    assert result['mixture']==dict(dense=192,old_late=96,angular=48,old_coupled=48,recovery=0)
    rng=FiveSamplers(seed,100000,200000,300000,400000)
    FourSamplers.state.fset(rng,deepcopy(source['sampler_rng']))
    draw_sha=hashlib.sha256()
    for _ in range(200):
        draws=(rng.original.integers(len(dense['z']),size=64),late_indices(old,rng.late,192),
            late_indices(angular,rng.angular,96),rng.coupled.integers(coupled_n,size=48),
            recovery_indices(recovery,rng.recovery,24))
        for d in draws:draw_sha.update(np.asarray(d,dtype=np.int64).tobytes())
    assert canon(rng.state)==canon(saved['sampler_rng']),f'{seed}: historical final sampler differs'
    rows.append(dict(seed=seed,source_checkpoint_sha256=sp['sha256'],source_optimizer_steps=3600,
        control_checkpoint_sha256=ep['sha256'],control_optimizer_steps=3800,
        control_result_sha256=sha(folder/'RESULT.json'),initial_pointer_sha256=sha(Path(cfg['initial'][str(seed)]['run'])/'CHECKPOINT.json'),
        control_pointer_sha256=sha(folder/'CHECKPOINT.json'),all_five_sampler_streams_reproduced=True,
        draw_sequence_sha256=draw_sha.hexdigest()))
output=dict(status='PASS_HISTORICAL_CONTROL_REUSE_BINDINGS',
    scope='Actual saved optimizer counts, unchanged training dependencies and200-step NumPy sampling replay. No retraining, model construction, new feature encoding, policy forward, simulation or teacher query.',
    rows=rows,dependencies={n:sha(root/n) for n in deps},dense_groups=len(dense['z']),
    training=dict(updates=200,batch=64,total_contexts=384,lr=cfg['train']['lr'],weight_decay=cfg['train']['weight_decay'],beta=cfg['train']['beta']),
    reusable_control_endpoints=True,
    condition='New candidate preserves the full historical base draw sequence, input caches, loss and optimizer continuation; only eight dense slots become point-supervision. New evaluation on actual636 states is still required.',
    new_training=0,new_student_forward=0,new_teacher_query=0)
target=root/'plans/20261015_student636_targeted_correction';target.mkdir(exist_ok=True)
with (target/'CONTROL_REUSE_AUDIT.json').open('x',encoding='utf-8') as f:json.dump(output,f,indent=2)
print(json.dumps(dict(status=output['status'],rows=rows,training=output['training'])))
