"""Finite real checkpoint serving replay; run in the pinned cloud environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from .serving import ARMS, OBS_KEYS, Serving


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding='utf8'))


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())


def preflight(root,spec):
    import numpy as np
    root=Path(root).resolve();case=read(root/'CASE.json')
    canonical=json.dumps(case['stats'],sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    if (hashlib.sha256(canonical.encode()).hexdigest()!=case['stats_sha256']
            or case['action_stats']!=case['stats']['action'] or case['action_units']!='absolute XY metres'):
        raise ValueError('Declared normalization/unit identity differs from actual statistics')
    for asset in case['assets']:
        path=(root/asset['path']).resolve();path.relative_to(root)
        if path.stat().st_size!=asset['bytes'] or sha(path)!=asset['sha256']:
            raise ValueError('Package asset differs: '+asset['path'])
    if case['scope']!='ENGINEERING_SERVING_ONLY_NOT_FORMAL96' or case['optimizer_updates']!=0:
        raise ValueError('Wrong inference scope')
    with np.load(root/'inputs.npz',allow_pickle=False) as archive:
        inputs={k:archive[k].copy() for k in archive.files}
    if set(inputs)!=set(OBS_KEYS): raise ValueError('Only deployment observations allowed')
    for key,shape in zip(OBS_KEYS,((8,3,224,224),(8,3,224,224),(8,5))):
        if inputs[key].shape!=shape or inputs[key].dtype!=np.float32 or not np.isfinite(inputs[key]).all():
            raise ValueError('Real input shape/dtype/finite differs '+key)
    if spec is not None:
        if spec['scope'] not in ('HISTORICAL_ENGINEERING','MINIMUM_TRAIN_ENGINEERING'):
            raise ValueError('Do not label engineering checkpoint formal96')
        for key in ('checkpoint','config','backbone'):
            asset=spec[key]
            if sha(asset['path'])!=asset['sha256']: raise ValueError('External '+key+' differs')
        if spec['stats_sha256']!=case['stats_sha256']: raise ValueError('Checkpoint/input normalization not identical')
    return case,inputs


def run(root,spec_path,output,mode):
    spec=read(spec_path);case,inputs=preflight(root,spec);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    events=output/(mode+'_EVENTS.jsonl')
    with events.open('x',encoding='utf8'): pass
    def event(kind,value):
        with events.open('a',encoding='utf8') as stream:
            stream.write(json.dumps(dict(event=kind,pid=os.getpid(),utc=time.time(),value=value),allow_nan=False)+'\n')
            stream.flush();os.fsync(stream.fileno())
    import importlib.metadata as md
    import torch
    from research.pusht_act_pool_20261021.portable_unit.vendor_act import make_model,tensor_digest,rng_state,restore_rng
    if md.version('lerobot')!='0.4.4': raise ValueError('Pinned LeRobot0.4.4 required')
    from lerobot.policies.act import modeling_act
    if sha(modeling_act.__file__)!='69301fff11cbb8f4ba7bfe473a55ba488c3d2f89c25ecdfe512347a93b4ad04f':
        raise ValueError('Native serving source differs from qualified wheel')
    if not torch.cuda.is_available(): raise RuntimeError('Cloud CUDA required; no local heavy model fallback')
    identity=dict(checkpoint_sha256=spec['checkpoint']['sha256'],scope=spec['scope'],
        stats_sha256=case['stats_sha256'],inputs_sha256=sha(Path(root)/'inputs.npz'),
        native_source_sha256=sha(modeling_act.__file__),torch=torch.__version__,cuda=torch.version.cuda)
    event('model_load_entered',identity)
    model=make_model(7101,spec['config']['path'],spec['backbone']['path'])
    if spec['checkpoint']['format'] in ('full_state_model','historical_model_only'):
        value=torch.load(spec['checkpoint']['path'],map_location='cpu',weights_only=False)
        if spec['checkpoint']['format']=='historical_model_only':
            if value['stats']!=case['stats'] or value['seed']!=7101 or value['step']!=5000:
                raise ValueError('Historical model metadata/normalizer differs')
        weights=value['model'];model.load_state_dict(weights,strict=True);del weights,value
    elif spec['checkpoint']['format']=='safetensors':
        from safetensors.torch import load_file
        weights=load_file(spec['checkpoint']['path'],device='cpu');model.load_state_dict(weights,strict=True);del weights
    else: raise ValueError('Unsupported explicit checkpoint format')
    model.eval();model.requires_grad_(False);weight_sha=tensor_digest(model.state_dict());identity['tensor_sha256']=weight_sha
    event('strict_model_load_returned',identity)
    result=dict(mode=mode,pid=os.getpid(),identity=identity,model_loads=1,optimizer_updates=0,
                environment={k:md.version(k) for k in ('torch','torchvision','lerobot','numpy')},arms={})
    for arm in ARMS:
        serving=Serving(model,arm,identity,case['action_stats'],event_sink=event)
        if mode=='A': serving.reset(case['input_episode'],8);start=0
        else:
            saved=torch.load(output/(arm+'_step2.pt'),map_location='cpu',weights_only=False)
            if saved['pid']==os.getpid(): raise ValueError('Fresh process required')
            serving.restore(saved['serving'],'cuda');restore_rng(saved['rng']);start=2
        elapsed=[]
        for t in range(start,8):
            obs={key:torch.from_numpy(inputs[key][t:t+1]).to('cuda') for key in OBS_KEYS}
            began=time.perf_counter();serving.step(obs);elapsed.append(time.perf_counter()-began)
            if mode=='A' and t==1:
                target=output/(arm+'_step2.pt');temp=target.with_suffix('.partial')
                if target.exists() or temp.exists(): raise FileExistsError('Do not overwrite serving checkpoint')
                torch.save(dict(pid=os.getpid(),serving=serving.state(),rng=rng_state()),temp)
                with temp.open('rb') as stream: os.fsync(stream.fileno())
                temp.rename(target)
        row=dict(trace=serving.trace,predictions=serving.predictions,query_count=serving.query_count,
                 step_elapsed_s=elapsed,checkpoint_sha256=sha(output/(arm+'_step2.pt')))
        result['arms'][arm]=row;serving.close()
    if tensor_digest(model.state_dict())!=weight_sha: raise ValueError('Inference changed model state')
    if mode=='B':
        expected=read(output/'A_RESULT.json')
        if expected['identity']!=identity: raise ValueError('Model/environment changed across process')
        comparisons={arm: expected['arms'][arm]['trace'][2:]==result['arms'][arm]['trace'] for arm in ARMS}
        result['exact_replay']=comparisons
        write(output/'B_RESULT.json',result)
        if not all(comparisons.values()): raise ValueError('Actual served sequence replay differs')
        write(output/'FINAL.json',dict(status='REAL_SERVING_MINIMUM_LOOP_PASS_PENDING_PROVIDER_SAVE_RELEASE',
            exact_replay=comparisons,model_loads=2,optimizer_updates=0,formal_models=0,native_episodes=0,
            identity=identity))
    else: write(output/'A_RESULT.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','A','B']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--spec',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.mode=='preflight':
        case,values=preflight(a.root,read(a.spec) if a.spec else None)
        print(json.dumps(dict(status='ACTUAL_PACKAGE_INPUT_INITIALIZATION_PASS',scope=case['scope'],
            shapes={k:list(v.shape) for k,v in values.items()},model_loads=0,optimizer_updates=0)))
    else: run(a.root,a.spec,a.output,a.mode)
