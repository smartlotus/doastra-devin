"""Reuse ACT's actual four-microbatch update and complete local state helpers."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import sys
import time

from research.pusht_act_pool_20261021.portable_unit.manifest import sha,digest,verify
from research.pusht_act_pool_20261021.portable_unit.dataset_adapter import Dataset


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as out:
        json.dump(value,out,indent=2,allow_nan=False);out.write('\n');out.flush();os.fsync(out.fileno())


class FixedMicroBatches:
    def __init__(self,case):self.case_id=case['case_id'];self.anchors=list(case['anchors']);self.calls=0
    def draw(self,count):
        if count!=4 or self.calls>=12:raise ValueError('Exactly4 microbatches/update and3 logical updates')
        offset=(self.calls%4)*4;self.calls+=1
        return [(0,x) for x in self.anchors[offset:offset+4]]
    def state(self):return dict(case_id=self.case_id,anchors=list(self.anchors),micro_calls=self.calls)
    def restore(self,value):
        if (value['case_id']!=self.case_id or value['anchors']!=self.anchors
                or type(value['micro_calls']) is not int or not 0<=value['micro_calls']<=12):
            raise ValueError('Fixed microbatch case/cursor differs')
        self.calls=value['micro_calls']


def batch_digest(batch):
    h=hashlib.sha256()
    for key,a in sorted(batch.items()):
        if hasattr(a,'detach'):a=a.detach().cpu().numpy()
        h.update(key.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def inputs(root):
    root=Path(root).resolve();case=read(root/'CASE.json')
    if case['case_id']!=digest({k:v for k,v in case.items() if k!='case_id'}):raise ValueError('Case content drift')
    if case['scope']!='ENGINEERING_MICROBATCH4_ACCUM4_NOT_FORMAL_24_96':raise ValueError('Wrong experiment scope')
    for row in case['assets']:
        p=(root/row['path']).resolve();p.relative_to(root)
        if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError('Pinned asset differs: '+row['path'])
    manifest=verify(root/'data');episode=manifest['episodes'][0]
    if len(manifest['episodes'])!=1 or episode['root']!=2036103000 or not episode['label_qualified']:
        raise ValueError('Existing qualified engineering root required')
    if len(case['anchors'])!=16 or len(set(case['anchors']))!=16 or any(not 0<=t<episode['steps'] for t in case['anchors']):
        raise ValueError('Fixed16 executed anchors required')
    cfg=read(root/'model_assets/config.json')
    if cfg['type']!='act' or cfg['input_features']['observation.state']['shape']!=[5] or cfg['output_features']['action']['shape']!=[2]:
        raise ValueError('Actual ACT configuration/input dimensions differ')
    ds=Dataset(root/'data',manifest,[episode['id']]);sampler=FixedMicroBatches(case)
    batch=ds.batch_numpy([(0,x) for x in case['anchors'][:4]])
    return case,ds,sampler,dict(status='ACTUAL_INPUT_CONFIG_READY_CUDA_MODEL_BOUNDARY',
        case_id=case['case_id'],root=episode['root'],shapes={k:list(v.shape) for k,v in batch.items()},
        first_microbatch_sha256=batch_digest(batch),optimizer_updates=0)


class CaptureDataset:
    def __init__(self,inner):self.inner=inner;self.draws=[]
    def batch(self,indices,device):
        value=self.inner.batch(indices,device);self.draws.append(dict(indices=[[int(ep),int(t)] for ep,t in indices],sha256=batch_digest(value)))
        return value


def parameter_snapshot(model):
    from research.pusht_act_pool_20261021.portable_unit.vendor_act import tensor_digest
    parameters={n:dict(requires_grad=p.requires_grad,sha256=tensor_digest({n:p})) for n,p in model.named_parameters()}
    buffers={}
    for name,module in model.named_modules():
        if type(module).__name__=='FrozenBatchNorm2d':
            for key,value in module.named_buffers(recurse=False):buffers[name+'.'+key]=tensor_digest({key:value})
    return dict(parameters=parameters,frozen_batchnorm_buffers=buffers)


def parameter_changes(before,after):
    changed=[n for n,v in before['parameters'].items() if v['sha256']!=after['parameters'][n]['sha256']]
    frozen=[n for n in changed if not before['parameters'][n]['requires_grad']]
    bad_buffers=[n for n,v in before['frozen_batchnorm_buffers'].items() if v!=after['frozen_batchnorm_buffers'][n]]
    result=dict(trainable_tensors=sum(x['requires_grad'] for x in before['parameters'].values()),
        frozen_parameter_tensors=sum(not x['requires_grad'] for x in before['parameters'].values()),
        changed_trainable=[n for n in changed if before['parameters'][n]['requires_grad']],
        changed_frozen=frozen,changed_fixed_buffers=bad_buffers)
    return result


def run(root,run_dir,mode):
    case,ds,sampler,proof=inputs(root);root=Path(root).resolve();run_dir=Path(run_dir).resolve();run_dir.mkdir(exist_ok=True)
    save_json(run_dir/(mode+'_INPUT.json'),proof)
    if mode=='B' and (not (run_dir/'A_RESULT.json').is_file() or not (run_dir/'local_step2.pt').is_file()):
        raise FileNotFoundError('Exact completed first-process result and step2 checkpoint required before model load')
    runtime_id=os.environ.get('PUSHT_MIN_RUNTIME_ID')
    if not runtime_id or len(runtime_id)!=64:raise ValueError('Actual runtime contract identity required before model load')
    import torch
    import importlib.metadata as md
    from research.pusht_act_pool_20261021.portable_unit import vendor_act as act,state
    if not torch.cuda.is_available():raise RuntimeError('Actual hosted CUDA required after real inputs/config boundary')
    platform=dict(torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),
                  capability=list(torch.cuda.get_device_capability(0)),
                  versions={k:md.version(k) for k in ('torch','torchvision','lerobot','numpy','pillow','safetensors')})
    model=act.make_model(7101,root/'model_assets/config.json',root/'model_assets/resnet18-f37072fd.pth')
    opt,sched=act.optimizer_and_scheduler(model,updates=5000)
    identity=digest(dict(case_id=case['case_id'],platform=platform,precision='fp32',scope=case['scope'],runtime_contract=runtime_id))
    census={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in model.state_dict().items()}
    save_json(run_dir/(mode+'_CENSUS.json'),dict(keys=census,key_count=len(census),
                                               checkpoint_strict_loading=True))
    start=time.monotonic();physical=0;metrics=[];audits=[];ds=CaptureDataset(ds)
    counters=dict(training_forward_entered=0,optimizer_step_returned=0)
    def event(kind):
        counters[kind]+=1
        with (run_dir/(mode+'_CALLS.jsonl')).open('a') as stream:
            stream.write(json.dumps(dict(pid=os.getpid(),event=kind,count=counters[kind],utc=time.time()))+'\n')
            stream.flush();os.fsync(stream.fileno())
    def forward_hook(*args):
        if counters['training_forward_entered'] >= (12 if mode=='A' else 4):raise ValueError('Registered training-forward scope exhausted')
        event('training_forward_entered')
    model.register_forward_pre_hook(forward_hook)
    opt.register_step_post_hook(lambda *args:event('optimizer_step_returned'))
    if mode=='B':
        record=read(run_dir/'A_RESULT.json')
        parent_boot=os.environ.get('PUSHT_PARENT_BOOT_ID')
        current_boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        if not parent_boot or parent_boot==current_boot:raise ValueError('Genuinely new VM boot required')
        value=torch.load(run_dir/'local_step2.pt',map_location='cpu',weights_only=False)
        step=state.restore(value,model,opt,sched,sampler,identity,platform)
        if step!=2 or sampler.calls!=8:raise ValueError('Restore exact second optimizer boundary')
        del value
    else:step=0
    while step<3:
        ds.draws=[];before=parameter_snapshot(model)
        measurement=act.update(model,opt,sched,ds,sampler);physical+=1;step+=1
        audit=parameter_changes(before,parameter_snapshot(model));audits.append(audit);metrics.append(measurement)
        save_json(run_dir/(mode+'_STEP_'+str(step)+'.json'),dict(step=step,actual_optimizer_updates_this_process=physical,
            actual_training_forward_this_process=physical*4,metrics=measurement,parameter_audit=audit,inputs=ds.draws))
        if (not audit['changed_trainable'] or audit['changed_frozen'] or audit['changed_fixed_buffers']
                or counters['training_forward_entered']!=physical*4 or counters['optimizer_step_returned']!=physical):
            raise ValueError('Recorded parameter/frozen/call-count qualification failed')
        if mode=='A' and step==2:
            state.save(run_dir/'local_step2.pt',state.payload(step,model,opt,sched,sampler,identity,time.monotonic()-start,platform))
    value=state.payload(3,model,opt,sched,sampler,identity,0.,platform)
    fingerprints={k:state.fingerprint(value[k]) for k in ('model','optimizer','scheduler','sampler','rng')}
    result=dict(status='REFERENCE_COMPLETE' if mode=='A' else 'REPLAY_COMPLETE',pid=os.getpid(),identity=identity,
        step=3,physical_optimizer_updates=physical,training_forward=physical*4,fingerprints=fingerprints,
        third_step_inputs=ds.draws,third_step_metrics={k:v for k,v in metrics[-1].items() if k!='elapsed_s'},
        local_checkpoint='local_step2.pt',formal_updates=0,scope=case['scope'])
    result['actual_call_counters']=counters
    if mode=='B':
        expected=read(run_dir/'A_RESULT.json');comparisons={k:expected['fingerprints'][k]==fingerprints[k] for k in fingerprints}
        result.update(comparisons=comparisons,next_inputs_equal=expected['third_step_inputs']==ds.draws,
                      metrics_equal=expected['third_step_metrics']==result['third_step_metrics'])
        save_json(run_dir/'B_RESULT.json',result)
        if not all(comparisons.values()) or not result['next_inputs_equal'] or not result['metrics_equal']:
            raise ValueError('Same-VM third-step full-state replay differs; no tolerance relaxation')
        state.save(run_dir/'replayed_step3.pt',value)
        save_json(run_dir/'FINAL.json',dict(status='MINIMAL_TRAINING_LOOP_LOCAL_PASS_PENDING_PERSISTENCE_RELEASE',
            actual_optimizer_updates=expected['physical_optimizer_updates']+physical,
            training_forward=expected['training_forward']+physical*4,formal_updates=0,comparisons=comparisons,
            next_inputs_equal=True,metrics_equal=True,model_loads=2))
    else:save_json(run_dir/'A_RESULT.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','A','B']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--run',type=Path);a=p.parse_args()
    if a.mode=='preflight':print(json.dumps(inputs(a.root)[3]))
    else:run(a.root,a.run,a.mode)
