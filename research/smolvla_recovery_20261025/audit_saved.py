"""CPU-only capsule/committed-prefix consistency audit, not a model restore."""
import hashlib
import json
from pathlib import Path
from .restore_saved import ROOT,sha

def audit(root,capsule,metadata):
    import torch
    if sha(capsule)!='a0391c3a07c05fdfabf12c216b5063a5806c288a598c190cb77c4efda03891f1':
        raise ValueError('Original capsule required')
    payload=torch.load(capsule,map_location='cpu',weights_only=False,mmap=True)
    read=lambda p:json.loads(p.read_bytes())
    budget=read(root/'BUDGET.json');saved=payload['budget']
    if (budget['status'],budget['phase'],budget['step'],budget['pending'],budget['session_open'])!=('PAUSED','base',0,None,False):
        raise ValueError('Original clean pause required')
    if payload['contract_digest']!=budget['contract_digest'] or payload['step']!=0 or saved['used']!=budget['used']:
        raise ValueError('Capsule/budget identity or counters differ')
    if any(budget['spent_s'][k]<v for k,v in saved['spent_s'].items()):raise ValueError('Lost elapsed budget')
    used=budget['used']
    if (used['optimizer_updates'],used['validation_forwards'],used['episodes_committed'],used['controls'])!=(0,63,7,7000):
        raise ValueError('Original prefix differs')
    bound=payload['portable_context']
    for key,name in [('source_manifest','SOURCE_MANIFEST.json'),('input_manifest','INPUT_MANIFEST.json'),('environment','ENVIRONMENT.json')]:
        if bound[key]!=read(metadata/name):raise ValueError('Portable identity differs: '+key)
    context=bound['context'];processors=root/'processors'
    actual={p.name:sha(p) for p in processors.iterdir() if p.is_file()}
    if actual!=context['processor_files']:raise ValueError('Processor closure differs')
    if any(hashlib.sha256(raw).hexdigest()!=actual[name] for name,raw in context['processor_bytes'].items()):
        raise ValueError('Embedded processor bytes differ')
    sampler=payload['sampler']
    if sampler['cursor']!=0 or sampler['indices']!=context['batch_plan']['indices']:raise ValueError('Sampler differs')
    inventory=payload['trainable_parameter_order'];tensors=payload['trainable']
    if [r['name'] for r in inventory]!=list(tensors):raise ValueError('Trainable ordering differs')
    for row in inventory:
        tensor=tensors[row['name']]
        if list(tensor.shape)!=row['shape'] or str(tensor.dtype)!=row['dtype'] or not torch.isfinite(tensor).all():
            raise ValueError('Invalid trainable tensor')
    if payload['optimizer'] is None or payload['scheduler'] is None or set(payload['rng'])!={'python','numpy','torch','cuda'}:
        raise ValueError('Incomplete full state')
    if len(read(root/'VALIDATION_0.json')['rows'])!=63:raise ValueError('Validation prefix differs')
    completed=sorted(int(p.stem) for p in (root/'evaluation/0').glob('*.json'))
    if completed!=list(range(18103000,18103007)):raise ValueError('Completed roots differ')
    if any(not (root/'initial_states'/f'{seed}.npy').is_file() for seed in completed):raise ValueError('Initial state missing')
    return {'status':'CPU_CAPSULE_AND_PREFIX_CONSISTENT_NOT_GPU_RESTORE','trainable_tensors':len(tensors),
        'trainable_elements':sum(t.numel() for t in tensors.values()),'sampler_cursor':sampler['cursor'],
        'completed_roots':completed,'remaining_base_roots':list(range(18103007,18103012)),
        'saved_used':used,'final_budget_preserved':budget['spent_s'],
        'capsule_session_open':saved['session_open'],'final_session_open':budget['session_open'],
        'note':'Capsule predates final pause; original resume merges final spent_s. Never promote its RUNNING flag as current state.',
        'model_constructions':0,'native_calls':0,'optimizer_updates_added':0,'gpu_restore_verified':False}

def main():
    root=ROOT/'.runtime/smolvla_recovery_20261025/restored/runs/cloud'
    result=audit(root,root/'checkpoints/recovery_00001_step_0000.pt',ROOT/'reports/smolvla_partial_resume_20261023/metadata_read_001')
    path=ROOT/'reports/smolvla_recovery_20261025/CAPSULE_AUDIT.json'
    with path.open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result))

if __name__=='__main__':main()
