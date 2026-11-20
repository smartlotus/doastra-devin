"""Bounded prospective inference only; no allocator, training or native engine."""
from pathlib import Path
import argparse
import os
from research.b1_cloud_eval_20261021.adapter import read,sha,FreshStudent
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic
from .offline import diagnose,inputs

SCOPE_SHA='f0ef506cb9e389dbea251209cbef81af4af8cea75185ad16b0b22c2bc14284ec'


def run(root,destination,boundary):
    root=Path(root).resolve();destination=Path(destination).resolve()
    if sha(root/'SCOPE.json')!=SCOPE_SHA:raise ValueError('Original frozen16 query scope required')
    scope=read(root/'SCOPE.json')
    if destination.exists():raise FileExistsError('No replay of an opened diagnostic')
    if sha(root/'environment_source.py')!=scope['environment_source_sha256']:
        raise ValueError('Original environment source differs')
    inputs(root/'teacher',root/'teacher/OFFLINE_TEACHER_PREFIX_CONTRACT.json')
    # A separate intent survives model-construction failure and prevents retry.
    intent=destination.with_name(destination.name+'.INTENT.json')
    atomic(intent,dict(scope_sha256=SCOPE_SHA,model_id=scope['allowed_model'],queries=16,
                       native_calls=0,optimizer_updates=0,automatic_replay=False))
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA_UNAVAILABLE_NO_CPU_FALLBACK')
    torch.manual_seed(scope['inference_seed']);torch.cuda.manual_seed_all(scope['inference_seed'])
    torch.set_num_threads(1)
    environment=dict(torch=torch.__version__,cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),platform=__import__('platform').platform(),
        scope_sha256=SCOPE_SHA,inference_seed=scope['inference_seed'])
    student=FreshStudent(root/'first_inference',scope['model'],root/'environment_source.py',device='cuda')
    result=diagnose(root/'teacher',root/'teacher/OFFLINE_TEACHER_PREFIX_CONTRACT.json',destination,student,
        model_sha256=scope['model']['model_sha256'],stats_sha256=scope['model']['shared_stats_sha256'],
        boundary=boundary,execution_environment=environment)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True)
    parser.add_argument('--output',required=True);args=parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    class LocalBoundary:
        def ensure(self):
            if (Path(args.output).parent/'STOP').exists():raise RuntimeError('Scoped STOP before next query')
    run(args.root,args.output,LocalBoundary())
