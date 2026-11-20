"""Bounded two-process, three-update ACT qualification; no formal training."""
import argparse
from pathlib import Path
import os
import time
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha, digest
from research.pusht_formal_act_20261024.portable_unit.state import fingerprint
from .segment_backend import Backend

SCOPE = 'B1_REMAINING_KAGGLE_CROSS_PROCESS_QUAL001'
FIELDS = ('model','optimizer','sampler','rng','stats','recipe','precision','scheduler','scaler','step','sampled_windows')


def owner():
    return dict(pid=os.getpid(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def fingerprints(path):
    import torch
    value=torch.load(path,map_location='cpu',weights_only=False)
    return {key:fingerprint(value[key]) for key in FIELDS}


def run(dataset, output, *, phase, first=None, record_sha=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();me=owner()
    info=dict(scope=SCOPE,phase=phase,owner=me,construction_attempts=0,update_attempts=0,
              update_returns=0,formal_updates=0,native_calls=0)
    atomic(output/'INTENT.json',info)
    try:
        previous=None
        if phase=='restored':
            first=Path(first)
            if sha(first/'STAGE1.json')!=record_sha:raise ValueError('Original stage1 identity differs')
            previous=read(first/'STAGE1.json')
            if previous['scope']!=SCOPE or previous['owner']==me or previous['actual_updates']!=2:
                raise ValueError('Distinct original process required')
            if sha(first/'split.pt')!=previous['split']['sha256']:
                raise ValueError('Original split bytes differ')
        elif phase!='continuous':raise ValueError('Unknown qualification phase')
        info['construction_attempts']=1;atomic(output/'CONSTRUCTION_STARTED.json',info)
        b=Backend(dataset,dict(id='qualification',dose=30,seed=886102),digest(SCOPE),qualification=True)
        atomic(output/'RUNTIME.json',b.platform)
        if previous is not None:
            if b.platform!=previous['runtime']:raise ValueError('Qualification runtime differs')
            if b.restore(first/'split.pt',previous['split']['sha256'])!=1:
                raise ValueError('Exact split step1 required')
        calls=2 if phase=='continuous' else 1
        for n in range(calls):
            if (output/'STOP').exists():raise RuntimeError('Scoped qualification STOP')
            info['update_attempts']+=1
            atomic(output/f'UPDATE_{n+1}_STARTED.json',info)
            metrics=b.update();info['update_returns']+=1
            atomic(output/f'UPDATE_{n+1}_RESULT.json',metrics)
            if phase=='continuous' and n==0:
                split=b.save(output/'split.pt',time.monotonic()-started)
        final=b.save(output/'step2.pt',b.prior_elapsed+time.monotonic()-started)
        actual=fingerprints(output/'step2.pt')
        deterministic_metrics={k:v for k,v in metrics.items() if k!='elapsed_s'}
        if previous is None:
            result=dict(scope=SCOPE,status='AWAITING_FRESH_PROCESS',owner=me,actual_updates=2,
                split=split,final=final,fingerprints=actual,second_metrics=deterministic_metrics,runtime=b.platform)
            atomic(output/'STAGE1.json',result)
        else:
            if actual!=previous['fingerprints'] or deterministic_metrics!=previous['second_metrics']:
                raise ValueError('Independent process next update differs')
            result=dict(scope=SCOPE,status='GPU_CROSS_PROCESS_PASS_NOT_PROVIDER_OR_CROSS_KERNEL_PASS',
                first_process=previous['owner'],restored_process=me,actual_optimizer_updates=3,
                formal_optimizer_updates=0,native_calls=0,fingerprints=actual,metrics_identical=True,
                provider_persistence_verified=False,cross_kernel_verified=False,
                runtime=b.platform,final=final,stage1_sha256=record_sha)
            atomic(output/'QUALIFICATION.json',result)
        info['status']='PHASE_COMPLETE'
    except BaseException as error:
        info.update(status='FAILED_NO_AUTOMATIC_REPLAY',error_type=type(error).__name__)
        raise
    finally:
        info['elapsed_seconds']=time.monotonic()-started
        atomic(output/'TERMINAL.json',info)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True)
    p.add_argument('--phase',choices=('continuous','restored'),required=True)
    p.add_argument('--first');p.add_argument('--record-sha');a=p.parse_args()
    run(a.dataset,a.output,phase=a.phase,first=a.first,record_sha=a.record_sha)
