"""Explicit local precompute or controlled actual formal run. No provisioning."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from .admission import native_precompute,read,validate


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('precompute','run','worker'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--binding',type=Path)
    p.add_argument('--contract',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();root=a.root.resolve()
    if a.mode=='precompute':
        if a.output is None: p.error('--output required; existing output refused')
        if a.binding is None:
            result=native_precompute(root)  # explains original ABI incompatibility
        else:
            if a.contract is None: p.error('--contract required with formal --binding')
            boundary,qb=validate(root,read(a.binding),a.contract)
            result=dict(status='AMD_FORMAL_BOUND_NOT_EXECUTED',qualification_run=read(a.binding)['qualification_run'],
                        hard_worker_deadline=boundary.deadline(),native_calls=0,model_calls=0)
        with a.output.open('x',encoding='utf8') as f: json.dump(result,f,indent=2)
        return 0 if result['status'] in ('NATIVE_PRECOMPUTE_COMPATIBLE_NOT_QUALIFIED','AMD_FORMAL_BOUND_NOT_EXECUTED') else 1
    if a.binding is None or a.contract is None: p.error('--binding and --contract required')
    if sys.platform!='linux': raise RuntimeError('Linux-only actual execution')
    if a.mode=='worker':
        from .adapter import execute
        result=execute(root,a.binding.resolve(),a.contract.resolve())
        print(json.dumps(result));return 0
    boundary,_=validate(root,read(a.binding),a.contract)
    # A unique control marker prevents accidental repeat of any admitted attempt.
    control=root/'AMD_FORMAL_CONTROL';control.mkdir(exist_ok=False)
    argv=[sys.executable,'-B','-m','research.pi0_modelscope_formal_20261028','worker',
          '--root',str(root),'--binding',str(a.binding.resolve()),'--contract',str(a.contract.resolve())]
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
    started=time.time();timeout=False
    with (control/'stdout.log').open('x') as out,(control/'stderr.log').open('x') as err:
        process=subprocess.Popen(argv,env=env,stdout=out,stderr=err,start_new_session=True)
        try: process.wait(timeout=max(.001,boundary.deadline()-time.time()))
        except subprocess.TimeoutExpired:
            timeout=True;os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=15)
    with (control/'RESULT.json').open('x') as f:
        json.dump(dict(returncode=process.returncode,timeout=timeout,elapsed_seconds=time.time()-started,
            actual_science='READ_ORIGINAL_PHASE_PROVIDER_PROOFS',release='NOT_PERFORMED'),f,indent=2)
    return 1 if timeout or process.returncode else 0


if __name__=='__main__': sys.exit(main())
