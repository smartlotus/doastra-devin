"""Retain the original bootstrap/exec handle through preparation and evaluation."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
from research.pusht_formal_eval_20261024.ledger import read,durable_new
from research.pusht_formal_eval_20261024.process import identity
from .cloud_job import CONTEXT_KEYS


def run(base,argv=None):
    base=Path(base).resolve();job=read(base/'JOB_CONFIG.json');context={k:job[k] for k in CONTEXT_KEYS}
    durable_new(base/'OUTER_INTENT.json',dict(context=context,owner=identity(os.getpid())))
    if (base/'STOP').exists():
        durable_new(base/'OUTER_NOT_DISPATCHED.json',dict(context=context,status='STOP_BEFORE_CHILD',child_created=False))
        raise RuntimeError('STOP before bootstrap dispatch')
    argv=argv or [sys.executable,'-B','-m','research.act_eval_suffix_20261024.bootstrap',
        '--base',str(base),'--plan',str(base/'BOOTSTRAP_PLAN.json')]
    try:
        log=(base/'bootstrap_stdout.log').open('xb')
        try:child=subprocess.Popen(argv,cwd=base,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        except BaseException:
            log.close();raise
    except BaseException as error:
        durable_new(base/'OUTER_NOT_DISPATCHED.json',dict(context=context,status='CHILD_CREATION_FAILED',
            child_created=False,error_type=type(error).__name__))
        raise
    with log:
        owner={'pid':child.pid}
        try:
            owner=identity(child.pid);durable_new(base/'OUTER_CHILD.json',dict(context=context,child=owner,process_group=child.pid))
            child.wait()
        except BaseException:
            (base/'STOP').touch(exist_ok=True)
            try:child.wait(timeout=300)
            except subprocess.TimeoutExpired:pass
            raise
        finally:
            if child.poll() is not None:
                log.flush();os.fsync(log.fileno());log.close()
                durable_new(base/'OUTER_EXIT.json',dict(context=context,child=owner,
                    exit_code=child.returncode,stdout_closed=True))
    return child.returncode


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',required=True)
    raise SystemExit(run(parser.parse_args().base))
