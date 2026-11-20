"""Record the original supervisor exit before returning bounded eval evidence."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
from research.pusht_formal_eval_20261024.ledger import read,durable_new
from research.pusht_formal_eval_20261024.process import identity
from .small_bundle import prepare
from .cloud_job import CONTEXT_KEYS


def main(base):
    base=Path(base).resolve();config=read(base/'JOB_CONFIG.json');context={k:config[k] for k in CONTEXT_KEYS}
    with (base/'LAUNCHER.claim').open('x') as stream:stream.write(str(os.getpid()))
    with (base/'job_stdout.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-B','-m','research.act_eval_suffix_20261024.cloud_job',
            '--base',str(base)],cwd=base,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        owner={'pid':child.pid}
        try:
            owner=identity(child.pid);durable_new(base/'JOB_STARTED.json',owner)
            child.wait()
        except BaseException:
            (base/'STOP').touch(exist_ok=True)
            try:child.wait(timeout=300)
            except subprocess.TimeoutExpired:pass
            raise
        finally:
            if child.poll() is not None:
                log.flush();os.fsync(log.fileno());log.close()
                durable_new(base/'JOB_EXIT.json',dict(child=owner,exit_code=child.returncode,stdout_closed=True))
    if not (base/'FINAL.json').exists():
        durable_new(base/'FINAL.json',dict(context=context,status='CLOUD_EXIT_WITHOUT_FINAL',launcher=owner,worker=None,counts=None))
    try:
        result=prepare(base,base/'return_packet',context)
        durable_new(base/'RETURN_READY.json',dict(context=context,status='CLOSED_SMALL_RETURN_READY',parts=len(result['parts'])))
    except Exception as error:
        durable_new(base/'RETURN_ERROR.json',dict(context=context,status='RETURN_PACKAGING_FAILED',error_type=type(error).__name__))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',required=True)
    main(parser.parse_args().base)
