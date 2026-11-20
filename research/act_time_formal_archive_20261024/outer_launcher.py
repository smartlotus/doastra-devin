"""Keep one original process group for cold restore and scientific execution."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
from research.act_time_20261021.formal_contract import read
from research.act_time_20261021.formal_ledger import durable_new
from research.pusht_formal_eval_20261024.process import identity
from .bootstrap import validate_vm


def run(base):
    base=Path(base).resolve();execution=read(base/'EXECUTION.json');validate_vm(base,execution)
    durable_new(base/'OUTER_INTENT.json',dict(execution=execution,owner=identity(os.getpid())))
    if (base/'STOP').exists():
        durable_new(base/'OUTER_NOT_DISPATCHED.json',dict(execution=execution,status='STOP_BEFORE_CHILD',child_created=False))
        return 2
    with (base/'cloud_stdout.log').open('xb') as log:
        try:
            child=subprocess.Popen([sys.executable,'-B','-m','research.act_time_formal_archive_20261024.cloud_entry',
                '--base',str(base)],cwd=base,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        except BaseException as error:
            durable_new(base/'OUTER_NOT_DISPATCHED.json',dict(execution=execution,
                status='CHILD_CREATION_FAILED',child_created=False,error_type=type(error).__name__))
            raise
        owner={'pid':child.pid}
        try:
            owner=identity(child.pid)
            durable_new(base/'OUTER_CHILD.json',dict(execution=execution,child=owner,process_group=child.pid))
            child.wait()
        except BaseException:
            (base/'STOP').touch(exist_ok=True)
            try:child.wait(timeout=300)
            except subprocess.TimeoutExpired:pass
            raise
        finally:
            if child.poll() is not None:
                log.flush();os.fsync(log.fileno());log.close()
                durable_new(base/'OUTER_EXIT.json',dict(execution=execution,child=owner,
                    exit_code=child.returncode,stdout_closed=True))
    return child.returncode


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',required=True)
    raise SystemExit(run(parser.parse_args().base))
