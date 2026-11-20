"""Cell-safe launch of one uploaded standalone preparation worker."""
from pathlib import Path
import hashlib
import json
import os
import signal
import subprocess
import sys
import time

base=Path('/content/doastra_can_c1_prepare_v1/dependency_revision')


def write(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2);f.flush();os.fsync(f.fileno())


def main():
    write(base/'FINISH_DISPATCH_RESERVED.json',dict(epoch=time.time(),log=str(base/'finish_worker.log'),contract=str(base/'FINISH_CONTRACT.json')))
    raw=(base/'FINISH_CONTRACT.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=os.environ.get('CAN_C1_CONTRACT_SHA256'):raise RuntimeError('External source-bound contract anchor differs')
    c=json.loads(raw)
    if c['status']!='FROZEN_C1_ENV_PREPARATION' or c['native_allowed'] is not False:raise RuntimeError('Not an environment-only scope')
    for name,h in c['uploaded_inputs'].items():
        if hashlib.sha256((base/name).read_bytes()).hexdigest()!=h:raise RuntimeError('Uploaded source/input drift')
    child=None
    try:
        with (base/'finish_worker.log').open('xb') as log:
            child=subprocess.Popen([sys.executable,'-B',str(base/'finish_environment.py')],cwd=base,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        ticks=int(Path('/proc/'+str(child.pid)+'/stat').read_text().rsplit(') ',1)[1].split()[19])
        write(base/'FINISH_DISPATCH.json',dict(status='PREPARATION_WORKER_CREATED_NOT_COMPLETION',pid=child.pid,proc_start_ticks=ticks,epoch=time.time(),contract_sha256=hashlib.sha256(raw).hexdigest(),log=str(base/'finish_worker.log')))
        print(json.dumps(dict(status='PREPARATION_WORKER_CREATED_NOT_COMPLETION',pid=child.pid,proc_start_ticks=ticks)),flush=True)
    except BaseException:
        if child is not None and child.poll() is None:
            if os.getpgid(child.pid)==child.pid:os.killpg(child.pid,signal.SIGKILL)
            else:child.kill()
            child.wait(timeout=5)
        raise


if __name__=='__main__':main()
