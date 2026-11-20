"""Single-dispatch child supervision; no process killing or restart inference."""
from pathlib import Path
import os
import subprocess
import time
from .ledger import durable_new


def identity(pid):
    if os.name=='nt':
        import psutil
        return dict(pid=pid,creation_epoch=psutil.Process(pid).create_time())
    return dict(pid=pid,start_ticks=int(Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')',1)[1].split()[19]),
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def dispatch(argv,cwd,env,base,output,*,interval=15,observe=None):
    base=Path(base);output=Path(output)
    if (base/'STOP').exists():raise RuntimeError('STOP before child dispatch')
    intent=base/'worker_process';intent.mkdir(exist_ok=False)
    durable_new(intent/'INTENT.json',dict(argv=list(map(str,argv)),epoch=time.time()))
    with (intent/'stdout.log').open('xb') as log:
        child=subprocess.Popen(argv,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
        owner={'pid':child.pid}
        def forward_stop():
            if (base/'STOP').exists():
                output.mkdir(parents=True,exist_ok=True);(output/'STOP').touch(exist_ok=True)
        try:
            owner=identity(child.pid);durable_new(intent/'OWNER.json',owner)
            while True:
                forward_stop()
                try:child.wait(timeout=interval);break
                except subprocess.TimeoutExpired:
                    if observe is not None:observe(owner)
        except BaseException:
            (base/'STOP').touch(exist_ok=True);forward_stop()
            try:child.wait(timeout=300)
            except subprocess.TimeoutExpired:pass
            raise
        finally:
            if child.poll() is not None:
                log.flush();os.fsync(log.fileno());log.close()
                durable_new(base/'WORKER_EXIT.json',dict(child=owner,exit_code=child.returncode,
                            stdout_closed=True,epoch=time.time()))
    return owner,child.returncode
