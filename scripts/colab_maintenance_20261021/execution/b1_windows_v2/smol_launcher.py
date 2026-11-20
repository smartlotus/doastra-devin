"""Linux exit wrapper for the unchanged Smol1024B CPU probe, no ML imports."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream);stream.flush();os.fsync(stream.fileno())


def main(base):
    base=Path(base);context=json.loads((base/'HOST_CONTEXT.json').read_text())
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    with (base/'probe_stdout.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-B',str(base/'cpu_probe.py')],cwd=base,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:ticks=int(Path('/proc/'+str(child.pid)+'/stat').read_text().rsplit(')',1)[1].split()[19])
        except FileNotFoundError:ticks='UNKNOWN_EARLY_EXIT'
        owner=dict(pid=child.pid,start_ticks=ticks,boot_id=boot)
        write(base/'HOST_OWNER.json',dict(owner=owner,**context));code=child.wait();log.flush();os.fsync(log.fileno())
    ended=dict(child=owner,exit_code=code,stdout_closed=True,epoch=time.time())
    write(base/'HOST_JOB_EXIT.json',ended)
    path=base/'FINAL.json';final=json.loads(path.read_text()) if path.is_file() else dict(status='UNKNOWN_NO_CPU_FINAL')
    write(base/'HOST_FINAL.json',dict(context,remote_boot_id=boot,child_exit=ended,probe_final=final,epoch=time.time()))


if __name__=='__main__':main(sys.argv[1])
