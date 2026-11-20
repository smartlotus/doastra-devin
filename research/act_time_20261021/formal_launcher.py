"""Exact child exit wrapper used by the original host lifecycle."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,allow_nan=False);f.flush();os.fsync(f.fileno())

def main(base):
    cfg=json.loads((base/'BOOT_CONFIG.json').read_text())
    identity={k:cfg[k] for k in ('task_id','owner_thread','endpoint','notebook_uuid','contract_sha256')}
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    with (base/'bootstrap-stdout.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-B',str(base/'bootstrap.py'),'--config',str(base/'BOOT_CONFIG.json')],
                               cwd=base,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:ticks=int(Path('/proc/'+str(child.pid)+'/stat').read_text().rsplit(')',1)[1].split()[19])
        except FileNotFoundError:ticks='UNKNOWN_EARLY_EXIT'
        owner=dict(pid=child.pid,start_ticks=ticks,boot_id=boot)
        write(base/'HOST_OWNER.json',dict(identity,child=owner))
        code=child.wait();log.flush();os.fsync(log.fileno())
    exit_receipt=dict(identity,child=owner,exit_code=code,stdout_closed=True,epoch=time.time())
    write(base/'HOST_JOB_EXIT.json',exit_receipt)
    final=json.loads((base/'CLOUD_FINAL.json').read_text()) if (base/'CLOUD_FINAL.json').exists() else dict(status='UNKNOWN_NO_CLOUD_FINAL')
    write(base/'HOST_FINAL.json',dict(final,**identity,child_exit=exit_receipt))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True)
    main(Path(p.parse_args().base))
