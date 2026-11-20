"""Linux exit/delivery wrapper for the unchanged ACT/MX finite cloud adapter."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream);stream.flush();os.fsync(stream.fileno())


def main(base):
    cfg=read(base/'CLOUD_CONFIG.json');case=read(base/'CASE.json');work=Path(cfg['work'])
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    with (base/'cloud_stdout.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-B',str(base/'cloud_case.py'),str(base/'CLOUD_CONFIG.json')],
            cwd=base,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:ticks=int(Path('/proc/'+str(child.pid)+'/stat').read_text().rsplit(')',1)[1].split()[19])
        except FileNotFoundError:ticks='UNKNOWN_EARLY_EXIT'
        owner=dict(pid=child.pid,start_ticks=ticks,boot_id=boot)
        write(base/'HOST_OWNER.json',dict(owner=owner,notebook_uuid=cfg['notebook_uuid'],endpoint=cfg['endpoint'],case_id=case['case_id']))
        code=child.wait();log.flush();os.fsync(log.fileno())
    ended=dict(child=owner,exit_code=code,stdout_closed=True,epoch=time.time())
    write(base/'HOST_JOB_EXIT.json',ended)
    result=read(work/'FINAL.json') if (work/'FINAL.json').is_file() else dict(status='NO_FINAL_CLOUD_RECEIPT',child_pass=False)
    local=read(work/'LOCAL_RESULT.json') if (work/'LOCAL_RESULT.json').is_file() else dict(actual_counters='UNKNOWN_NO_RECEIPT')
    final=dict(notebook_uuid=cfg['notebook_uuid'],endpoint=cfg['endpoint'],owner_thread=cfg['owner_thread'],
        case_id=case['case_id'],case_sha256=cfg['case_sha256'],remote_boot_id=boot,child_exit=ended,
        cloud_result=result,local_result=local,epoch=time.time())
    write(base/'HOST_FINAL.json',final)
    try:
        import hashlib
        spec=importlib.util.spec_from_file_location('finite_delivery_transport',cfg['transport_path'])
        tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
        store=tr.Store(tr.DriveAPI(tr.ShortAuth(cfg['access_path'])),private=base/'private/delivery')
        line=case['namespace_request'];store.bind_namespace(read(cfg['namespace']),line)
        checksum=hashlib.sha256((base/'HOST_FINAL.json').read_bytes()).hexdigest()
        receipt=store.put(base/'HOST_FINAL.json',line,'win-'+cfg['notebook_uuid'][:8]+'-host-final',checksum,128*1024)
        write(base/'HOST_FINAL_PROVIDER.json',receipt)
    except Exception as exc:write(base/'HOST_DELIVERY_ERROR.json',dict(error_type=type(exc).__name__,real_exit_retained=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();main(a.base)
