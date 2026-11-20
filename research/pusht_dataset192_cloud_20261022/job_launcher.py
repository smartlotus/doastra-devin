"""Closed actual CPU child identity and tiny provider-final delivery."""
from pathlib import Path
import argparse,os,subprocess,sys
from common import read,write,sha

def main(base):
    base=Path(base);cfg=read(base/'JOB_CONFIG.json')
    with (base/'job_stdout.log').open('xb') as log:
        p=subprocess.Popen([sys.executable,'-B',str(base/'cloud_job.py'),'--base',str(base)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        owner=dict(pid=p.pid,start_ticks=int(Path(f'/proc/{p.pid}/stat').read_text().rsplit(')',1)[1].split()[19]),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
        write(base/'JOB_STARTED.json',owner);code=p.wait();log.flush();os.fsync(log.fileno())
    ended=dict(child=owner,exit_code=code,stdout_closed=True);write(base/'JOB_EXIT.json',ended)
    if not (base/'FINAL.json').exists():write(base/'FINAL.json',dict(status='CPU_JOB_EXIT_WITHOUT_FINAL',**{k:cfg[k] for k in ('task_id','endpoint','notebook_uuid','source_packet_sha256','pool_contract_id','collection_contract_id')},remote_boot_id=owner['boot_id']))
    final=read(base/'FINAL.json');write(base/'FINAL_DELIVERY.json',dict(final=final,job_exit=ended))
    try:
        import drive_transport as tr
        store=tr.Store(tr.DriveAPI(tr.ShortAuth(base/'private/access.json')),private=base/'private/final_store');store.bind_namespace(read(base/'NAMESPACE.json'),'mainline')
        ref=store.put(base/'FINAL_DELIVERY.json','mainline','data192-'+cfg['notebook_uuid'][:8]+'-final',sha(base/'FINAL_DELIVERY.json'),256*1024)
        write(base/'FINAL_DELIVERY_RECEIPT.json',ref)
    except Exception as exc:write(base/'FINAL_DELIVERY_ERROR.json',dict(error_type=type(exc).__name__))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);a=p.parse_args();main(a.base)
