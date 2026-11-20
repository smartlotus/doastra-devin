"""Fresh diagnostic VM: restore once, run sequential conditions, sync and exit."""
from pathlib import Path
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
import traceback
from extensions.can_r2.min_path_drive_v2 import PublicDrive
from extensions.can_r2.min_path_artifacts import archive_files,compact_final_evidence


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def write(p,value):
    with p.open('x') as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())


def ticks(pid):return int((Path('/proc')/str(pid)/'stat').read_text().rsplit(') ',1)[1].split()[19])


def native_fits(contract,now):
    return now<contract['stop_new_native_epoch']


def main(base):
    base=Path(base);c=json.loads((base/'NATIVE_CONTRACT.json').read_text())
    if c.get('status')!='FROZEN_CAN_CURRENTSTACK_DEMO1_V1' or c.get('max_allocations',0)<1:raise ValueError('NOT_RESOURCE_AUTHORIZED:package0 cannot execute cloud/native')
    if sha(base/'NATIVE_CONTRACT.json')!=os.environ.get('CAN_NATIVE_CONTRACT_SHA256') or c['job']!='CAN_CURRENTSTACK_DEMO1_EPISODE_V1':raise ValueError('New exact contract required')
    for rel,h in c['source_files'].items():
        if sha(base/'source'/rel)!=h:raise ValueError('Diagnostic source differs')
    write(base/'SUPERVISOR_STARTED.json',dict(pid=os.getpid(),start_ticks=ticks(os.getpid()),epoch=time.time()))
    children=[]
    transfer=None
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONNOUSERSITE='1',PYTHONPATH=str(base/'source'),PIP_NO_CACHE_DIR='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',PYTHONHASHSEED=str(c['engineering_seed']%(2**32)))
    def run(args,label,deadline,extra=None):
        start=time.time();write(base/(label+'_RESERVED.json'),dict(epoch=start,deadline=deadline,args=args))
        with (base/(label+'.log')).open('xb') as log:
            child=subprocess.Popen(args,cwd=base,env=dict(env,**(extra or {})),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        children.append((label,child))
        identity=ticks(child.pid);timed_out=False;peak_rss=0;rss_guard=False;last_progress=start
        try:
            write(base/(label+'_OWNER.json'),dict(pid=child.pid,start_ticks=identity,epoch=time.time()))
            while child.poll() is None:
                try:
                    lines=(Path('/proc')/str(child.pid)/'status').read_text().splitlines()
                    peak_rss=max(peak_rss,next((int(x.split()[1])*1024 for x in lines if x.startswith('VmRSS:')),0))
                except FileNotFoundError:pass
                rss_guard=False
                markers=[base/(label+'.log'),base/'run/CURRENT_UNIT.json',base/'run/native_calls/calls.db',base/'run/native_calls/calls.db-wal']
                last_progress=max([last_progress]+[path.stat().st_mtime for path in markers if path.exists()])
                expired=time.time()>deadline or (label=='native' and time.time()-last_progress>c['technical_no_progress_seconds'])
                if expired or (base/'STOP').exists() or rss_guard:
                    timed_out=expired
                    if label=='native' and child.poll() is None:
                        os.killpg(child.pid,signal.SIGUSR1)
                        try:child.wait(timeout=1)
                        except subprocess.TimeoutExpired:pass
                    break
                time.sleep(.2)
        finally:
            if child.poll() is None:
                if ticks(child.pid)==identity and os.getpgid(child.pid)==child.pid:os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    if ticks(child.pid)==identity and os.getpgid(child.pid)==child.pid:os.killpg(child.pid,signal.SIGKILL)
                    child.wait(timeout=3)
        receipt=dict(stage=label,pid=child.pid,start_ticks=identity,start_epoch=start,end_epoch=time.time(),exit_code=child.returncode,timed_out=timed_out,rss_guard_triggered=rss_guard,peak_rss_bytes_observed=peak_rss)
        write(base/(label+'_EXIT.json'),receipt);return receipt
    def sync(name,files):
        if time.time()>c['sync_deadline_epoch']:raise TimeoutError('Original sync deadline')
        files=sorted(set(files));manifest={p.relative_to(base).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
        if name=='final':write(base/'FULL_MEMBER_INDEX.json',manifest)
        archive=base/(name+'.tar')
        archive_files(archive,files,base,manifest=manifest)
        h=sha(archive)
        write(base/(name+'_LOCAL_EVIDENCE.json'),dict(path=str(archive),bytes=archive.stat().st_size,sha256=h,epoch=time.time()))
        if transfer is None:raise RuntimeError('Public provider transport not initialized')
        receipt=transfer.put(archive,'can-currentstack-demo1-ep1-'+name,c['sync_deadline_epoch'])
        receipt['name']=name
        write(base/(name+'_DRIVE_RECEIPT.json'),receipt);return receipt
    conditions=[];outcome={}
    try:
        transfer=PublicDrive(base,c)
        ns=transfer.bind(c['restore_deadline_epoch'])
        probe=base/'storage_probe.bin';probe.write_bytes(b'Can C3 pure math factorial provider probe\n')
        pr=transfer.put(probe,'can-currentstack-demo1-ep1-probe',c['restore_deadline_epoch'])
        write(base/'STORAGE_PROBE.json',dict(status='CURRENT_VM_PROVIDER_STORAGE_PROBE_PASS',namespace=ns,receipt=pr))
        transfer=PublicDrive(base,c)
        source_receipt=transfer.put(base/'SOURCE_PACKAGE.tar.gz','can-currentstack-demo1-ep1-source',c['restore_deadline_epoch'])
        write(base/'SOURCE_DRIVE_RECEIPT.json',source_receipt)
        restored=run([sys.executable,'-B',str(base/'source/extensions/can_r2/currentstack_demo1_restore_v1.py'),str(base)],'restore',c['restore_deadline_epoch'])
        if restored['exit_code']!=0 or restored['timed_out']:raise RuntimeError('Environment restore did not complete')
        sync('environment_ready',[base/'ENVIRONMENT_RESTORED.json',base/'restore_EXIT.json',base/'STORAGE_PROBE.json',base/'NATIVE_CONTRACT.json'])
        if not native_fits(c,time.time()):raise TimeoutError('Actual credential/provider boundary prevents new native work')
        cache=base/'numba_cache';cache.mkdir(exist_ok=False)
        native=run([str(base/'runtime/bin/python'),'-B',str(base/'source/extensions/can_r2/currentstack_demo1_worker_v2.py'),str(base)],'native',c['stop_new_native_epoch'],extra=dict(LD_LIBRARY_PATH=str(base/'environment/system_prefix/usr/lib/x86_64-linux-gnu')+':'+os.environ.get('LD_LIBRARY_PATH',''),NUMBA_CACHE_DIR=str(cache)))
        path=base/'run/FINAL_RESULT.json'
        result=json.loads(path.read_text()) if path.exists() else None
        if result is not None:write(base/'NATIVE_RESULT.json',result)
        good=native['exit_code']==0 and not native['timed_out'] and not native['rss_guard_triggered'] and result is not None and result['status'] in ('CURRENTSTACK_DEMO1_ENGINEERING_EPISODE_QUALIFIED',) and not result.get('cleanup_errors')
        known_failure=native['exit_code']==0 and not native['timed_out'] and result is not None and result['status']=='CURRENTSTACK_DEMO1_COMPLETE_TASK_FAILURE'
        outcome=dict(status='CURRENTSTACK_DEMO1_ENGINEERING_EPISODE_QUALIFIED' if good else ('CURRENTSTACK_DEMO1_COMPLETE_TASK_FAILURE' if known_failure else 'CURRENTSTACK_DEMO1_CLOSED_FAILED_OR_UNKNOWN'),native_exit=native,native_result=result,action_alignment='UNQUALIFIED',student='NOT_MEASURED',full_C1='NOT_QUALIFIED_BY_THIS_PACKAGE',inference='One fixed current-stack demo1 execution; engineering episode only after original task success and full raw audit; independent source increment zero; not historical PH conversion or student qualification')
    except BaseException as exc:
        outcome=dict(status='DIAGNOSTIC_SUPERVISOR_ERROR_OR_UNKNOWN',conditions=conditions,error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),no_replay=True)
    unfinished=[dict(stage=name,pid=child.pid) for name,child in children if child.poll() is None]
    if unfinished:
        write(base/'SUPERVISOR_RESULT.json',dict(epoch=time.time(),outcome=outcome,unfinished_children=unfinished,no_safe_raw_snapshot=True))
        write(base/'OWNER_EXIT.json',dict(status='SUPERVISOR_EXIT_CHILD_TERMINATION_UNCONFIRMED',pid=os.getpid(),epoch=time.time(),no_more_native=False,final_sync=False,unfinished_children=unfinished))
        return
    write(base/'SUPERVISOR_RESULT.json',dict(epoch=time.time(),outcome=outcome))
    files=[p for p in base.glob('*') if p.is_file() and p.suffix in ['.json','.log']]
    for folder in ['run','locality']:
        if (base/folder).exists():files += [p for p in (base/folder).rglob('*') if p.is_file()]
    try:sync('final',files)
    except BaseException as exc:write(base/'FINAL_SYNC_FAILURE.json',dict(epoch=time.time(),error=str(exc),no_more_native=True))
    write(base/'PERSISTENCE_RESULT.json',dict(status='PROVIDER_FULL_READBACK_COMPLETE' if (base/'final_DRIVE_RECEIPT.json').exists() else 'PROVIDER_FINAL_COMMIT_FAILED',epoch=time.time(),mount_used=False))
    unfinished=[dict(stage=name,pid=child.pid) for name,child in children if child.poll() is None]
    write(base/'OWNER_EXIT.json',dict(status='SUPERVISOR_FINISHED' if not unfinished else 'SUPERVISOR_EXIT_CHILD_TERMINATION_UNCONFIRMED',pid=os.getpid(),epoch=time.time(),no_more_native=not unfinished,final_sync=(base/'final_DRIVE_RECEIPT.json').exists(),unfinished_children=unfinished))
    # Full raw evidence stays provider-confirmed. Only a compact diagnostic
    # archive is mirrored locally to avoid base64-loading giant model bytes.
    write(base/'small_final_LOCAL_EVIDENCE.json',compact_final_evidence(base))
    print(json.dumps(dict(status='SUPERVISOR_FINISHED',outcome=outcome['status'])),flush=True)


if __name__=='__main__':main(sys.argv[1])
