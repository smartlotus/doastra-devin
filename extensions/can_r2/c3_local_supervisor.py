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
from extensions.can_r2.public_drive_adapter import PublicDrive


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def write(p,value):
    with p.open('x') as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())


def ticks(pid):return int((Path('/proc')/str(pid)/'stat').read_text().rsplit(') ',1)[1].split()[19])


def main(base):
    base=Path(base);c=json.loads((base/'NATIVE_CONTRACT.json').read_text())
    if sha(base/'NATIVE_CONTRACT.json')!=os.environ.get('CAN_NATIVE_CONTRACT_SHA256') or c['job']!='CAN_C3_RTLD_LOCAL_V1':raise ValueError('New exact contract required')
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
        identity=ticks(child.pid);timed_out=False;peak_rss=0;rss_guard=False
        try:
            write(base/(label+'_OWNER.json'),dict(pid=child.pid,start_ticks=identity,epoch=time.time()))
            while child.poll() is None:
                try:
                    lines=(Path('/proc')/str(child.pid)/'status').read_text().splitlines()
                    peak_rss=max(peak_rss,next((int(x.split()[1])*1024 for x in lines if x.startswith('VmRSS:')),0))
                except FileNotFoundError:pass
                rss_guard=label.startswith('condition_') and peak_rss>c['child_rss_soft_stop_bytes']
                expired=time.time()>deadline
                if expired or (base/'STOP').exists() or rss_guard:
                    timed_out=expired
                    if label.startswith('condition_') and child.poll() is None:
                        os.killpg(child.pid,signal.SIGUSR1)
                        try:child.wait(timeout=1)
                        except subprocess.TimeoutExpired:pass
                    break
                time.sleep(.2)
        finally:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    if ticks(child.pid)==identity and os.getpgid(child.pid)==child.pid:os.killpg(child.pid,signal.SIGKILL)
                    child.wait(timeout=3)
        receipt=dict(stage=label,pid=child.pid,start_ticks=identity,start_epoch=start,end_epoch=time.time(),exit_code=child.returncode,timed_out=timed_out,rss_guard_triggered=rss_guard,peak_rss_bytes_observed=peak_rss)
        write(base/(label+'_EXIT.json'),receipt);return receipt
    def sync(name,files):
        if time.time()>c['sync_deadline_epoch']:raise TimeoutError('Original sync deadline')
        files=sorted(set(files));manifest={p.relative_to(base).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
        if sum(row['bytes'] for row in manifest.values())>c['output_bytes']:raise OSError('Diagnostic output cap')
        archive=base/(name+'.tar')
        with tarfile.open(archive,'x') as t:
            for p in files:t.add(p,arcname=p.relative_to(base).as_posix())
            raw=json.dumps(manifest,indent=2).encode();info=tarfile.TarInfo('EVIDENCE_MANIFEST.json');info.size=len(raw);t.addfile(info,io.BytesIO(raw))
        h=sha(archive)
        write(base/(name+'_LOCAL_EVIDENCE.json'),dict(path=str(archive),bytes=archive.stat().st_size,sha256=h,epoch=time.time()))
        if transfer is None:raise RuntimeError('Public provider transport not initialized')
        receipt=transfer.put(archive,'can-c3-local-v1-'+name,c['sync_deadline_epoch'])
        receipt['name']=name
        write(base/(name+'_DRIVE_RECEIPT.json'),receipt);return receipt
    conditions=[];outcome={}
    try:
        transfer=PublicDrive(base,c)
        ns=transfer.bind(c['restore_deadline_epoch'])
        probe=base/'storage_probe.bin';probe.write_bytes(b'Can C3 pure math factorial provider probe\n')
        pr=transfer.put(probe,'can-c3-local-v1-probe',c['restore_deadline_epoch'])
        write(base/'STORAGE_PROBE.json',dict(status='CURRENT_VM_PROVIDER_STORAGE_PROBE_PASS',namespace=ns,receipt=pr))
        transfer=PublicDrive(base,c)
        source_receipt=transfer.put(base/'SOURCE_PACKAGE.tar.gz','can-c3-local-v1-source',c['restore_deadline_epoch'])
        write(base/'SOURCE_DRIVE_RECEIPT.json',source_receipt)
        restored=run([sys.executable,'-B',str(base/'source/extensions/can_r2/c3_local_restore.py'),str(base)],'restore',c['restore_deadline_epoch'])
        if restored['exit_code']!=0 or restored['timed_out']:raise RuntimeError('Environment restore did not complete')
        sync('environment_ready',[base/'ENVIRONMENT_RESTORED.json',base/'restore_EXIT.json',base/'STORAGE_PROBE.json',base/'NATIVE_CONTRACT.json'])
        for mode in [x['label'] for x in c['cells']]:
            if time.time()+65>c['stop_new_native_epoch']:raise TimeoutError('Next diagnostic cannot fit finite window')
            if (base/'STOP').exists():raise RuntimeError('User STOP before next condition')
            cache=base/'numba_cache'/mode;cache.mkdir(parents=True,exist_ok=False)
            exit=run([str(base/'runtime/bin/python'),'-B',str(base/'source/extensions/can_r2/c3_local_worker.py'),str(base),mode],'condition_'+mode,min(time.time()+60,c['stop_new_native_epoch']),extra=dict(LD_LIBRARY_PATH=str(base/'environment/system_prefix/usr/lib/x86_64-linux-gnu')+':'+os.environ.get('LD_LIBRARY_PATH',''),NUMBA_CACHE_DIR=str(cache)))
            folder=base/'conditions'/mode
            result=json.loads((folder/'RESULT.json').read_text()) if (folder/'RESULT.json').exists() else None
            good=exit['exit_code']==0 and not exit['timed_out'] and not exit['rss_guard_triggered'] and result is not None and result['status']=={'LOCAL_MATH':'C3_LOCAL_MATH_PASS','LOCAL_MAKE':'C3_LOCAL_MAKE_CLOSE_PASS'}[mode]
            record=dict(mode=mode,exit=exit,child_result=result,status='PASS' if good else 'CLOSED_ERROR_OR_UNKNOWN')
            record['synchronization']='LOCAL_COMPLETE_UNSYNCED'
            write(base/('CONDITION_'+mode+'.json'),record)
            conditions.append(record)
            files=[p for p in folder.rglob('*') if p.is_file()] if folder.exists() else []
            files += [base/('condition_'+mode+x) for x in ['.log','_OWNER.json','_EXIT.json']]+[base/('CONDITION_'+mode+'.json')]
            synchronized=sync('condition_'+mode,files)
            record['synchronization']='PROVIDER_READBACK_CONFIRMED'
            write(base/('CONDITION_'+mode+'_SYNC.json'),synchronized)
            if not good:break  # MAKE requires mathematical PASS plus normal exit and provider confirmation.
        modes=[r['mode'] for r in conditions]
        outcome=dict(status='C3_LOCAL_MATH_AND_MAKE_PASS' if len(conditions)==2 and all(x['status']=='PASS' for x in conditions) else 'C3_STOPPED_FIRST_NONPASS',conditions=conditions,not_run=[m['label'] for m in c['cells'] if m['label'] not in modes],student='NOT_MEASURED',native_qualification='NOT_ESTABLISHED',inference='Conditionallocalmaththenonemake/closeonly;notfullC1oroldcrashrootcauseproof')
    except BaseException as exc:
        outcome=dict(status='DIAGNOSTIC_SUPERVISOR_ERROR_OR_UNKNOWN',conditions=conditions,error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),no_replay=True)
    unfinished=[dict(stage=name,pid=child.pid) for name,child in children if child.poll() is None]
    if unfinished:
        write(base/'SUPERVISOR_RESULT.json',dict(epoch=time.time(),outcome=outcome,unfinished_children=unfinished,no_safe_raw_snapshot=True))
        write(base/'OWNER_EXIT.json',dict(status='SUPERVISOR_EXIT_CHILD_TERMINATION_UNCONFIRMED',pid=os.getpid(),epoch=time.time(),no_more_native=False,final_sync=False,unfinished_children=unfinished))
        return
    write(base/'SUPERVISOR_RESULT.json',dict(epoch=time.time(),outcome=outcome))
    files=[p for p in base.glob('*') if p.is_file() and p.suffix in ['.json','.log']]
    if (base/'conditions').exists():files += [p for p in (base/'conditions').rglob('*') if p.is_file()]
    try:sync('final',files)
    except BaseException as exc:write(base/'FINAL_SYNC_FAILURE.json',dict(epoch=time.time(),error=str(exc),no_more_native=True))
    write(base/'PERSISTENCE_RESULT.json',dict(status='PROVIDER_FULL_READBACK_COMPLETE' if (base/'final_DRIVE_RECEIPT.json').exists() else 'PROVIDER_FINAL_COMMIT_FAILED',epoch=time.time(),mount_used=False))
    unfinished=[dict(stage=name,pid=child.pid) for name,child in children if child.poll() is None]
    write(base/'OWNER_EXIT.json',dict(status='SUPERVISOR_FINISHED' if not unfinished else 'SUPERVISOR_EXIT_CHILD_TERMINATION_UNCONFIRMED',pid=os.getpid(),epoch=time.time(),no_more_native=not unfinished,final_sync=(base/'final_DRIVE_RECEIPT.json').exists(),unfinished_children=unfinished))
    print(json.dumps(dict(status='SUPERVISOR_FINISHED',outcome=outcome['status'])),flush=True)


if __name__=='__main__':main(sys.argv[1])
