"""One remote owner restores, executes once, persists and closes prerequisite C."""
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


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())


def main(base):
    base=Path(base).resolve();c=json.loads((base/'NATIVE_CONTRACT.json').read_text())
    if sha(base/'NATIVE_CONTRACT.json')!=os.environ.get('CAN_NATIVE_CONTRACT_SHA256'):raise ValueError('Contract anchor')
    if c['status']!='FROZEN_C1_PREREQUISITE_C':raise ValueError('No frozen prerequisite identity')
    for rel,h in c['source_files'].items():
        if sha(base/'source'/rel)!=h:raise ValueError('Source drift: '+rel)
    write(base/'SUPERVISOR_STARTED.json',dict(pid=os.getpid(),start_ticks=int(Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19]),epoch=time.time(),contract_sha256=sha(base/'NATIVE_CONTRACT.json')))
    stages=[];env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONPATH=str(base/'source'),PIP_NO_CACHE_DIR='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa')
    def run_once(args,name,deadline,extra=None):
        if time.time()>=deadline:raise TimeoutError('No time for '+name)
        start=time.time();child=None
        write(base/(name+'_RESERVED.json'),dict(epoch=start,args=args,deadline=deadline))
        with (base/(name+'.log')).open('xb') as log:
            child=subprocess.Popen(args,cwd=base,env=dict(env,**(extra or {})),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        ticks=int(Path('/proc/'+str(child.pid)+'/stat').read_text().rsplit(') ',1)[1].split()[19])
        write(base/(name+'_OWNER.json'),dict(pid=child.pid,start_ticks=ticks,epoch=time.time()))
        try:
            while child.poll() is None:
                if time.time()>deadline:
                    with (base/'STOP').open('a') as f:f.write('Supervisor deadline\n')
                    try:child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        current=Path('/proc/'+str(child.pid)+'/stat')
                        if current.exists() and int(current.read_text().rsplit(') ',1)[1].split()[19])==ticks and os.getpgid(child.pid)==child.pid:os.killpg(child.pid,signal.SIGKILL)
                        child.wait(timeout=5)
                    raise TimeoutError(name+' deadline; preserve all pending native transactions UNKNOWN')
                time.sleep(.5)
            if child.returncode:raise RuntimeError(name+' exited '+str(child.returncode))
        finally:
            if child.poll() is None:
                if os.getpgid(child.pid)==child.pid:os.killpg(child.pid,signal.SIGKILL)
                child.wait(timeout=5)
            result=dict(stage=name,pid=child.pid,start_ticks=ticks,start_epoch=start,end_epoch=time.time(),exit_code=child.returncode)
            write(base/(name+'_EXIT.json'),result);stages.append(result)
    outcome={}
    try:
        parent=Path(c['parent_run_root'])
        for rel,h in c['parent_files'].items():
            if sha(parent/rel)!=h:raise ValueError('Parent frozen evidence drift: '+rel)
        prior_exit=json.loads((parent/'OWNER_EXIT.json').read_text())
        if not prior_exit['no_more_native']:raise ValueError('Prior native owner not closed')
        owner=json.loads((parent/'native_OWNER.json').read_text());stat=Path('/proc')/str(owner['pid'])/'stat'
        if stat.exists():
            fields=stat.read_text().rsplit(') ',1)[1].split()
            if int(fields[19])==owner['start_ticks'] and fields[0]!='Z':raise ValueError('Prior native owner still live')
        write(base/'ENVIRONMENT_RESTORED.json',json.loads((parent/'ENVIRONMENT_RESTORED.json').read_text()))
        if time.time()+c['native_wall_seconds']>c['stop_new_native_epoch']:raise TimeoutError('Remaining time cannot fit native phase and reserves')
        library=base/'environment/system_prefix/usr/lib/x86_64-linux-gnu'
        run_once([str(base/'runtime/bin/python'),'-B',str(base/'source/extensions/can_r2/calibration_continuation_r1.py'),str(base)],'native',min(time.time()+c['native_wall_seconds']+15,c['stop_new_native_epoch']),extra=dict(LD_LIBRARY_PATH=str(library)+':'+os.environ.get('LD_LIBRARY_PATH','')))
        outcome=json.loads((base/'run/FINAL_RESULT.json').read_text())
    except BaseException as exc:
        outcome=dict(status='PREREQUISITE_SUPERVISOR_CLOSED_ERROR_OR_UNKNOWN',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),native_result_present=(base/'run/FINAL_RESULT.json').exists(),no_automatic_replay=True)
    write(base/'SUPERVISOR_RESULT.json',dict(outcome=outcome,stages=stages,epoch=time.time(),contract_sha256=sha(base/'NATIVE_CONTRACT.json')))
    # Stable terminal files only. Large environment/wheels and credentials are
    # excluded; the native child has exited before SQLite or raw evidence reads.
    files=[p for p in base.glob('*') if p.is_file() and p.suffix in ('.json','.log')]
    if (base/'run').exists():files += [p for p in (base/'run').rglob('*') if p.is_file()]
    files=sorted(set(files));manifest={p.relative_to(base).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
    if sum(v['bytes'] for v in manifest.values())>c['output_bytes']:raise OSError('Final raw result cap')
    archive=base/'FINAL_EVIDENCE.tar'
    with tarfile.open(archive,'x') as t:
        for path in files:t.add(path,arcname=path.relative_to(base).as_posix())
        raw=json.dumps(manifest,indent=2).encode();info=tarfile.TarInfo('EVIDENCE_MANIFEST.json');info.size=len(raw);t.addfile(info,io.BytesIO(raw))
    h=sha(archive);root=Path(c['drive_run_root'])/'final';root.mkdir(parents=True,exist_ok=False)
    final=root/(h+'.tar');part=root/(h+'.tar.partial')
    try:
        with archive.open('rb') as inp,part.open('xb') as out:
            for data in iter(lambda:inp.read(1024**2),b''):
                if time.time()>c['sync_deadline_epoch']:raise TimeoutError('Final evidence upload deadline')
                out.write(data)
            out.flush();os.fsync(out.fileno())
        if part.stat().st_size!=archive.stat().st_size or sha(part)!=h:raise ValueError('Final evidence readback differs')
        part.rename(final)
        receipt=dict(status='DRIVE_MOUNT_READBACK_FINAL_RAW_EVIDENCE',epoch=time.time(),path=str(final),bytes=final.stat().st_size,sha256=h,files=len(files),provider_readback=False)
        write(root/'COMMITTED.json',receipt);write(base/'FINAL_DRIVE_RECEIPT.json',receipt)
    except BaseException as exc:
        write(base/'FINAL_SYNC_FAILURE.json',dict(epoch=time.time(),error=str(exc),unsynced='Final raw evidence; prior per-condition commits remain independent',no_more_native=True))
    # A bounded SDK flush strengthens closeout; independent readback remains a
    # separate qualification. Any failure is preserved rather than overwritten.
    try:
        flush_code='from google.colab import drive; drive.flush_and_unmount(timeout_ms=120000)'
        run_once([sys.executable,'-B','-c',flush_code],'drive_flush',min(time.time()+135,c['release_trigger_epoch']))
        write(base/'FLUSH_RESULT.json',dict(status='SDK_FLUSH_RETURNED_SUCCESS',epoch=time.time(),provider_readback=False))
    except BaseException as exc:write(base/'FLUSH_RESULT.json',dict(status='SDK_FLUSH_FAILED_OR_NOT_RUN',epoch=time.time(),error=str(exc)))
    write(base/'OWNER_EXIT.json',dict(status='SUPERVISOR_FINISHED',epoch=time.time(),pid=os.getpid(),no_more_native=True,final_sync=(base/'FINAL_DRIVE_RECEIPT.json').exists()))
    print(json.dumps(dict(status='SUPERVISOR_FINISHED',outcome=outcome.get('status'),final_sync=(base/'FINAL_DRIVE_RECEIPT.json').exists())),flush=True)


if __name__=='__main__':main(sys.argv[1])
