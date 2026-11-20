"""Finite B1 minimal compute: restore pinned assets,3main+1same-VM replay, persist once."""
import argparse
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import signal
import subprocess
import sys
import tarfile
import time


def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()
def write(p,v,replace=False):
    p=Path(p);tmp=p.with_name('.'+p.name+'.'+str(time.time_ns()))
    with tmp.open('x') as f:json.dump(v,f,sort_keys=True,allow_nan=False);f.flush();os.fsync(f.fileno())
    if replace:os.replace(tmp,p)
    else:os.link(tmp,p);tmp.unlink()
def identity(pid):return dict(pid=pid,start_ticks=int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def unpack(archive,destination,max_bytes):
    if destination.exists():raise FileExistsError('Never reuse a partially restored compute root')
    with tarfile.open(archive) as t:
        members=t.getmembers();seen=set()
        if len(members)>20000 or sum(m.size for m in members)>max_bytes:raise ValueError('Artifact capacity differs from planned real asset')
        for m in members:
            p=PurePosixPath(m.name)
            if not m.isfile() or p.is_absolute() or '..' in p.parts or '\\' in m.name or ':' in m.name or m.name in seen:raise ValueError('Unsafe immutable package')
            seen.add(m.name)
        destination.mkdir()
        for m in members:
            p=destination/m.name;p.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(m) as src,p.open('xb') as dst:
                import shutil;shutil.copyfileobj(src,dst,8*1024**2)


def main(base):
    import drive_transport as public
    config=read(base/'JOB_CONFIG.json')
    if config.get('task_id')!='CAN-ACT-MIN-TRAIN-3PLUS1' or not config.get('actual_GPU_resource_grant_sha256'):raise ValueError('Exact separately admitted Can GPU job required')
    auth=public.ShortAuth(base/'private/access.json')
    api=public.DriveAPI(auth);store=public.Store(api,private=base/'private/provider')
    store.bind_namespace(read(base/'NAMESPACE.json'),'can')
    def stage(name,**extra):write(base/'STATE.json',dict(stage=name,epoch=time.time(),**extra),replace=True)
    def token_alive():
        token=read(base/'private/access.json')
        if time.time()+300>=token['expires_at_epoch']:raise RuntimeError('Actual credential validity requires save/release; not a user time cap')
    def command(name,args):
        token_alive();stage(name)
        with (base/(name+'.log')).open('xb') as log:
            p=subprocess.Popen(list(map(str,args)),stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(base/'unit/source')))
            owner=identity(p.pid);write(base/(name+'_OWNER.json'),owner)
            while p.poll() is None:
                if (base/'STOP').exists() or time.time()+300>=read(base/'private/access.json')['expires_at_epoch']:
                    if identity(p.pid)==owner:os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        if identity(p.pid)==owner:os.killpg(p.pid,signal.SIGKILL)
                        p.wait()
                    break
                time.sleep(1)
            log.flush();os.fsync(log.fileno())
        result=dict(exit_code=p.returncode,child=owner,stdout_closed=True,epoch=time.time())
        write(base/(name+'_EXIT.json'),result)
        if p.returncode!=0:raise RuntimeError(name+' failed; exact closed stdout/exit retained')
        return result
    def get(ref,target):
        token_alive()
        with target.open('xb') as f:count=api.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],f)
        if count!=ref['bytes'] or sha(target)!=ref['sha256']:raise ValueError('Provider input full bytes differ')
        return dict(file_id=ref['file_id'],bytes=count,sha256=ref['sha256'],full_provider_readback=True)
    result=dict(task_id='CAN-ACT-MIN-TRAIN-3PLUS1',actual_optimizer_updates=0,formal_optimizer_updates=0,native_calls=0,engineering_episode_sources=1,new_independent_sources=0,formal_dose_comparison=False)
    try:
        stage('STORAGE_PROBE');write(base/'VM_PROBE.json',dict(task_id='CAN-ACT-MIN-TRAIN-3PLUS1',endpoint=config['endpoint'],native_calls=0))
        probe=store.put(base/'VM_PROBE.json','can','can-act-min-'+config['notebook_uuid'][:8]+'-probe',sha(base/'VM_PROBE.json'),4096)
        write(base/'STORAGE_PROBE_RECEIPT.json',probe)
        if sys.version_info[:2]!=(3,13) or sys.platform!='linux':raise RuntimeError('Pinned wheelhouse requires observed Linux CPython3.13')
        stage('RESTORE_FIXED_ENVIRONMENT')
        env_ref=get(config['environment'],base/'environment.tar');unpack(base/'environment.tar',base/'environment',16*1024**3)
        env=base/'environment';manifest=read(env/'manifest.json')
        for asset in manifest['assets']:
            p=(env/asset['relative_path']).resolve();p.relative_to(env)
            if p.stat().st_size!=asset['size_bytes'] or sha(p)!=asset['sha256']:raise ValueError('Pinned wheelhouse member changed')
        write(base/'ENVIRONMENT_BYTE_RESTORE.json',env_ref)
        command('CREATE_VENV',[sys.executable,'-m','venv','--without-pip',base/'venv'])
        py=base/'venv/bin/python'
        command('INSTALL_FIXED_WHEELS',[sys.executable,'-m','pip','--python',py,'install','--no-index','--require-hashes',
            '--find-links',env/'wheels','-r',env/'linux_requirements.lock'])
        command('PIP_CHECK',[sys.executable,'-m','pip','--python',py,'check'])
        stage('RESTORE_REAL_UNIT');unit_ref=get(config['work_unit'],base/'unit.tar.gz');unpack(base/'unit.tar.gz',base/'unit',128*1024**2)
        unit=base/'unit';m=read(unit/'WORK_UNIT.json')
        if m['contract_id']!=config['work_unit_id']:raise ValueError('Fixed minimal work unit differs')
        write(unit/'COMPUTE_BINDING.json',dict(task='CAN-ACT-MIN-TRAIN-3PLUS1',status='OWNED_CAN_ACT_MIN_COMPUTE_ADMITTED',work_unit_id=m['contract_id'],actual_GPU_resource_grant_sha256=config['actual_GPU_resource_grant_sha256'],boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),provider_python=sys.executable,public_drive_transport_path=str(base/'drive_transport.py'),public_drive_transport_sha256=sha(base/'drive_transport.py'),access_path=str(base/'private/access.json'),generation_prefix='can-act-min-'+config['notebook_uuid'][:8],STOP_PATH=str(base/'STOP')))
        worker=unit/'source/extensions/can_r2/min_train_v1/worker.py';training=base/'training'
        main_exit=command('MAIN',[py,'-B',worker,'main','--root',unit,'--output',training])
        write(training/'MAIN_PROCESS_EXIT.json',dict(exit_code=main_exit['exit_code'],pid=main_exit['child']['pid'],child=main_exit['child'],stdout_closed=True))
        command('RESTORE',[py,'-B',worker,'restore','--root',unit,'--output',training])
        compute=read(training/'MIN_LOOP_RESULT.json')
        if compute['status']!='CAN_ACT_MIN3PLUS1_COMPUTE_AND_CAPSULE_PERSISTENCE_PASS_RELEASE_PENDING' or compute['actual_optimizer_updates']!=4 or compute['policy_training_forwards']!=4 or compute['backwards']!=4:raise ValueError('Actual finite Can3+1 counters differ')
        result.update(status='CAN_ACT_MIN3PLUS1_COMPUTE_PASS_FINAL_PERSISTENCE_PENDING',actual_optimizer_updates=4,compute_result=compute,formal_training=False,student_behavior='NOT_MEASURED')
    except Exception as error:
        out=base/'training'
        confirmed=len(list(out.glob('UPDATE_FINISHED_*.json'))) if out.exists() else 0
        if (out/'REPLAY_UPDATE_FINISHED.json').exists():confirmed+=1
        started=len(list(out.glob('UPDATE_OPENED_*.json'))) if out.exists() else 0
        if (out/'REPLAY_UPDATE_OPENED.json').exists():started+=1
        result.update(status='MINIMAL_TRAINING_LOOP_FAILED',error_type=type(error).__name__,error=str(error)[:200],
            actual_optimizer_updates=confirmed if started==confirmed else 'UNKNOWN_INCOMPLETE_STARTED_UPDATE',
            confirmed_optimizer_updates=confirmed,started_update_records=started)
    stage('SAVE_RESULT');write(base/'COMPUTE_RESULT.json',result)
    try:
        token_alive();archive=base/'result.tar.gz'
        with tarfile.open(archive,'x:gz',compresslevel=1) as t:
            files=list(base.glob('*.json'))+list(base.glob('*.log'))
            if (base/'training').exists():files+=list((base/'training').rglob('*'))
            for p in sorted(files):
                rel=p.relative_to(base)
                if (not p.is_file() or p==archive or 'private' in rel.parts or
                    rel.parts[0] in ('environment','venv','unit') or p.name in ('environment.tar','unit.tar.gz')):continue
                if p.suffix in ('.tmp','.pending'):continue
                if p.suffix=='.pt':
                    label='replay-step3' if p.stem=='replay_step3' else p.stem
                    marker=base/'training'/(label+'_DRIVE_RECEIPT.json')
                    if marker.exists() and read(marker).get('sha256')==sha(p):continue
                    # Unconfirmed created checkpoint is salvaged once in final raw archive, not silently discarded.
                t.add(p,arcname=rel.as_posix(),recursive=False)
        ref=store.put(archive,'can','can-act-min-'+config['notebook_uuid'][:8]+'-result',sha(archive),archive.stat().st_size)
        final=dict(status='CAN_ACT_MIN3PLUS1_ENGINEERING_PASS_RELEASE_PENDING' if result['status']=='CAN_ACT_MIN3PLUS1_COMPUTE_PASS_FINAL_PERSISTENCE_PENDING' else result['status'],
            artifact=ref,compute_result=result,endpoint=config['endpoint'],finished_epoch=time.time(),native_calls=0)
    except Exception as error:
        final=dict(status='COMPUTE_PERSISTENCE_UNCONFIRMED',compute_result=result,error_type=type(error).__name__,
            endpoint=config['endpoint'],finished_epoch=time.time())
    final.update(notebook_uuid=config['notebook_uuid'],work_unit_id=config['work_unit_id'],remote_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    write(base/'FINAL.json',final);stage('CLOSED',status=final['status'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();main(a.base)
