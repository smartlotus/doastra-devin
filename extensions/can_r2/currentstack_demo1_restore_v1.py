"""Restore the accepted V3 wheel/library archive, without simulation imports."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def main(base):
    base=Path(base).resolve();c=json.loads((base/'NATIVE_CONTRACT.json').read_text())
    if c.get('status')!='FROZEN_CAN_CURRENTSTACK_DEMO1_V1' or c.get('max_allocations',0)<1:raise ValueError('NOT_RESOURCE_AUTHORIZED:package0 cannot execute cloud/native')
    if sha(base/'NATIVE_CONTRACT.json')!=os.environ.get('CAN_NATIVE_CONTRACT_SHA256'):raise ValueError('External contract anchor')
    if c['status']!='FROZEN_CAN_CURRENTSTACK_DEMO1_V1' or c['job']!='CAN_CURRENTSTACK_DEMO1_EPISODE_V1':raise ValueError('Only the new construction diagnostic environment is admitted')
    if sys.version_info[:3]!=(3,13,16) or platform.machine()!='x86_64' or platform.libc_ver()!=('glibc','2.39'):raise ValueError('Fixed platform differs')
    proof=json.loads((base/'STORAGE_PROBE.json').read_text())
    if proof.get('status')!='CURRENT_VM_PROVIDER_STORAGE_PROBE_PASS' or proof['receipt'].get('provider_readback') is not True:raise ValueError('Actual current-VM provider readback required')
    started=time.monotonic();cache=base/'cache';cache.mkdir();env_root=base/'environment';runtime=base/'runtime'
    def guard():
        if (base/'STOP').exists() or time.time()>c['restore_deadline_epoch']:raise TimeoutError('Restore deadline/STOP')
        if shutil.disk_usage(base).free<c['disk_floor_bytes']:raise OSError('Disk floor')
    def extract_bounded(archive,target):
        members=archive.getmembers();names=[m.name for m in members]
        if len(names)!=len(set(names)) or any(Path(m.name).is_absolute() or '..' in Path(m.name).parts for m in members):raise ValueError('Unsafe or duplicate archive member')
        expected=sum(m.size for m in members if m.isfile())
        retained=sum(p.lstat().st_size for p in base.rglob('*') if p.is_file())
        if shutil.disk_usage(base).free<expected:raise OSError('Actual disk cannot hold declared archive members')
        for member in members:
            guard();safe=tarfile.data_filter(member,str(target))
            if safe is None:raise ValueError('Filtered member omitted')
            if member.isfile():
                destination=target/member.name;destination.parent.mkdir(parents=True,exist_ok=True)
                source_file=archive.extractfile(member)
                with source_file as inp,destination.open('xb') as out:
                    remaining=member.size
                    while remaining:
                        guard();block=inp.read(min(1024**2,remaining))
                        if not block:raise ValueError('Truncated archive payload')
                        out.write(block);remaining-=len(block)
                retained+=member.size
            else:archive.extract(member,target,filter='data')
            guard()
    from extensions.can_r2.min_path_drive_v2 import PublicDrive
    archive=cache/'ENVIRONMENT.tar';guard()
    download_receipt=PublicDrive(base,c).environment(archive,c['restore_deadline_epoch'])
    if archive.stat().st_size!=365117440 or sha(archive)!='db1accf72b29bcec5a89008f8d3edd48170f17a1b479070d34664e05400b9db2':raise ValueError('Fresh-VM archive bytes differ')
    guard()
    with tarfile.open(archive) as t:
        extract_bounded(t,env_root)
    lock=json.loads((env_root/'run/WHEEL_LOCK.json').read_text())
    for row in lock['wheels']:
        p=env_root/'wheelhouse'/row['filename']
        if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError('Restored wheel differs')
    requirements=cache/'requirements_all.lock'
    requirements.write_text(''.join(row['name']+'=='+row['version']+' --hash=sha256:'+row['sha256']+'\n' for row in lock['wheels']))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PIP_NO_CACHE_DIR='1',PIP_CONFIG_FILE='/dev/null',PIP_DISABLE_PIP_VERSION_CHECK='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    def command(args,name):
        guard()
        with (cache/(name+'.log')).open('xb') as log:
            child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
            try:
                while child.poll() is None:guard();time.sleep(.25)
                if child.returncode:raise RuntimeError(name+' exit'+str(child.returncode))
            finally:
                if child.poll() is None:
                    import signal
                    os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)
    command([sys.executable,'-B','-m','venv','--without-pip',str(runtime)],'venv')
    command([sys.executable,'-B','-m','pip','--python',str(runtime/'bin/python'),'install','--no-index','--no-deps','--require-hashes','--find-links',str(env_root/'wheelhouse'),'-r',str(requirements)],'offline_restore')
    command([str(runtime/'bin/python'),'-B','-m','pip','check'],'pip_check')
    installed={d.metadata['Name'].lower().replace('_','-'):d.version for d in importlib.metadata.distributions(path=[str(runtime/'lib/python3.13/site-packages')])}
    if installed!=lock['installed']:raise ValueError('Actual restored package identities differ')
    libs=json.loads((env_root/'run/OSMESA_STATIC.json').read_text())
    library_map={}
    prefix='/content/doastra_can_c1_recovery_v3/'
    for name,row in libs['files'].items():
        p=env_root/name[len(prefix):] if name.startswith(prefix) else Path(name)
        if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError('Host/OSMesa library identity differs: '+str(p))
        library_map[name]=str(p)
    inputs=base/'inputs'
    with tarfile.open(env_root/'inputs.tar.gz') as t:
        extract_bounded(t,inputs)
    for rel,row in c['input_files'].items():
        if sha(inputs/rel)!=row['sha256']:raise ValueError('Raw input identity differs')
    # Verify installed source rather than trust package metadata alone.
    site=runtime/'lib/python3.13/site-packages'
    for rel,h in c['installed_source_files'].items():
        if sha(site/rel)!=h:raise ValueError('Installed native-source drift: '+rel)
    result=dict(provider_python_executable=sys.executable,status='FRESH_VM_ENVIRONMENT_RESTORED_NO_NATIVE_QUALIFICATION',epoch=time.time(),elapsed_seconds=time.monotonic()-started,environment_transfer=download_receipt,
                archive_sha256=sha(archive),packages=installed,library_map=library_map,source_files_verified=len(c['installed_source_files']),input_files_verified=len(c['input_files']),native_calls=0,model_calls=0)
    with (base/'ENVIRONMENT_RESTORED.json').open('x') as f:json.dump(result,f,indent=2);f.flush();os.fsync(f.fileno())
    print(json.dumps(dict(status=result['status'],elapsed_seconds=result['elapsed_seconds'],packages=len(installed))),flush=True)


if __name__=='__main__':main(sys.argv[1])
