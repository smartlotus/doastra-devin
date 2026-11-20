"""Offline CPU restoration on verified Kaggle mounts; never a science launcher."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import exact_runtime
import local_cpu_restore as restore

BUNDLE=Path(__file__).resolve().parent
ASSETS=json.loads((BUNDLE/'ASSETS.json').read_text())
SETUP_SECONDS=300
RESTORE_SECONDS=1900
TOTAL_SECONDS=2400

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def verify(path,row):
    path=Path(path)
    if not path.is_file() or path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
        raise ValueError('Missing or mismatched asset: '+str(path))
    return path

def config_shape(c):
    if c.get('cpu_only') is not True or c.get('execute') is not True:raise ValueError('Explicit CPU restore execution required')
    if not c.get('python_root') or not c.get('environment_tar'):raise ValueError('Root must bind actual mount paths')
    required={k for k in ASSETS['libraries'] if not k.startswith('/content/')}
    paths=c.get('external_library_paths',{})
    if set(paths)!=required or not all(paths.values()):raise ValueError('All17 exact external libraries must be bound')
    if Path(c['output']).resolve().parent!=Path('/kaggle/working'):raise ValueError('Output must be a fresh direct Kaggle working child')

def mounted(path):
    path=Path(path).resolve()
    if path == BUNDLE/'CONFIG.json':
        if sha(path) != '48662f61f509507978e0a8df43f0d64667d32ead5f12cf2626a6ed461625af3e': raise ValueError('Explicit alias configuration differs')
        return path
    if not path.is_relative_to('/kaggle/input'):raise ValueError('Input must be an actual Kaggle read-only mount')
    return path

def save(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')

def preflight(c):
    config_shape(c)
    if platform.system()!='Linux' or platform.machine()!='x86_64' or platform.libc_ver()!=('glibc','2.39'):raise ValueError('Original Linux/x86_64/glibc2.39 required')
    root=mounted(c['python_root'])
    for name,row in ASSETS['python_files'].items():verify(root/name,row)
    verify(mounted(c['environment_tar']),ASSETS['archive'])
    for name,path in c['external_library_paths'].items():verify(mounted(path),ASSETS['libraries'][name])
    # Preserve original full restore reservation, with extra setup allowance.
    required=restore.THRESHOLD+256*1024**2
    free=shutil.disk_usage('/kaggle/working').free
    if free<required:raise OSError('Cloud setup+original peak+3GiB insufficient')
    return dict(free_bytes=free,required_bytes=required,python_dataset=ASSETS['python_dataset_ref'],
                archive_sha256=ASSETS['archive']['sha256'],external_libraries_verified=17)

def run(argv,env,deadline,log):
    if (log.parent.parent/'STOP').exists():raise RuntimeError('Cloud CPU STOP')
    if shutil.disk_usage(log.parent).free<restore.THRESHOLD:raise OSError('Original peak+3GiB guard')
    remaining=deadline-time.monotonic()
    if remaining<=0:raise TimeoutError('CPU stage deadline')
    child=subprocess.Popen(list(map(str,argv)),env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
    try:out,err=child.communicate(timeout=remaining)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid,signal.SIGTERM)
        try:out,err=child.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGKILL);out,err=child.communicate()
        save(log,dict(argv=list(map(str,argv)),returncode=child.returncode,stdout=out,stderr=err,timeout=True))
        raise TimeoutError('CPU stage timeout')
    finally:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)
    save(log,dict(argv=list(map(str,argv)),returncode=child.returncode,stdout=out,stderr=err))
    if child.returncode:raise RuntimeError('Command failed: '+str(argv[0]))
    return out,err

def child_restore(c):
    # Signals unwind the original restoration command finally block, which stops
    # only its owned pip/venv process group and retains partial files.
    def stop(signum,frame):raise TimeoutError('Owned CPU restore terminated')
    signal.signal(signal.SIGTERM,stop)
    base=Path(c['output'])
    restore.BASE=base/'restore';restore.BASE.mkdir()
    restore.REPORT=base/'reports'
    restore.ARCHIVE=mounted(c['environment_tar'])
    restore.CONTRACT=BUNDLE/'ORIGINAL_CONTRACT.json'
    restore.MAP=base/'LIBRARY_MAP.json';restore.MAP_SHA=sha(restore.MAP)
    # CPU-only original body: offline pip, installed identities/source/inputs;
    # never local_cpu_restore.main(), provider or scientific supervisor.
    libraries=json.loads(restore.MAP.read_text())
    mapping=restore.validate_map(libraries,ASSETS['libraries'])
    restore.restore(mapping)

def execute(c,config_path,config_sha):
    started=time.monotonic();receipt=preflight(c);base=Path(c['output']);base.mkdir()
    reports=base/'reports';reports.mkdir()
    save(reports/'INPUT_VALIDATION.json',dict(**receipt,config_sha256=config_sha,
        provider_calls=0,model_calls=0,qualification_calls=0))
    setup_deadline=min(started+TOTAL_SECONDS, time.monotonic()+SETUP_SECONDS)
    runtime=base/'runtime';runtime.mkdir();assets=mounted(c['python_root'])
    env=exact_runtime.clean_environment(runtime,BUNDLE)
    env.update(TMPDIR=str(base),PIP_CONFIG_FILE='/dev/null',PIP_NO_CACHE_DIR='1')
    for index,package in enumerate(exact_runtime.PACKAGES):
        run(['dpkg-deb','--extract',assets/'packages'/(package+'_3.13.16-1+noble1_amd64.deb'),runtime],env,setup_deadline,reports/('DEB_%d.json'%index))
    binary=runtime/'usr/bin/python3.13'
    if sha(binary)!=exact_runtime.BINARY_SHA:raise ValueError('Exact binary differs')
    hook=runtime/'usr/lib/python3.13/sitecustomize.py';target=runtime/'etc/python3.13/sitecustomize.py'
    if not hook.is_symlink() or str(hook.readlink())!='/etc/python3.13/sitecustomize.py' or target.read_bytes()!=b'':raise ValueError('Original hook layout differs')
    hook.unlink();hook.symlink_to('../../../etc/python3.13/sitecustomize.py')
    lib=base/'lib';lib.mkdir();rows=[]
    for name,row in ASSETS['libraries'].items():
        if name.startswith('/content/'):
            path=lib/Path(name).name
            with tarfile.open(mounted(c['environment_tar']),'r:') as tar,tar.extractfile(ASSETS['osmesa_member']) as inp,path.open('xb') as out:
                shutil.copyfileobj(inp,out)
        else:
            path=lib/Path(name).name;path.symlink_to(mounted(c['external_library_paths'][name]))
        verify(path,row);rows.append(dict(original_path=name,mapped_path=str(path),**row))
    aliases={'libOSMesa.so.8':'libOSMesa.so.8.0.0','libOSMesa.so.6':'libOSMesa.so.8.0.0',
      'libz.so.1':'libz.so.1.3','libdrm.so.2':'libdrm.so.2.125.0','libstdc++.so.6':'libstdc++.so.6.0.33',
      'libffi.so.8':'libffi.so.8.1.4','libedit.so.2':'libedit.so.2.0.72','libzstd.so.1':'libzstd.so.1.5.5',
      'libxml2.so.2':'libxml2.so.2.9.14','libtinfo.so.6':'libtinfo.so.6.4','libbsd.so.0':'libbsd.so.0.12.1',
      'libicuuc.so.74':'libicuuc.so.74.2','liblzma.so.5':'liblzma.so.5.4.5','libmd.so.0':'libmd.so.0.1.0','libicudata.so.74':'libicudata.so.74.2'}
    for name,target in aliases.items():(lib/name).symlink_to(target)
    save(base/'LIBRARY_MAP.json',dict(version='CAN_CLOUD_LIBRARY_MAP_011',files=rows))
    env['LD_LIBRARY_PATH']=str(lib)+':'+env['LD_LIBRARY_PATH']
    bootstrap=base/'bootstrap';python=bootstrap/'bin/python'
    run([binary,'-I','-m','venv','--without-pip',bootstrap],env,setup_deadline,reports/'VENV.json')
    run([python,'-I','-m','ensurepip','--default-pip'],env,setup_deadline,reports/'ENSUREPIP.json')
    out,err=run([python,'-B','-c','import sys;print(sys.version)'],env,setup_deadline,reports/'IDENTITY.json')
    if out.strip()!=exact_runtime.EXPECTED or err:raise ValueError('Exact clean interpreter required')
    deadline=min(started+TOTAL_SECONDS,time.monotonic()+RESTORE_SECONDS)
    run([python,'-B',__file__,'--config',config_path,'--config-sha256',config_sha,'--child'],env,deadline,reports/'RESTORE_PROCESS.json')
    save(reports/'COMPLETE.json',dict(status='CPU_RESTORE_ONLY_NOT_NATIVE_QUALIFICATION',
        wall_seconds=time.monotonic()-started,acceptance_sha256=sha(reports/'ACCEPTANCE.json'),
        model_calls=0,simulator_calls=0,gpu_calls=0,qualification_calls=0))

def main():
    def stop(signum,frame):raise TimeoutError('Owned CPU worker terminated')
    signal.signal(signal.SIGTERM,stop)
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--config-sha256',required=True);parser.add_argument('--child',action='store_true');args=parser.parse_args()
    # Source bundle integrity must be pinned by root alongside notebook/config.
    for row in json.loads((BUNDLE/'SOURCE_SHA256.json').read_text())['files']:
        verify(BUNDLE/row['path'],row)
    config=mounted(args.config)
    if sha(config)!=args.config_sha256:raise ValueError('Root config binding differs')
    c=json.loads(config.read_text());config_shape(c)
    try:
        child_restore(c) if args.child else execute(c,str(config),args.config_sha256)
    except Exception as exc:
        report=Path(c['output'])/'reports'
        if report.is_dir():save(report/('FAILURE_'+str(time.time_ns())+'.json'),dict(type=type(exc).__name__,message=str(exc),partial_retained=True))
        raise

if __name__=='__main__':main()
