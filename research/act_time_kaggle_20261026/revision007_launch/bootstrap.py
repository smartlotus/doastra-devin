"""Kaggle-only bootstrap; first-cell absolute deadline includes every stage."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import subprocess
import sys
import tarfile
import time

EXACT='3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]'
STAGES=[]
def sanitized_receipt(end,error):
    value=dict(status='BOOTSTRAP_AND_WORKER_RETURNED' if error is None else 'FAILED_OR_DEADLINE_NO_REPLAY',
               stages=[dict(stage=row['stage'],remaining_seconds=row['remaining_seconds']) for row in STAGES],
               remaining_seconds=max(0,end-time.monotonic()))
    if error is not None:
        value['error_type']=type(error).__name__
        if isinstance(error,subprocess.CalledProcessError):value['returncode']=error.returncode
    return value
def remaining(end):
    value=end-time.monotonic()
    if value<=0:raise TimeoutError('Notebook total deadline exhausted; no restart')
    return value
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def checked(p,row):
    if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError('Frozen input bytes differ: '+p.name)
def childpath(root,name):
    rel=PurePosixPath(name)
    if rel.is_absolute() or '..' in rel.parts or '\\' in name:raise ValueError('Unsafe member')
    return root.joinpath(*rel.parts)
def unpack(archive,target):
    target.mkdir(mode=0o700)
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            dest=childpath(target,member.name)
            if member.isdir():dest.mkdir(parents=True,exist_ok=True,mode=0o700);continue
            if not member.isfile():raise ValueError('Only regular native archive files')
            dest.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
            with tar.extractfile(member) as src,dest.open('xb') as out:shutil.copyfileobj(src,out)
def mount(ref):return Path('/kaggle/input/datasets')/ref
def run(payload,end):
    if sys.platform!='linux' or not Path('/kaggle/input').is_dir():raise ValueError('Only allocated Kaggle VM')
    cfg=payload['config'];assets=payload['assets'];remaining(end)
    os.umask(0o077)
    home=Path(cfg['package_root']).parent;home.mkdir(mode=0o700,exist_ok=False)
    package=Path(cfg['package_root']);package.mkdir(mode=0o700)
    stages=STAGES
    def mark(stage):
        stages.append(dict(stage=stage,remaining_seconds=remaining(end)))
        (home/'BOOTSTRAP_STAGES.json').write_text(json.dumps(stages))
    log=(home/'bootstrap.log').open('xb')
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',MUJOCO_GL='osmesa',
             PYOPENGL_PLATFORM='osmesa',HF_HUB_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    def command(argv,execution_env=None):
        subprocess.run(list(map(str,argv)),check=True,stdout=log,stderr=subprocess.STDOUT,
                       env=execution_env or env,timeout=remaining(end))
    for name,row in assets['package'].items():
        remaining(end);source=childpath(mount(row['ref']),row['source']);checked(source,row)
        target=childpath(package,name);target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        with source.open('rb') as src,target.open('xb') as out:shutil.copyfileobj(src,out)
    mark('original_package_fullbytes')
    runtime=home/'runtime';runtime.mkdir(mode=0o700)
    for name,row in assets['runtime'].items():
        source=childpath(mount('lotus30/act-exact-runtime-cpu001-input'),name);checked(source,row)
        if name.endswith('.deb'):command(['dpkg-deb','--extract',source,runtime])
    exact=runtime/'usr/bin/python3.13'
    env['LD_LIBRARY_PATH']=str(runtime/'usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH','')
    base_env=dict(env,PYTHONHOME=str(runtime/'usr'))
    command([exact,'-B','-c','import sys;assert sys.version=='+repr(EXACT)],base_env)
    venv=home/'venv';command([exact,'-m','venv','--without-pip',venv],base_env)
    python=venv/'bin/python';env.pop('PYTHONHOME',None)
    mark('exact_python_restored')
    training=mount('lotus30/doastra-original-cp313-environment-20261024-v2')
    if sha(training/'manifest.json')!=assets['training_manifest_sha256']:raise ValueError('Training manifest mismatch')
    for row in assets['training_manifest']['assets']:
        remaining(end);checked(childpath(training,row['relative_path']),dict(bytes=row['size_bytes'],sha256=row['sha256']))
    command([sys.executable,'-m','pip','--python',python,'install','--no-index','--require-hashes',
             '--find-links',training/'wheels','-r',training/'linux_requirements.lock'])
    mark('training_original_wheels_installed')
    # Original transport, original immutable short grant, read-only original native archive.
    access=Path(cfg['access_input'])
    if sha(access)!=cfg['bootstrap_sha256']:raise ValueError('Bootstrap grant hash differs')
    spec=importlib.util.spec_from_file_location('acttime007_original_transport',package/'drive_transport.py')
    transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
    api=transport.DriveAPI(transport.ShortAuth(access));ref=assets['native'];remaining(end)
    meta=api.metadata(ref['file_id'])
    if int(meta.get('size',-1))!=ref['bytes']:raise ValueError('Native original provider size differs')
    archive=home/'native.tar'
    response=api.request('GET',transport.API+'files/'+ref['file_id'],params={'alt':'media'},stream=True)
    try:
        with archive.open('xb') as out:
            size=0
            for block in response.iter_content(1024*1024):
                remaining(end);size+=len(block)
                if size>ref['bytes']:raise ValueError('Native oversized')
                out.write(block)
    finally:response.close()
    checked(archive,ref);native=home/'native';unpack(archive,native)
    if sha(native/'manifest.json')!=ref['manifest_sha256']:raise ValueError('Native manifest differs')
    for row in json.loads((native/'manifest.json').read_bytes())['assets']:
        remaining(end);checked(childpath(native,row['path']),row)
    # Exact original derived-lock routine, embedded with its original source hash.
    scope={'__name__':'acttime007_original_lock'}
    exec(payload['native_lock_function'],scope)
    derived=home/'native_compatible.lock'
    derived.write_text(scope['native_lock_without_fsspec']((native/'requirements.lock').read_text()))
    command([sys.executable,'-m','pip','--python',python,'install','--no-index','--no-deps','--require-hashes',
             '--find-links',native,'-r',derived])
    command([sys.executable,'-m','pip','--python',python,'check'])
    import ctypes.util
    if ctypes.util.find_library('OSMesa') is None:
        command(['apt-get','update','-qq']);command(['apt-get','install','-y','--no-install-recommends','libosmesa6'])
    if ctypes.util.find_library('OSMesa') is None:raise ValueError('OSMesa unavailable')
    metadata=json.loads((package/'cold_inputs/environment_metadata.json').read_bytes())
    versions=dict(metadata['versions'],torch='2.10.0+cu128',torchvision='0.25.0+cu128',lerobot='0.4.4',fsspec='2026.2.0')
    check='import sys,hashlib,importlib.metadata as m;from pathlib import Path;import mujoco;'
    check+='assert sys.version=='+repr(EXACT)+';assert all(m.version(k)==v for k,v in '+repr(versions)+'.items());'
    check+='assert hashlib.sha256((Path(mujoco.__file__).parent/"libmujoco.so.3.3.7").read_bytes()).hexdigest()=='+repr(metadata['mujoco_library_sha256'])
    command([python,'-B','-c',check]);mark('joint_native_imports_not_qualification')
    for name,body in payload['overlay']['files'].items():
        if not name.startswith('research/act_time_kaggle_20261026/'):raise ValueError('Overlay outside new scope')
        raw=body.encode();target=childpath(package,name)
        if hashlib.sha256(raw).hexdigest()!=payload['overlay']['sha256'][name]:raise ValueError('Overlay changed')
        target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        with target.open('xb') as out:out.write(raw)
    config=home/'CONFIG.json';config.write_bytes(payload['config_raw'].encode())
    cap=Path(cfg['provider_cap_evidence']['path']);cap.write_bytes(payload['cap_raw'].encode())
    env['PYTHONPATH']=str(package)
    # Both child preflight and scientific worker inherit the *same absolute* deadline.
    wrapper='import signal,sys,time,runpy;end=float(sys.argv.pop(1));left=end-time.monotonic();assert left>0;'
    wrapper+='signal.signal(signal.SIGALRM,lambda *a:(_ for _ in ()).throw(TimeoutError("Notebook deadline")));'
    wrapper+='signal.setitimer(signal.ITIMER_REAL,left);runpy.run_module("research.act_time_kaggle_20261026.revision006.worker",run_name="__main__")'
    command([python,'-B','-c',wrapper,str(end),'--config',config,'--admit-environment-only'])
    mark('same_boot_inventory_not_native_qualification')
    command([python,'-B','-c',wrapper,str(end),'--config',config]);mark('worker_returned')
    log.close()
