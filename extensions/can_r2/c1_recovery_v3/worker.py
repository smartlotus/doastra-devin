"""Fixed-version environment packaging only; never import native simulation."""
from pathlib import Path
import email.parser
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
import zipfile

BASE=Path('/content/doastra_can_c1_recovery_v3')
START=time.monotonic()


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def write(path,value):
    with path.open('x') as f:
        json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())


def main():
    c=json.loads((BASE/'CONTRACT.json').read_text())
    assert sha(BASE/'CONTRACT.json')==os.environ['CAN_C1_CONTRACT_SHA256']
    assert c['native_allowed'] is False and c['status']=='FROZEN_C1_ENV_PREPARATION'
    assert sys.version_info[:3]==(3,13,16) and platform.machine()=='x86_64'
    assert platform.system()=='Linux' and platform.libc_ver()==('glibc','2.39')
    for name,h in c['uploaded_inputs'].items():assert sha(BASE/name)==h
    assert os.path.ismount('/content/drive') and Path('/content/drive/MyDrive').is_dir(), 'Drive must be mounted before preparation'
    spec=importlib.util.spec_from_file_location('can_environment_support',BASE/'support.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.BASE=BASE;m.RUN=BASE/'run';m.RUN.mkdir();m.START=START;m.STAGES=[];m.RX0=m.rx()
    last_disk_check=[0.0]
    def guard():
        assert time.monotonic()-START<c['resources']['preparation_seconds'], 'Preparation cap'
        assert time.time()<c['prepare_deadline_epoch'], 'Closeout reserve'
        assert m.rx()-m.RX0<c['resources']['network_bytes']-32*1024**2, 'Network reserve'
        assert not (BASE/'STOP').exists(), 'Scoped STOP'
        assert shutil.disk_usage(BASE).free>8*1024**3, 'Disk floor'
        if time.monotonic()-last_disk_check[0]>5:
            assert sum(p.lstat().st_size for p in BASE.rglob('*') if p.is_file())<c['resources']['retained_bytes'], 'Actual retained cap'
            last_disk_check[0]=time.monotonic()
    m.guard=guard
    def alarm(*_):raise TimeoutError('Finite preparation alarm')
    signal.signal(signal.SIGALRM,alarm);signal.alarm(c['resources']['preparation_seconds'])
    write(m.RUN/'STARTED.json',dict(epoch=time.time(),pid=os.getpid(),proc_start_ticks=int(Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19]),native_calls=0))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PIP_DISABLE_PIP_VERSION_CHECK='1',PIP_NO_CACHE_DIR='1',PIP_CONFIG_FILE='/dev/null',TMPDIR=str(BASE/'tmp'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAX_JOBS='1')
    try:
        for name in ('tmp','wheelhouse','sources'):(BASE/name).mkdir()
        wheels=BASE/'wheelhouse'
        m.command([sys.executable,'-B','-m','pip','download','--index-url','https://pypi.org/simple','--only-binary=:all:','--no-deps','--require-hashes','--dest',str(wheels),'-r',str(BASE/'requirements_binary.lock')],'download_exact_binary_wheels',env=env)
        m.command([sys.executable,'-B','-m','venv','--without-pip',str(BASE/'venv')],'venv_without_ensurepip',env=env)
        py=str(BASE/'venv/bin/python');pip=[py,'-B','-m','pip']
        m.command([sys.executable,'-B','-m','pip','--python',py,'install','--no-index','--find-links',str(wheels),'pip==25.1.1','setuptools==80.9.0','wheel==0.45.1','packaging==24.2','numpy==2.2.6'],'bootstrap_from_exact_wheels',env=env)
        m.command(pip+['download','--index-url','https://pypi.org/simple','--no-build-isolation','--no-deps','--no-binary=:all:','--require-hashes','--dest',str(BASE/'sources'),'-r',str(BASE/'requirements_source.lock')],'download_fixed_evdev_source',env=env)
        source=BASE/'sources/evdev-2.0.0.tar.gz'
        assert sha(source)=='442fb3f4c8dfc9e61e901133c356220c02d663eca8f34722e0cecdd637eba504'
        m.command(pip+['wheel','--no-deps','--no-build-isolation','--wheel-dir',str(wheels),str(source)],'one_source_build',env=env)
        m.command(pip+['install','--no-index','--find-links',str(wheels),'--no-deps','--require-hashes','-r',str(BASE/'requirements_binary.lock')],'offline_install_exact_binary',env=env)
        evdev=list(wheels.glob('evdev-*.whl'));assert len(evdev)==1
        m.command(pip+['install','--no-index','--no-deps',str(evdev[0])],'install_recorded_local_evdev_build',env=env)
        m.command(pip+['check'],'pip_check',env=env)
        toolchain={}
        for tool in ('gcc','ld'):
            value=subprocess.run([tool,'--version'],capture_output=True,text=True,timeout=10)
            assert value.returncode==0
            toolchain[tool]=value.stdout.splitlines()[0]
        write(m.RUN/'BUILD_TOOLCHAIN.json',dict(platform=platform.platform(),python=sys.version,tools=toolchain,source_sha256=sha(source)))
        installed={d.metadata['Name'].lower().replace('_','-'):d.version for d in importlib.metadata.distributions(path=[str(BASE/'venv/lib/python3.13/site-packages')])}
        assert installed==json.loads((BASE/'EXPECTED_INSTALLED.json').read_text())
        entries=[];seen=set()
        for p in sorted(wheels.glob('*.whl')):
            with zipfile.ZipFile(p) as z:
                names=[n for n in z.namelist() if n.count('/')==1 and n.endswith('.dist-info/METADATA')];assert len(names)==1
                meta=email.parser.BytesParser().parsebytes(z.read(names[0]))
            name=meta['Name'].lower().replace('_','-');assert name not in seen and installed[name]==meta['Version']
            seen.add(name);entries.append(dict(name=name,version=meta['Version'],filename=p.name,bytes=p.stat().st_size,sha256=sha(p)))
        assert seen==set(installed)
        write(m.RUN/'WHEEL_LOCK.json',dict(installed=installed,wheels=entries,evdev_source_sha256=sha(source),new_build_identity_not_assumed_equal_to_prior=True))
        libraries=m.library_facts(env);write(m.RUN/'OSMESA_STATIC.json',libraries)
        guard()
        ledger={name:sum(p.lstat().st_size for p in (BASE/name).rglob('*') if p.is_file()) for name in ('wheelhouse','sources','venv','tmp','debs','system_prefix','run') if (BASE/name).exists()}
        write(m.RUN/'DISK_BEFORE_ARCHIVE.json',ledger)
        assert ledger['wheelhouse']<=362*1024**2 and ledger['sources']<=1024**2
        assert ledger.get('debs',0)+ledger.get('system_prefix',0)<=256*1024**2
        assert ledger.get('tmp',0)+ledger.get('run',0)<=64*1024**2
        # All venv subprocesses have exited. Remove only this isolated, proven
        # path after preserving exact package/build/linkage facts; archive wheels.
        venv=(BASE/'venv').resolve();assert venv.parent==BASE.resolve() and venv.name=='venv'
        shutil.rmtree(venv)
        write(m.RUN/'CLOSED_VENV_REMOVAL.json',dict(path=str(venv),reason='Prevent co-resident unpacked environment and archive',all_owned_subprocesses_waited=True,epoch=time.time()))
        directories=[wheels,BASE/'sources',BASE/'debs',BASE/'system_prefix',m.RUN]
        files=[BASE/name for name in c['uploaded_inputs']]+[BASE/'CONTRACT.json']
        projected=sum(p.stat().st_size for d in directories if d.exists() for p in d.rglob('*') if p.is_file())+sum(p.stat().st_size for p in files)
        retained=sum(p.lstat().st_size for p in BASE.rglob('*') if p.is_file())
        assert retained+projected+4*1024**2<c['resources']['retained_bytes'], 'Archive would exceed retained cap'
        archive=BASE/'ENVIRONMENT.tar'
        with tarfile.open(archive,'x') as t:
            for p in directories+files:
                if p.exists():t.add(p,arcname=p.relative_to(BASE).as_posix())
        guard()
        result=dict(status='ENVIRONMENT_PACKAGED_STATIC_ONLY',epoch=time.time(),elapsed_seconds=time.monotonic()-START,archive=dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive)),stages=m.STAGES,native_calls=0,native_admitted=False,drive_commit='PENDING_REQUIRED')
    except BaseException as exc:
        result=dict(status='ENVIRONMENT_PREPARATION_FAILED_CLOSED',epoch=time.time(),elapsed_seconds=time.monotonic()-START,error=str(exc),traceback=traceback.format_exc(),stages=m.STAGES,native_calls=0,native_admitted=False)
    finally:signal.alarm(0)
    write(m.RUN/'FINAL_RESULT.json',result)
    def sync_guard():
        assert time.time()<c['sync_deadline_epoch'], 'Synchronization reserve exhausted'
        assert m.rx()-m.RX0<c['resources']['network_bytes'], 'Total receive cap'
    m.guard=sync_guard
    try:
        m.command([sys.executable,'-B',str(BASE/'persist.py')],'persist_final_artifacts',env=env)
    except BaseException as exc:
        write(m.RUN/'SYNC_FAILURE.json',dict(epoch=time.time(),error=str(exc),environment_drive_committed=False))
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
