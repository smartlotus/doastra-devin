"""Continue uncommitted dependency preparation after a known build-tool error."""
from pathlib import Path
import email.parser
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import sys
import tarfile
import time
import traceback
import zipfile

BASE=Path('/content/doastra_can_c1_prepare_v1/dependency_revision')


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def main():
    start=time.monotonic();raw=(BASE/'FINISH_CONTRACT.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=os.environ.get('CAN_C1_CONTRACT_SHA256'):raise RuntimeError('Continuation contract anchor differs')
    c=json.loads(raw)
    for name,h in c['uploaded_inputs'].items():
        if sha(BASE/name)!=h:raise RuntimeError('Preparation source/input drift')
    failed=json.loads((BASE/'run/FINAL_RESULT.json').read_text())
    if failed['status']!='C1_ENV_PREPARATION_FAILED_NO_AUTOMATIC_RETRY' or 'dependency_download exit1' not in failed['error']:raise RuntimeError('Not the registered closed metadata failure')
    spec=importlib.util.spec_from_file_location('fixed_prepare_support',BASE/'env_worker.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.RUN=BASE/'run_buildtools_revision';m.RUN.mkdir();m.START=start;m.RX0=m.rx();m.STAGES=[]
    old_guard=m.guard
    def guard():
        old_guard()
        if time.time()>c['latest_finish_epoch']:raise TimeoutError('Original VM closeout reserve reached')
    m.guard=guard
    def timeout(*_):raise TimeoutError('Remaining cumulative preparation budget reached')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(c['remaining_preparation_cap_seconds'])
    m.write(m.RUN/'STARTED.json',dict(pid=os.getpid(),proc_start_ticks=int(Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19]),epoch=time.time(),parent_failure=failed['status'],prior_active_seconds=c['prior_active_seconds'],mujoco_imports=0))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PIP_DISABLE_PIP_VERSION_CHECK='1',PIP_CONFIG_FILE='/dev/null',PIP_CACHE_DIR=str(BASE/'pip_cache'),TMPDIR=str(BASE/'tmp'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAX_JOBS='1')
    pip=[str(BASE/'venv/bin/python'),'-B','-m','pip'];downloads=BASE/'downloads';wheels=BASE/'wheelhouse'
    try:
        m.command(pip+['download','--index-url','https://pypi.org/simple','--dest',str(downloads),'setuptools==80.9.0'],'compatible_buildtool_download',env=env)
        m.command(pip+['install','--no-index','--find-links',str(downloads),'setuptools==80.9.0'],'compatible_buildtool_install',env=env)
        m.command(pip+['download','--index-url','https://pypi.org/simple','--no-build-isolation','--dest',str(downloads),'-r',str(BASE/'requirements.in')],'dependency_download',env=env)
        m.write(m.RUN/'DOWNLOADED_SOURCES.json',{p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in downloads.iterdir() if p.is_file()})
        for name,h in c['required_distribution_sha256'].items():
            found=[p for p in downloads.iterdir() if p.name.startswith(name+'-') and p.suffix=='.whl']
            if len(found)!=1 or sha(found[0])!=h:raise RuntimeError('Official target wheel differs')
        for p in downloads.glob('*.whl'):
            if p.name.startswith('setuptools-75.6.0-'):continue
            shutil.copyfile(p,wheels/p.name)
        sources=[p for p in downloads.iterdir() if p.is_file() and not p.name.endswith('.whl')]
        if len(sources)>3:raise RuntimeError('Source build cap3')
        for i,p in enumerate(sources):m.command(pip+['wheel','--no-deps','--no-build-isolation','--wheel-dir',str(wheels),str(p)],'source_build_'+str(i),env=env)
        m.command(pip+['install','--no-index','--find-links',str(wheels),'-r',str(BASE/'requirements.in')],'offline_install',env=env)
        m.command(pip+['check'],'pip_check',env=env)
        entries=[];seen=set();lock=[]
        for p in sorted(wheels.glob('*.whl')):
            with zipfile.ZipFile(p) as z:
                names=[n for n in z.namelist() if n.count('/')==1 and n.endswith('.dist-info/METADATA')];assert len(names)==1
                meta=email.parser.BytesParser().parsebytes(z.read(names[0]));name=meta['Name'];version=meta['Version']
            normalized=name.lower().replace('_','-')
            if normalized in seen or normalized in ('torch','torchvision','lerobot','transformers','tensorflow'):raise RuntimeError('Duplicate/forbidden distribution')
            seen.add(normalized);h=sha(p);lock.append(name+'=='+version+' --hash=sha256:'+h);entries.append(dict(name=name,version=version,filename=p.name,bytes=p.stat().st_size,sha256=h))
        m.write(m.RUN/'WHEEL_LOCK.json',entries);(BASE/'requirements.lock').open('x').write('\n'.join(lock)+'\n')
        libraries=m.library_facts(env);m.write(m.RUN/'OSMESA_STATIC.json',libraries)
        site=BASE/'venv/lib/python3.13/site-packages/robosuite';reference=m.RUN/'source_reference';reference.mkdir()
        for rel in ('__init__.py','environments/base.py','environments/robot_env.py','environments/manipulation/pick_place.py','utils/binding_utils.py','robots/robot.py','controllers/parts/arm/osc.py','models/grippers/panda_gripper.py'):
            dst=reference/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(site/rel,dst)
        archive=BASE/'NATIVE_ENVIRONMENT.tar'
        with tarfile.open(archive,'x') as tar:
            for directory in (wheels,BASE/'debs',BASE/'system_prefix'):
                if directory.exists():tar.add(directory,arcname=directory.name)
            for name in ('requirements.in','requirements.lock','CONTRACT.json','FINISH_CONTRACT.json','inputs.tar.gz'):tar.add(BASE/name,arcname=name)
        guard();retained=sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file())
        if retained>2*1024**3:raise RuntimeError('Retained artifact2GiB cap')
        result=dict(status='ENVIRONMENT_LOCKED_STATIC_OSMESA_NO_NATIVE_IMPORT',epoch=time.time(),elapsed_seconds=time.monotonic()-start,cumulative_active_seconds=c['prior_active_seconds']+time.monotonic()-start,vm_rx_bytes_upperbound=m.rx()-m.RX0,retained_bytes=retained,wheel_count=len(entries),stages=m.STAGES,archive=dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive)),mujoco_imports=int('mujoco' in sys.modules),model_compiles=0,physics=0,renders=0,optimizer_updates=0,native_admitted=False)
    except BaseException as exc:
        result=dict(status='C1_ENV_PREPARATION_FAILED_NO_AUTOMATIC_RETRY',epoch=time.time(),elapsed_seconds=time.monotonic()-start,error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),stages=m.STAGES,mujoco_imports=int('mujoco' in sys.modules),native_admitted=False)
    finally:signal.alarm(0)
    m.write(m.RUN/'FINAL_RESULT.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
