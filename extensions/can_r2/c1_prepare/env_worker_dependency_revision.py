"""Bounded isolated native-environment preparation. Never imports MuJoCo."""
from pathlib import Path
import email.parser
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
import zipfile

BASE=Path('/content/doastra_can_c1_prepare_v1/dependency_revision')
RUN=BASE/'run'
START=time.monotonic()
STAGES=[]


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(v,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())


def rx():
    return sum(int(s.split(':',1)[1].split()[0]) for s in Path('/proc/net/dev').read_text().splitlines()[2:] if ':' in s and s.split(':',1)[0].strip()!='lo')


def guard():
    if time.monotonic()-START>799:raise TimeoutError('Preparation900s cap')
    if rx()-RX0>448*1024**2:raise RuntimeError('VM receive budget reached;64MiB reserve before512MiB cap')
    if shutil.disk_usage(BASE).free<8*1024**3:raise RuntimeError('8GiB disk floor')
    if (BASE/'STOP').exists():raise RuntimeError('Scoped STOP before next preparation work')


def command(args,name,cwd=None,env=None):
    guard();p=None;before=time.monotonic()
    with (RUN/(name+'.log')).open('xb') as f:
        try:
            p=subprocess.Popen(args,cwd=cwd or BASE,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            while True:
                try:code=p.wait(timeout=.5);break
                except subprocess.TimeoutExpired:guard()
            if code:raise RuntimeError(name+' exit'+str(code)+'; see persistent log')
        finally:
            if p is not None and p.poll() is None:
                if os.getpgid(p.pid)==p.pid:os.killpg(p.pid,signal.SIGKILL)
                else:p.kill()
                p.wait(timeout=5)
    STAGES.append(dict(name=name,seconds=time.monotonic()-before,exit_code=code))


def library_facts(env):
    candidates=[Path('/usr/lib/x86_64-linux-gnu/libOSMesa.so.6'),Path('/lib/x86_64-linux-gnu/libOSMesa.so.6')]
    local=BASE/'system_prefix/usr/lib/x86_64-linux-gnu/libOSMesa.so.6'
    if not any(p.exists() for p in candidates):
        # User-prefix extraction of official distro packages, no apt install/update.
        debs=BASE/'debs';debs.mkdir();prefix=BASE/'system_prefix';prefix.mkdir()
        queue=['libosmesa6'];seen=set()
        while queue:
            name=queue.pop(0)
            if name in seen:continue
            if len(seen)>=8:raise RuntimeError('Distro dependency closure cap8')
            seen.add(name)
            meta=subprocess.run(['apt-cache','show',name],capture_output=True,text=True,timeout=15)
            if meta.returncode or not meta.stdout:raise RuntimeError('No cached official distro metadata for '+name)
            block=meta.stdout.split('\n\n')[0];fields={s.split(': ',1)[0]:s.split(': ',1)[1] for s in block.splitlines() if ': ' in s}
            if not {'Version','SHA256','Filename'}<=fields.keys():raise RuntimeError('Distro source/hash metadata incomplete')
            write(RUN/(name+'_APT.json'),fields)
            old=set(debs.glob('*.deb'))
            command(['apt-get','download',name+'='+fields['Version']],name+'_download',cwd=debs,env=env)
            fresh=set(debs.glob('*.deb'))-old
            if len(fresh)!=1:raise RuntimeError('Distro download identity ambiguous')
            deb=fresh.pop()
            if sha(deb)!=fields['SHA256']:raise RuntimeError('Distro package bytes differ')
            command(['dpkg-deb','-x',str(deb),str(prefix)],name+'_extract',env=env)
            for dep in re.findall(r'(lib(?:glapi-mesa|llvm\d+))',fields.get('Depends','')):
                installed=subprocess.run(['dpkg-query','-W','-f=${Status}',dep],capture_output=True,text=True,timeout=10)
                if installed.returncode or 'install ok installed' not in installed.stdout:queue.append(dep)
        candidates.insert(0,local)
    p=next((p.resolve() for p in candidates if p.exists()),None)
    if p is None:raise RuntimeError('OSMesa library unavailable in fixed CPU candidate')
    if local.exists():env['LD_LIBRARY_PATH']=str(local.parent)+':'+env.get('LD_LIBRARY_PATH','')
    check=subprocess.run(['ldd',str(p)],env=env,capture_output=True,text=True,timeout=20)
    if check.returncode or 'not found' in check.stdout:raise RuntimeError('OSMesa linkage incomplete: '+check.stdout)
    links={str(p):dict(bytes=p.stat().st_size,sha256=sha(p))}
    for value in re.findall(r'=> (/\S+) ',check.stdout):
        dep=Path(value).resolve();links[str(dep)]=dict(bytes=dep.stat().st_size,sha256=sha(dep))
    return dict(status='STATIC_LIBRARY_AND_LDD_ONLY_NO_CONTEXT',library=str(p),ldd=check.stdout,files=links,system_packages_changed=False)


def main():
    global RX0
    RUN.mkdir();RX0=rx()
    write(RUN/'STARTED.json',dict(pid=os.getpid(),proc_start_ticks=int(Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19]),epoch=time.time(),mujoco_imports=0))
    def timeout(*_):raise TimeoutError('Preparation900s alarm')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(799)
    try:
        raw=(BASE/'CONTRACT.json').read_bytes();expected=os.environ.get('CAN_C1_CONTRACT_SHA256')
        if hashlib.sha256(raw).hexdigest()!=expected:raise RuntimeError('External preparation contract anchor mismatch')
        c=json.loads(raw)
        if c['status']!='FROZEN_C1_ENV_PREPARATION':raise RuntimeError('Not an environment-only frozen contract')
        if sys.version_info[:3]!=(3,13,16) or platform.machine()!='x86_64' or platform.system()!='Linux':raise RuntimeError('Target interpreter/platform differs')
        if platform.libc_ver()!=('glibc','2.39'):raise RuntimeError('Target glibc identity differs')
        for name,h in c['uploaded_inputs'].items():
            if sha(BASE/name)!=h:raise RuntimeError('Uploaded input differs: '+name)
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PIP_DISABLE_PIP_VERSION_CHECK='1',PIP_CONFIG_FILE='/dev/null',PIP_CACHE_DIR=str(BASE/'pip_cache'),TMPDIR=str(BASE/'tmp'),MAX_JOBS='1')
        Path(env['TMPDIR']).mkdir();downloads=BASE/'downloads';downloads.mkdir();wheels=BASE/'wheelhouse';wheels.mkdir()
        command([sys.executable,'-B','-m','venv','--without-pip',str(BASE/'venv')],'venv_create',env=env)
        py=str(BASE/'venv/bin/python')
        command([sys.executable,'-B','-m','pip','--python',py,'install','--index-url','https://pypi.org/simple','pip==25.1.1'],'pip_bootstrap_existing_base',env=env)
        pip=[py,'-B','-m','pip']
        bootstrap=['pip==25.1.1','setuptools==75.6.0','wheel==0.45.1','packaging==24.2','numpy==2.2.6']
        command(pip+['download','--index-url','https://pypi.org/simple','--dest',str(downloads),*bootstrap],'bootstrap_download',env=env)
        command(pip+['install','--no-index','--find-links',str(downloads),*bootstrap],'bootstrap_install',env=env)
        command(pip+['download','--index-url','https://pypi.org/simple','--no-build-isolation','--dest',str(downloads),'-r',str(BASE/'requirements.in')],'dependency_download',env=env)
        sources={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in downloads.iterdir() if p.is_file()}
        for name,h in c['required_distribution_sha256'].items():
            found=[p for p in downloads.iterdir() if p.name.startswith(name+'-') and p.suffix=='.whl']
            if len(found)!=1 or sha(found[0])!=h:raise RuntimeError('Required official distribution identity differs: '+name)
        write(RUN/'DOWNLOADED_SOURCES.json',sources)
        sdists=[p for p in downloads.iterdir() if p.is_file() and not p.name.endswith('.whl')]
        if len(sdists)>3:raise RuntimeError('At most3 explicit source builds')
        for p in downloads.glob('*.whl'):shutil.copyfile(p,wheels/p.name)
        for i,p in enumerate(sdists):command(pip+['wheel','--no-deps','--no-build-isolation','--wheel-dir',str(wheels),str(p)],'source_build_'+str(i),env=env)
        command(pip+['install','--no-index','--find-links',str(wheels),'-r',str(BASE/'requirements.in')],'offline_install',env=env)
        command(pip+['check'],'pip_check',env=env)
        lock=[];distributions=[]
        for p in sorted(wheels.glob('*.whl')):
            with zipfile.ZipFile(p) as z:
                names=[n for n in z.namelist() if n.count('/')==1 and n.endswith('.dist-info/METADATA')]
                if len(names)!=1:raise RuntimeError('Ambiguous wheel root metadata')
                meta=email.parser.BytesParser().parsebytes(z.read(names[0]));name=meta['Name'];version=meta['Version']
            if name.lower().replace('_','-') in ('torch','torchvision','lerobot','transformers','tensorflow'):raise RuntimeError('Training dependency outside native preparation')
            h=sha(p);lock.append(name+'=='+version+' --hash=sha256:'+h)
            distributions.append(dict(name=name,version=version,filename=p.name,bytes=p.stat().st_size,sha256=h))
        write(RUN/'WHEEL_LOCK.json',distributions)
        (BASE/'requirements.lock').open('x').write('\n'.join(lock)+'\n')
        libs=library_facts(env);write(RUN/'OSMESA_STATIC.json',libs)
        site=BASE/'venv/lib/python3.13/site-packages/robosuite'
        refs=['__init__.py','environments/base.py','environments/robot_env.py','environments/manipulation/pick_place.py','utils/binding_utils.py','robots/robot.py','controllers/parts/arm/osc.py','models/grippers/panda_gripper.py']
        source_dir=RUN/'source_reference';source_dir.mkdir()
        for rel in refs:
            dst=source_dir/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(site/rel,dst)
        archive=BASE/'NATIVE_ENVIRONMENT.tar'
        with tarfile.open(archive,'x') as tar:
            for folder in (wheels,BASE/'debs',BASE/'system_prefix'):
                if folder.exists():tar.add(folder,arcname=folder.name)
            for name in ('requirements.in','requirements.lock','CONTRACT.json','inputs.tar.gz'):tar.add(BASE/name,arcname=name)
        guard();actual_bytes=sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file())
        if actual_bytes>2*1024**3:raise RuntimeError('2GiB retained environment/input cap')
        result=dict(status='ENVIRONMENT_LOCKED_STATIC_OSMESA_NO_NATIVE_IMPORT',epoch=time.time(),python=sys.version,platform=platform.platform(),elapsed_seconds=time.monotonic()-START,vm_rx_bytes_upperbound=rx()-RX0,retained_bytes=actual_bytes,stages=STAGES,wheel_count=len(distributions),source_build_count=len(sdists),archive=dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive)),mujoco_imports=int('mujoco' in sys.modules),model_compiles=0,physics=0,renders=0,optimizer_updates=0,native_admitted=False)
        write(RUN/'FINAL_RESULT.json',result);print(json.dumps(result),flush=True)
    except BaseException as exc:
        result=dict(status='C1_ENV_PREPARATION_FAILED_NO_AUTOMATIC_RETRY',epoch=time.time(),elapsed_seconds=time.monotonic()-START,error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),stages=STAGES,mujoco_imports=int('mujoco' in sys.modules),native_admitted=False)
        write(RUN/'FINAL_RESULT.json',result);print(json.dumps(result),flush=True);raise
    finally:signal.alarm(0)


if __name__=='__main__':main()
