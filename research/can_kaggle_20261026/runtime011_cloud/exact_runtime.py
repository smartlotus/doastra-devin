"""Isolated exact-interpreter bootstrap for the unchanged ACT restore entry.

Preparation runs only original Python/venv/pip standard tooling. It never calls
the scientific bootstrap, provider, model, native simulator or qualification.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import zipfile

EXPECTED = '3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]'
BINARY_SHA = 'a35753ccb97941cce1467786cce892e608141f09d717188a3235d4f51a754446'
CHANGES_SHA = '3c424cff843105e1524ebc10be22ce5daa859ec4683dc369b1f6bb108dfaf963'
CPU_RECEIPT_SHA = '207456e1cfce43c89c292a419f9e22908151477c327cce51c2f9563568909891'
TRAINING_MANIFEST_SHA = '008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c'
PACKAGES = ('python3.13','libpython3.13','libpython3.13-stdlib','python3.13-venv')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def save(path,value):
    with Path(path).open('x',encoding='utf8') as stream:
        json.dump(value,stream,indent=2);stream.write('\n')


def clean_environment(runtime, source_root, inherited=None):
    env=dict(os.environ if inherited is None else inherited)
    # Remove inherited Python discovery, preload and library-search pollution.
    for key in list(env):
        if key.startswith('PYTHON') or key in ('LD_PRELOAD','LD_LIBRARY_PATH'):
            env.pop(key)
    env.update(PYTHONPATH=str(Path(source_root).resolve()),PYTHONNOUSERSITE='1',
        PYTHONSAFEPATH='1',PYTHONDONTWRITEBYTECODE='1',PIP_NO_INDEX='1',
        PIP_DISABLE_PIP_VERSION_CHECK='1',HF_HUB_OFFLINE='1',
        LD_LIBRARY_PATH=str(Path(runtime).resolve()/'usr/lib/x86_64-linux-gnu'))
    return env


def audit_sources(cold):
    cold=Path(cold).resolve();config=json.loads((cold/'CONFIG.json').read_text())
    result={}
    for name,expected in config['source_sha256'].items():
        path=(cold/name).resolve();path.relative_to(cold)
        if sha(path)!=expected:raise ValueError('Frozen scientific source differs: '+name)
        if name.endswith('.py'):compile(path.read_bytes(),name,'exec')
        result[name]=expected
    return result


def compatible_tag(tag):
    interpreter,abi,platform=tag.split('-',2)
    python_ok=(interpreter in ('py3','py313') and abi=='none') or (interpreter=='cp313' and abi=='cp313')
    if interpreter.startswith('cp') and abi=='abi3':
        python_ok=interpreter[2:].isdigit() and int(interpreter[2:])<=313
    platform_ok=platform=='any' or ('x86_64' in platform and (platform.startswith('manylinux') or platform=='linux_x86_64'))
    floors=re.findall(r'manylinux_(\d+)_(\d+)',platform)
    return python_ok and platform_ok and all(tuple(map(int,v))<=(2,39) for v in floors)


def audit_wheelhouse(archive):
    """Read real wheel ZIP metadata through seekable tar members, no unpack/install."""
    wheels=[];hooks=[]
    with tarfile.open(archive,'r:') as tar:
        for member in tar.getmembers():
            if not member.name.endswith('.whl'):continue
            with tar.extractfile(member) as stream,zipfile.ZipFile(stream) as wheel:
                meta=next(n for n in wheel.namelist() if n.endswith('.dist-info/WHEEL'))
                tags=[line[5:] for line in wheel.read(meta).decode().splitlines() if line.startswith('Tag: ')]
                if not any(compatible_tag(tag) for tag in tags):raise ValueError('Incompatible wheel ABI: '+member.name)
                wheels.append(dict(name=member.name,bytes=member.size,tags=tags,
                    generic_linux_tag_requires_actual_validation=any(t.endswith('-linux_x86_64') for t in tags)))
                for name in wheel.namelist():
                    if name.endswith('.pth') or Path(name).name in ('sitecustomize.py','usercustomize.py'):
                        hooks.append(dict(wheel=member.name,member=name,text=wheel.read(name).decode('utf8')))
    return dict(archive=str(archive),wheels=wheels,startup_hooks=hooks,
        verification='Actual ZIP metadata and startup hook inspection only; not a new full archive/wheel checksum or runtime import qualification.')


def prepare(assets,destination,cold,cpu_receipt):
    if sys.platform!='linux':raise ValueError('Execute this preparation under existing WSL or Linux')
    assets=Path(assets).resolve();destination=Path(destination).resolve();cold=Path(cold).resolve()
    if sha(cpu_receipt)!=CPU_RECEIPT_SHA:raise ValueError('Original Kaggle CPU receipt differs')
    provider=json.loads(Path(cpu_receipt).read_text())
    if provider['identity']['python']!=EXPECTED or provider['binary_sha256']!=BINARY_SHA:
        raise ValueError('Provider exact interpreter identity differs')
    sources=audit_sources(cold)
    changes=assets/'python3.13_amd64.changes'
    if sha(changes)!=CHANGES_SHA:raise ValueError('Original package checksum manifest differs')
    rows={}
    for line in changes.read_text().split('Checksums-Sha256:\n',1)[1].splitlines():
        if not line.startswith(' '):break
        digest,size,name=line.split();rows[name]=(digest,int(size))
    destination.mkdir(parents=True,exist_ok=False);runtime=destination/'runtime';runtime.mkdir()
    steps=[]
    def command(argv,env=None):
        result=subprocess.run(list(map(str,argv)),env=env,capture_output=True,text=True,timeout=120)
        steps.append(dict(argv=list(map(str,argv)),returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
        save(destination/('STEP_%02d.json'%len(steps)),steps[-1])
        result.check_returncode();return result
    for package in PACKAGES:
        name=package+'_3.13.16-1+noble1_amd64.deb';path=assets/'packages'/name
        if (sha(path),path.stat().st_size)!=rows[name]:raise ValueError('Original DEB differs')
        command(['dpkg-deb','--extract',path,runtime])
    binary=runtime/'usr/bin/python3.13'
    if sha(binary)!=BINARY_SHA:raise ValueError('Original binary differs')
    hook=runtime/'usr/lib/python3.13/sitecustomize.py';packaged_hook=runtime/'etc/python3.13/sitecustomize.py'
    if not hook.is_symlink() or str(hook.readlink())!='/etc/python3.13/sitecustomize.py':
        raise ValueError('Unexpected original sitecustomize layout')
    if packaged_hook.read_bytes()!=b'':raise ValueError('Original packaged no-op hook changed')
    # Only this newly extracted runtime changes; retained source DEBs stay exact.
    hook.unlink();hook.symlink_to('../../../etc/python3.13/sitecustomize.py')
    if hook.resolve()!=packaged_hook.resolve():raise ValueError('Isolated hook escaped runtime')
    env=clean_environment(runtime,cold)
    # Startup will keep original wheelhouse .pth processing, unlike blanket -S.
    venv=destination/'bootstrap_venv'
    command([binary,'-I','-m','venv','--without-pip',venv],env)
    python=venv/'bin/python'
    command([python,'-I','-m','ensurepip','--default-pip'],env)
    code=('import sys,json,site,sysconfig,importlib.metadata,subprocess;'
          'print(json.dumps(dict(python=sys.version,executable=sys.executable,'
          'prefix=sys.prefix,base_prefix=sys.base_prefix,path=sys.path,'
          'soabi=sysconfig.get_config_var("SOABI"),'
          'sitecustomize_file=getattr(sys.modules.get("sitecustomize"),"__file__",None),'
          'user_site_enabled=site.ENABLE_USER_SITE,pip=importlib.metadata.version("pip"))))')
    result=command([python,'-B','-s','-P','-c',code],env);identity=json.loads(result.stdout)
    if identity['python']!=EXPECTED or result.stderr:raise ValueError('Exact startup identity or stderr differs')
    allowed=(runtime.resolve(),venv.resolve(),cold)
    for path in identity['path']:
        if not any(Path(path).resolve().is_relative_to(root) for root in allowed):
            raise ValueError('Host Python search path remains: '+path)
    child_code='import subprocess,sys;subprocess.run([sys.executable,"-B","-c",'+repr(code)+'],check=True)'
    child=command([python,'-B','-c',child_code],env)
    if child.stderr or json.loads(child.stdout)['python']!=EXPECTED:
        raise ValueError('Unchanged descendant argv reintroduced pollution')
    command([python,'-B','-m','pip','--version'],env)
    receipt=dict(status='EXACT_BOOTSTRAP_INTERPRETER_READY_JOINT_ENVIRONMENT_NOT_RESTORED',
        binary_sha256=BINARY_SHA,cpu_receipt_sha256=CPU_RECEIPT_SHA,identity=identity,
        preserved_provider_stderr=provider['steps'][-1]['stderr'],
        hook_revision=dict(original_link='/etc/python3.13/sitecustomize.py',
            replacement_link='../../../etc/python3.13/sitecustomize.py',
            original_packaged_target_sha256=sha(packaged_hook)),
        scientific_sources=sources,source_config_sha256=sha(cold/'CONFIG.json'),
        bootstrap_python=str(python),runtime=str(runtime),source_root=str(cold),
        model_calls=0,native_simulation_calls=0,gpu_calls=0,qualification_calls=0,
        pending=['Original full joint wheelhouse restore and hash checks.',
            'Original package/version/lerobot/libmujoco and OSMesa/precision validation.',
            'Private persistence and consumed-qualification reconciliation; no worker admission.'])
    save(destination/'INTEGRATION.json',receipt)
    # Reviewable construction only: do not invoke the scientific entry here.
    launch=dict(argv=[str(python),'-B','-s','-P','-m','research.act_eval_suffix_20261024.outer_launcher','--base',str(cold)],
        cwd=str(cold),environment_remove=['PYTHON*','LD_PRELOAD','LD_LIBRARY_PATH'],
        environment_set={k:env[k] for k in ('PYTHONPATH','PYTHONNOUSERSITE','PYTHONSAFEPATH','PYTHONDONTWRITEBYTECODE','PIP_NO_INDEX','PIP_DISABLE_PIP_VERSION_CHECK','HF_HUB_OFFLINE','LD_LIBRARY_PATH')},
        status='CONSTRUCTED_NOT_EXECUTED_NOT_ADMITTED',integration_sha256=sha(destination/'INTEGRATION.json'))
    save(destination/'LAUNCH_SPEC.json',launch)
    return receipt


def prepare_transport(destination,training_archive):
    """Install only original requests closure needed before joint restore GETs."""
    destination=Path(destination).resolve()
    integration=json.loads((destination/'INTEGRATION.json').read_text())
    if sha(Path(integration['runtime'])/'usr/bin/python3.13')!=BINARY_SHA:
        raise ValueError('Prepared interpreter changed')
    target=destination/'transport';target.mkdir(exist_ok=False)
    packages={'requests','urllib3','certifi','charset_normalizer','idna'}
    verified=[]
    with tarfile.open(training_archive,'r:') as tar:
        manifest_bytes=tar.extractfile('manifest.json').read()
        if hashlib.sha256(manifest_bytes).hexdigest()!=TRAINING_MANIFEST_SHA:
            raise ValueError('Original training wheelhouse manifest differs')
        manifest=json.loads(manifest_bytes)
        for row in manifest['assets']:
            name=row['relative_path'];package=Path(name).name.split('-',1)[0]
            if package not in packages or not name.endswith('.whl'):continue
            data=tar.extractfile(name).read()
            if len(data)!=row['size_bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:
                raise ValueError('Original bootstrap transport wheel differs')
            path=target/Path(name).name
            with path.open('xb') as stream:stream.write(data)
            verified.append(dict(package=package,path=str(path),sha256=row['sha256'],bytes=len(data)))
    if {row['package'] for row in verified}!=packages or len(verified)!=5:
        raise ValueError('Exact five-package requests bootstrap closure required')
    lock=target/'requirements.lock'
    with lock.open('x') as stream:
        for row in verified:stream.write(row['path']+' --hash=sha256:'+row['sha256']+'\n')
    env=clean_environment(integration['runtime'],integration['source_root'])
    python=integration['bootstrap_python'];steps=[]
    commands=[[python,'-B','-m','pip','install','--no-index','--no-deps','--require-hashes','-r',str(lock)],
        [python,'-B','-m','pip','check'],
        [python,'-B','-c','import sys,requests;import research.act_eval_suffix_20261024.bootstrap;print(sys.version);print(requests.__version__)']]
    for argv in commands:
        result=subprocess.run(argv,env=env,capture_output=True,text=True,timeout=120)
        step=dict(argv=argv,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
        steps.append(step);save(target/('STEP_%02d.json'%len(steps)),step)
        result.check_returncode()
        if 'sitecustomize' in result.stderr:raise ValueError('Host startup hook reappeared')
    result=dict(status='EXACT_INTERPRETER_AND_ORIGINAL_BOOTSTRAP_TRANSPORT_READY_NOT_SCIENTIFIC_ADMISSION',
        integration_sha256=sha(destination/'INTEGRATION.json'),module_sha256=sha(__file__),
        original_training_manifest_sha256=TRAINING_MANIFEST_SHA,verified_wheels=verified,
        scientific_source_hashes=audit_sources(integration['source_root']),
        native_calls=0,model_calls=0,gpu_calls=0,qualification_calls=0,provider_calls=0,
        full_joint_environment_restored=False)
    save(destination/'TRANSPORT_READY.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('assets','destination','cold','cpu-receipt'):parser.add_argument('--'+key,required=True)
    parser.add_argument('--training-archive',required=True)
    args=parser.parse_args()
    prepare(args.assets,args.destination,args.cold,args.cpu_receipt)
    print(json.dumps(prepare_transport(args.destination,args.training_archive),indent=2))
