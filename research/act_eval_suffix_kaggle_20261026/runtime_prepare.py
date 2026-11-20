"""Recover the original public CPython binary packages without system install.

Uses the actual upstream Launchpad build; no version-string or clock changes.
Only interpreter/stdlib checks run. Model/native packages are not imported.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
BUILD='https://launchpad.net/~deadsnakes/+archive/ubuntu/ppa/+build/33806716/+files/'
VERSION='3.13.16-1+noble1'
EXPECTED='3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]'
CHANGES_SHA='3c424cff843105e1524ebc10be22ce5daa859ec4683dc369b1f6bb108dfaf963'
PACKAGES=('python3.13','libpython3.13','libpython3.13-stdlib','python3.13-venv')

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,value):
    with path.open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.write('\n')
def command(argv,seconds=90):
    return subprocess.run(list(map(str,argv)),capture_output=True,text=True,timeout=seconds,check=True)
def linux_path(path):
    if sys.platform=='linux':return str(path)
    return command(['wsl.exe','-d','Ubuntu-24.04','--','wslpath','-a',Path(path).as_posix()]).stdout.strip()
def linux(argv,env=None):
    prefix=[] if sys.platform=='linux' else ['wsl.exe','-d','Ubuntu-24.04','--']
    return command(prefix+['env']+[k+'='+v for k,v in (env or {}).items()]+list(argv))

def prepare(destination):
    destination=Path(destination).resolve();destination.relative_to(ROOT/'.runtime')
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/'runtime').exists():raise FileExistsError('Preserve existing extracted runtime; verify instead of replay')
    packages=destination/'packages';packages.mkdir(exist_ok=True)
    changes=destination/'python3.13_amd64.changes'
    if not changes.exists():
        command(['curl.exe' if sys.platform=='win32' else 'curl','-L','--fail','--silent','--show-error',
                 '--connect-timeout','10','--max-time','60',BUILD+'python3.13_'+VERSION+'_amd64.changes','-o',str(changes)])
    if sha(changes)!=CHANGES_SHA:raise ValueError('Pinned original build checksum manifest changed')
    rows={};active=False
    for line in changes.read_text().splitlines():
        if line=='Checksums-Sha256:':active=True;continue
        if active and not line.startswith(' '):break
        if active:
            digest,size,name=line.split();rows[name]=dict(sha256=digest,bytes=int(size))
    inventory={}
    for package in PACKAGES:
        name=package+'_'+VERSION+'_amd64.deb';expected=rows[name];path=packages/name
        if path.exists() and (path.stat().st_size!=expected['bytes'] or sha(path)!=expected['sha256']):
            retained=path.with_suffix(path.suffix+'.partial001')
            if retained.exists():raise FileExistsError('Inspect retained failed download before further attempt')
            path.rename(retained)
        if not path.exists():
            command(['curl.exe' if sys.platform=='win32' else 'curl','-L','--fail','--silent','--show-error',
                     '--connect-timeout','10','--max-time','75',BUILD+name,'-o',str(path)])
        if path.stat().st_size!=expected['bytes'] or sha(path)!=expected['sha256']:
            raise ValueError('Public binary differs from build checksum: '+name)
        inventory[name]=dict(expected,url=BUILD+name)
    save(destination/'PACKAGE_INDEX.json',inventory)
    return extract_verified(destination)

def extract_verified(destination):
    destination=Path(destination).resolve();destination.relative_to(ROOT/'.runtime')
    packages=destination/'packages';inventory=json.loads((destination/'PACKAGE_INDEX.json').read_text())
    for name,row in inventory.items():
        if sha(packages/name)!=row['sha256'] or (packages/name).stat().st_size!=row['bytes']:
            raise ValueError('Retained binary package changed')
    changes=destination/'python3.13_amd64.changes'
    if sha(changes)!=CHANGES_SHA:raise ValueError('Pinned original build checksum manifest changed')
    expected_rows={}
    section=changes.read_text().split('Checksums-Sha256:\n',1)[1].split('\nFiles:',1)[0]
    for line in section.splitlines():
        if not line.startswith(' '):break
        digest,size,name=line.split();expected_rows[name]=dict(sha256=digest,bytes=int(size),url=BUILD+name)
    if inventory!={name:expected_rows[name] for name in [p+'_'+VERSION+'_amd64.deb' for p in PACKAGES]}:
        raise ValueError('Retained package index differs from original published checksums')
    target=destination/'runtime'
    if target.exists() and any(target.iterdir()):raise FileExistsError('Preserve extracted runtime')
    target.mkdir(exist_ok=True);target_linux=linux_path(target)
    for name in inventory:
        linux(['dpkg-deb','--extract',linux_path(packages/name),target_linux])
    python=target_linux+'/usr/bin/python3.13'
    env={'PYTHONHOME':target_linux+'/usr','LD_LIBRARY_PATH':target_linux+'/usr/lib/x86_64-linux-gnu',
         'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1'}
    code="import sys,json,sysconfig,ssl,sqlite3,lzma,bz2,ctypes,venv;print(json.dumps(dict(python=sys.version,executable=sys.executable,platform=sys.platform,soabi=sysconfig.get_config_var('SOABI'),ssl=ssl.OPENSSL_VERSION,scientific_calls=0)))"
    result=linux([python,'-B','-s','-c',code],env)
    identity=json.loads(result.stdout.strip());save(destination/'INTERPRETER_IDENTITY.json',identity)
    if identity['python']!=EXPECTED or identity['platform']!='linux':
        raise ValueError('Actual recovered interpreter differs from original native metadata')
    # Prove venv creation uses the recovered binary without installing packages.
    venv=destination/'venv_probe';venv_linux=linux_path(venv)
    linux([python,'-B','-m','venv','--without-pip',venv_linux],env)
    clean=dict(env);clean.pop('PYTHONHOME')
    result=linux([venv_linux+'/bin/python','-B','-s','-c',code],clean)
    venv_identity=json.loads(result.stdout.strip());save(destination/'VENV_IDENTITY.json',venv_identity)
    if venv_identity['python']!=EXPECTED:raise ValueError('Venv interpreter identity differs')
    report=dict(status='EXACT_ORIGINAL_PYTHON_BINARY_RECOVERED_LOCAL_WSL_NOT_KAGGLE_ADMISSION',
        expected_python=EXPECTED,identity=identity,venv_identity=venv_identity,packages=inventory,
        changes_sha256=sha(changes),binary_sha256=sha(target/'usr/bin/python3.13'),
        installed_globally=False,version_metadata_modified=False,model_calls=0,native_calls=0,
        qualification_calls=0,cloud_gpu_calls=0,download_bytes=sum(v['bytes'] for v in inventory.values()),
        limitations=['Kaggle Linux shared-library compatibility remains untested.',
        'Original wheelhouses, OSMesa/libmujoco identity and full joint environment remain to be restored.',
        'Qualification consumption and private persistence remain separate unresolved requirements.'])
    save(destination/'RUNTIME_READY.json',report);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True);a=p.parse_args()
    print(json.dumps(prepare(a.destination),indent=2))
