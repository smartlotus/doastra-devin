"""Prepare only the new mainline CPU producer environment; no episodes yet."""
from pathlib import Path, PurePosixPath
import ctypes.util
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

ROOT=Path('/content/pusht_round2_20261020_v1')
ARCHIVE=Path('/content/pusht_round2_producer_v1.tar')
EXPECTED='afceb9087fe81e2940775efb41f680cf02a60d8a0e558eafcfd760106058757e'


def execute(command,name,timeout):
    log=ROOT/(name+'.log')
    with log.open('x') as out:
        result=subprocess.run(command,stdout=out,stderr=subprocess.STDOUT,timeout=timeout,
                 env=dict(os.environ,PIP_CACHE_DIR=str(ROOT/'pip_cache'),PYTHONDONTWRITEBYTECODE='1',
                          DEBIAN_FRONTEND='noninteractive'))
    if result.returncode:
        print(log.read_text()[-4000:],flush=True)
        raise RuntimeError('Preparation command failed: '+name)


def main():
    if ROOT.exists(): raise FileExistsError('Inspect existing new producer preparation; no automatic retry')
    if sys.platform!='linux' or sys.version_info[:2]!=(3,13): raise RuntimeError('Expected observed Linux Python3.13')
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()!=EXPECTED: raise ValueError('New producer package changed')
    ROOT.mkdir();package=ROOT/'package';package.mkdir()
    with tarfile.open(ARCHIVE) as archive:
        members=archive.getmembers();seen=set()
        for member in members:
            p=PurePosixPath(member.name)
            if not member.isfile() or p.is_absolute() or '..' in p.parts or '\\' in member.name or ':' in member.name or member.name in seen:
                raise ValueError('Unsafe producer archive')
            seen.add(member.name)
        if sum(m.size for m in members)>64*1024**2: raise ValueError('Producer source-only package cap')
        for member in members:
            destination=package.joinpath(*PurePosixPath(member.name).parts);destination.parent.mkdir(parents=True,exist_ok=True)
            with archive.extractfile(member) as src,destination.open('xb') as dst:shutil.copyfileobj(src,dst)
    print('Preparing isolated MuJoCo3.3.7/NumPy2.2.6 with CPU software rendering; no neural stack.',flush=True)
    venv=ROOT/'venv'
    execute([sys.executable,'-m','venv','--without-pip',str(venv)],'create_venv',60)
    py=venv/'bin/python'
    execute([sys.executable,'-m','pip','--python',str(py),'install','mujoco==3.3.7','numpy==2.2.6','Pillow==11.3.0'],
            'install_native_environment',300)
    if ctypes.util.find_library('OSMesa') is None:
        execute(['apt-get','update','-qq'],'apt_update',180)
        execute(['apt-get','install','-y','--no-install-recommends','libosmesa6'],'install_osmesa',180)
    execute([sys.executable,'-m','pip','--python',str(py),'check'],'pip_check',60)
    script=r'''
import importlib.metadata as md,json,hashlib,sys,platform
from pathlib import Path
import mujoco,numpy
root=Path(sys.argv[1]);package=root/'package'
sys.path.insert(0,str(package))
from pusht_r2.worker import verify_package
c=verify_package(package)
library=Path(mujoco.__file__).parent/'libmujoco.so.3.3.7'
r=dict(status='PREPARED_IMPORT_ONLY_NOT_NATIVE_QUALIFIED',session='pusht-mainline-collect-cpu-20261020',
 role='MAINLINE_PUSHT_NATIVE_COLLECTION_CPU_ONLY',versions={d:md.version(d) for d in ('mujoco','numpy','pillow','PyOpenGL','glfw')},
 python=sys.version,platform=platform.platform(),mujoco_library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
 contract_id=c['contract_id'],model_constructors=0,physics_calls=0,renders=0,formal_updates=0)
(root/'NATIVE_ENVIRONMENT.json').write_text(json.dumps(r,indent=2))
print(json.dumps(r,indent=2))
'''
    execute([str(py),'-B','-c',script,str(ROOT)],'import_and_identity',60)
    print((ROOT/'NATIVE_ENVIRONMENT.json').read_text(),flush=True)


if __name__=='__main__':main()
