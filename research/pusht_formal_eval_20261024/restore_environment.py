"""Restore both original wheelhouses into one fresh cloud-only environment."""
from pathlib import Path
import ctypes.util
import json
import os
import shutil
import subprocess
import sys
from .ledger import read,durable_new
from research.pusht_dataset192_cloud_20261022.common import unpack,sha

TRAINING_SHA='2827b64e9e1a98e5fdc84c198ede4e617e2e61e396893cbbdcaa98a3b20b8b7f'
NATIVE_SHA='6cf319965ab52bbeb48c49dd918c0f3e9496070478405921738956ec85057378'


def native_lock_without_fsspec(text):
    """Retain training fsspec2026.2.0; preserve both original lock files."""
    import re
    lines=text.replace('\\\n',' ').splitlines();kept=[];removed=[]
    for line in lines:
        stripped=line.strip()
        if re.match(r'^fsspec(?:\[.*?\])?==',stripped,re.I):
            if not re.match(r'^fsspec==2026\.9\.0(?:\s|$)',stripped,re.I):raise ValueError('Unexpected native fsspec lock')
            removed.append(line)
        else:kept.append(line)
    if len(removed)!=1:raise ValueError('Expected exactly the conflicting native fsspec pin')
    return '\n'.join(kept)+'\n'


def install_command(python,training):
    return [sys.executable,'-m','pip','--python',str(python),'install','--no-index','--require-hashes',
            '--find-links',str(training/'wheels'),'-r',str(training/'linux_requirements.lock')]


def native_command(python,native,derived_lock):
    return [sys.executable,'-m','pip','--python',str(python),'install','--no-index','--no-deps','--require-hashes',
            '--find-links',str(native),'-r',str(derived_lock)]


def restore(base,training_ref,native_ref,metadata,archive_metadata,get,stop):
    """get must perform existing provider full-SHA GET with credential boundaries."""
    base=Path(base).resolve()
    if sys.platform!='linux' or sys.version!=metadata['python']:
        raise ValueError('Exact original cloud Python required before restore')
    if (training_ref['sha256']!=TRAINING_SHA or training_ref['bytes']!=4531578880
            or native_ref['sha256']!=NATIVE_SHA or native_ref['bytes']!=34088960
            or archive_metadata['sha256']!=NATIVE_SHA):
        raise ValueError('Original environment references differ')
    if shutil.disk_usage(base).free<3*(training_ref['bytes']+native_ref['bytes'])+8*1024**3:
        raise ValueError('Insufficient actual cloud restore storage')
    target=base/'joint_environment';target.mkdir(exist_ok=False)
    for name,ref in [('training',training_ref),('native',native_ref)]:
        stop();archive=target/(name+'.tar');get(ref,archive)
        if archive.stat().st_size!=ref['bytes'] or sha(archive)!=ref['sha256']:
            raise ValueError('Actual environment archive differs')
        unpack(archive,target/name,ref['bytes'])
    native=target/'native';training=target/'training'
    if sha(native/'manifest.json')!=archive_metadata['manifest_sha256']:
        raise ValueError('Original native wheel manifest differs')
    for row in read(native/'manifest.json')['assets']:
        path=(native/row['path']).resolve();path.relative_to(native)
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
            raise ValueError('Original native wheel or lock differs')
    env=dict(os.environ,MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',PYTHONDONTWRITEBYTECODE='1')
    python=target/'venv/bin/python'
    with (target/'install.log').open('xb') as log:
        def command(argv):
            stop();subprocess.run(list(map(str,argv)),check=True,stdout=log,stderr=subprocess.STDOUT,env=env)
        command([sys.executable,'-m','venv','--without-pip',target/'venv'])
        command(install_command(python,training))
        check_fsspec=[python,'-c',"import importlib.metadata as m;assert m.version('fsspec')=='2026.2.0'"]
        command(check_fsspec)
        derived=target/'native_compatible.lock'
        with derived.open('x',encoding='utf-8') as stream:
            stream.write(native_lock_without_fsspec((native/'requirements.lock').read_text()))
        command(native_command(python,native,derived))
        command(check_fsspec)
        command([sys.executable,'-m','pip','--python',python,'check'])
        if ctypes.util.find_library('OSMesa') is None:
            command(['apt-get','update','-qq'])
            command(['apt-get','install','-y','--no-install-recommends','libosmesa6'])
        if ctypes.util.find_library('OSMesa') is None:raise ValueError('Actual OSMesa library unavailable')
        expected=dict(metadata['versions'],torch='2.10.0+cu128',torchvision='0.25.0+cu128',lerobot='0.4.4',fsspec='2026.2.0')
        check=target/'CHECK_ENVIRONMENT.py'
        check.write_text('import sys,json,hashlib,importlib.metadata as md\nfrom pathlib import Path\nimport mujoco\n'
            +'assert sys.version == '+repr(metadata['python'])+'\n'
            +'expected='+repr(expected)+'\nassert all(md.version(k)==v for k,v in expected.items())\n'
            +'assert hashlib.sha256((Path(mujoco.__file__).parent/"libmujoco.so.3.3.7").read_bytes()).hexdigest()=='+repr(metadata['mujoco_library_sha256'])+'\n'
            +'print(json.dumps({"python":sys.version,"versions":expected,"native_calls":0}))\n',encoding='utf8')
        command([python,'-B',check])
    receipt=dict(status='JOINT_OFFLINE_ENVIRONMENT_RESTORED_NOT_NATIVE_QUALIFIED',python=str(python),
                 versions=expected,training_archive_sha256=TRAINING_SHA,native_archive_sha256=NATIVE_SHA,
                 model_constructions=0,native_calls=0)
    durable_new(target/'RESTORED.json',receipt)
    return python,receipt
