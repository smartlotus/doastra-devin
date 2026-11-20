"""Explicit local CPU restore revision; no original supervisor/provider/native entry."""
import argparse
import hashlib
import importlib.metadata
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

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'.runtime/can_kaggle_20261026/runtime010'
REPORT=ROOT/'reports/can_kaggle_20261026/runtime010'
ARCHIVE=ROOT/'.runtime/can_kaggle_20261026/environment_restore006/environment.tar'
MAP=ROOT/'.runtime/can_kaggle_20261026/runtime009/LIBRARY_MAP.json'
CONTRACT=ROOT/'reports/branch3_can_r2_20261020/can_min_path_diag_v4/CPU_PREPARATION_CONTRACT.json'
PEAK=2184867665
HEADROOM=3221225472
THRESHOLD=PEAK+HEADROOM
MAP_SHA='4c607ca2a120c771bedbb08055ed92778b6c4eedd906dadf4424273a0be81fcd'
sys.path.insert(0,str(ROOT/'research/can_kaggle_20261026'))
from runtime_environment import clean_can_environment

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def save(name,value):
    with (REPORT/name).open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')

def capacity(free):
    return dict(free_bytes=free,peak_bytes=PEAK,headroom_bytes=HEADROOM,
                threshold_bytes=THRESHOLD,admitted=free>=THRESHOLD)

def validate_map(mapping,expected):
    rows=mapping['files'];keys=[r['original_path'] for r in rows]
    if len(keys)!=len(set(keys)) or set(keys)!=set(expected):raise ValueError('Library map keys changed')
    for row in rows:
        frozen=expected[row['original_path']];p=Path(row['mapped_path'])
        if {k:row[k] for k in ('bytes','sha256')}!=frozen:raise ValueError('Library identity changed')
        if p.stat().st_size!=frozen['bytes'] or sha(p)!=frozen['sha256']:raise ValueError('Mapped library bytes differ')
    return {r['original_path']:r['mapped_path'] for r in rows}

def preflight():
    if sys.platform!='linux':raise ValueError('Use existing Ubuntu WSL')
    if sha(MAP)!=MAP_SHA:raise ValueError('Map revision changed')
    if sha(CONTRACT)!='913c8494d02fedf84d3cf5d4f3e942fcb697cd56e4ca1bd1570bae1f7365df3d':raise ValueError('Original contract changed')
    if ARCHIVE.stat().st_size!=365117440 or sha(ARCHIVE)!='db1accf72b29bcec5a89008f8d3edd48170f17a1b479070d34664e05400b9db2':raise ValueError('Original archive differs')
    with tarfile.open(ARCHIVE,'r:') as tar:
        libraries=json.load(tar.extractfile('run/OSMESA_STATIC.json'))
    mapping=validate_map(json.loads(MAP.read_text()),libraries['files'])
    result=dict(revision='CAN_LOCAL_CPU_RESTORE_010',capacity=capacity(shutil.disk_usage(BASE).free),
        library_map_sha256=MAP_SHA,libraries_verified=len(mapping),contract_sha256=sha(CONTRACT),
        archive_sha256=sha(ARCHIVE),map_only_path_revision=True,science_admission=False)
    save('PREFLIGHT_'+str(time.time_ns())+'.json',result)
    return result,mapping

def extract(tar,target,guard):
    members=tar.getmembers();names=[m.name for m in members]
    if len(names)!=len(set(names)):raise ValueError('Duplicate member')
    for member in members:
        if Path(member.name).is_absolute() or '..' in Path(member.name).parts:raise ValueError('Unsafe member')
        safe=tarfile.data_filter(member,str(target))
        if safe is None:raise ValueError('Filtered member')
        guard()
        if member.isfile():
            dest=target/member.name;dest.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as inp,dest.open('xb') as out:
                remaining=member.size
                while remaining:
                    guard();block=inp.read(min(1024**2,remaining))
                    if not block:raise ValueError('Truncated member')
                    out.write(block);remaining-=len(block)
        else:tar.extract(safe,target,filter='data')

def restore(mapping):
    if sys.version_info[:3]!=(3,13,16) or platform.machine()!='x86_64' or platform.libc_ver()!=('glibc','2.39'):raise ValueError('Fixed platform differs')
    deadline=time.monotonic()+1800
    def guard():
        state=capacity(shutil.disk_usage(BASE).free)
        if (BASE/'STOP').exists():raise RuntimeError('STOP')
        if time.monotonic()>deadline:raise TimeoutError('Local restore1800s')
        if not state['admitted']:
            save('CAPACITY_DENIED_'+str(time.time_ns())+'.json',state)
            raise OSError('Original peak+3GiB realtime guard')
    guard();work=BASE/'work';work.mkdir();cache=work/'cache';cache.mkdir()
    envroot=work/'environment';venv=work/'venv';inputs=work/'inputs'
    env=dict(os.environ,PIP_NO_INDEX='1',PIP_NO_CACHE_DIR='1',PIP_CONFIG_FILE='/dev/null',
             PIP_DISABLE_PIP_VERSION_CHECK='1',PYTHONDONTWRITEBYTECODE='1',
             PYTHONNOUSERSITE='1',TMPDIR=str(cache),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    def command(args,name):
        guard()
        with (cache/(name+'.log')).open('xb') as log:
            child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            try:
                while child.poll() is None:guard();time.sleep(.25)
                if child.returncode:raise RuntimeError(name+' exit '+str(child.returncode))
            finally:
                if child.poll() is None:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)
        guard()
    with tarfile.open(ARCHIVE,'r:') as tar:extract(tar,envroot,guard)
    lock=json.loads((envroot/'run/WHEEL_LOCK.json').read_text())
    for row in lock['wheels']:
        p=envroot/'wheelhouse'/row['filename']
        if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError('Wheel differs')
    req=cache/'requirements.lock'
    req.write_text(''.join(r['name']+'=='+r['version']+' --hash=sha256:'+r['sha256']+'\n' for r in lock['wheels']))
    command([sys.executable,'-B','-m','venv','--without-pip',str(venv)],'venv')
    command([sys.executable,'-B','-m','pip','--python',str(venv/'bin/python'),'install','--no-index','--no-deps','--no-compile','--require-hashes','--find-links',str(envroot/'wheelhouse'),'-r',str(req)],'install')
    command([str(venv/'bin/python'),'-B','-m','pip','check'],'pip_check')
    site=venv/'lib/python3.13/site-packages'
    installed={d.metadata['Name'].lower().replace('_','-'):d.version for d in importlib.metadata.distributions(path=[str(site)])}
    if installed!=lock['installed']:raise ValueError('Installed package identities differ')
    contract=json.loads(CONTRACT.read_text())
    for rel,expected in contract['installed_source_files'].items():
        if sha(site/rel)!=expected:raise ValueError('Installed source differs: '+rel)
    with tarfile.open(envroot/'inputs.tar.gz') as tar:extract(tar,inputs,guard)
    for rel,row in contract['input_files'].items():
        if sha(inputs/rel)!=row['sha256']:raise ValueError('Input differs')
    validate_map(json.loads(MAP.read_text()),json.loads((envroot/'run/OSMESA_STATIC.json').read_text())['files'])
    guard()
    save('ACCEPTANCE.json',dict(status='LOCAL_CPU_RESTORE_PASS_NO_SCIENCE_ADMISSION',
        packages=installed,source_files_verified=len(contract['installed_source_files']),
        input_files_verified=len(contract['input_files']),library_map=mapping,map_sha256=MAP_SHA,
        native_calls=0,model_calls=0,qualification_updates=0,python=sys.version))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');parser.add_argument('--child',action='store_true',help=argparse.SUPPRESS);args=parser.parse_args()
    result,mapping=preflight()
    if not result['capacity']['admitted']:
        print(json.dumps(dict(status='CAPACITY_DENIED_NO_INSTALL',**result['capacity'])));return 3
    if not args.execute:print('PREFLIGHT_PASS_NOT_EXECUTED');return 0
    if args.child:
        try:restore(mapping)
        except Exception as exc:
            save('FAILURE_'+str(time.time_ns())+'.json',dict(type=type(exc).__name__,message=str(exc),partial_retained=True));raise
        return 0
    if (BASE/'work').exists():raise RuntimeError('Existing attempt retained; no automatic replay')
    integration=ROOT/'.runtime/act_eval_suffix_kaggle_20261026/integration001'
    env=clean_can_environment(integration/'runtime',Path(__file__).parent,os.environ)
    env['LD_LIBRARY_PATH']=str(MAP.parent/'lib')+':'+env['LD_LIBRARY_PATH']
    argv=[str(integration/'bootstrap_venv/bin/python'),'-B',str(Path(__file__).resolve()),'--execute','--child']
    completed=subprocess.run(argv,env=env)
    return completed.returncode

if __name__=='__main__':raise SystemExit(main())
