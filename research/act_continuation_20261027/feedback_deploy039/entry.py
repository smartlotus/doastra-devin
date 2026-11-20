"""One finite deployment of frozen038; original native/model interfaces only."""
import argparse
import ctypes.util
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import sys
import tarfile
import time
import traceback

from research.act_continuation_20261027.cloud026.entry import bounded, read_short, make_api

ROOT=Path(__file__).resolve().parents[3]
REPORT='reports/project_status_20261028/act_feedback038'
PLAN_SHA='9398cd7d119fec2155c76f7447f22f4ab758b8d0a3282740217786a17bb60282'
CATALOG='reports/act_time_kaggle_20261026/revision007_launch/ASSET_CATALOG_001.json'
EXACT='3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]'
CAP=512*1024**2
OUTPUT_PATTERN=re.compile(r'(LOAD_EVENTS\.jsonl|INTENT\.json|ERROR\.json|TERMINAL\.json|INVENTORY\.json|case0[0-5]/(OPEN\.json|INITIAL\.json|RESULT\.json|ERROR\.json|EVENTS\.jsonl|STEPS\.jsonl|observations/[0-9]{6}\.npz))')

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False)
def failure(e):
    return dict(error_type=type(e).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(e.__traceback__)],automatic_replay=False)
def check(p,r):
    if Path(p).is_symlink() or Path(p).stat().st_size!=r['bytes'] or sha(p)!=r['sha256']:raise ValueError('BOUND_BYTES')
def guard(started,stop,limit=895):
    if Path(stop).exists() or time.monotonic()>=started+limit:raise TimeoutError('STOP_OR_ORIGINAL_DEADLINE')
def mount(ref):return Path('/kaggle/input/datasets')/ref

def setup(source,home,started):
    """No native/model calls; exact original runtime and both wheelhouses."""
    from research.act_time_kaggle_20261026.revision007_launch.bootstrap import unpack,childpath
    from research.pusht_formal_eval_20261024.restore_environment import native_lock_without_fsspec
    source=Path(source);home=Path(home);catalog=read(source/CATALOG);stop=home/'STOP'
    env=dict(os.environ,PYTHONNOUSERSITE='1',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    serial=0
    def command(argv,execution_env=None):
        nonlocal serial
        serial+=1
        rc=bounded(list(map(str,argv)),source,execution_env or env,started+890,stop,home/f'setup{serial:02d}.log')
        if rc:raise RuntimeError('ORIGINAL_ENVIRONMENT_COMMAND_FAILED')
    runtime=home/'runtime';runtime.mkdir()
    for name,row in catalog['runtime'].items():
        guard(started,stop);p=childpath(mount('lotus30/act-exact-runtime-cpu001-input'),name);check(p,row)
        if name.endswith('.deb'):command(['dpkg-deb','--extract',p,runtime])
    env['LD_LIBRARY_PATH']=str(runtime/'usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH','')
    exact=runtime/'usr/bin/python3.13';base_env=dict(env,PYTHONHOME=str(runtime/'usr'))
    command([exact,'-B','-c','import sys;assert sys.version=='+repr(EXACT)],base_env)
    command([exact,'-m','venv','--without-pip',home/'venv'],base_env)
    python=home/'venv/bin/python'
    training=mount('lotus30/doastra-original-cp313-environment-20261024-v2')
    from research.kaggle_adapter_20261024.environment import verify_assets
    verify_assets(training,catalog['training_manifest_sha256'])
    command([sys.executable,'-m','pip','--python',python,'install','--no-index','--require-hashes','--find-links',training/'wheels','-r',training/'linux_requirements.lock'])
    api=make_api();ref=catalog['native'];archive=home/'native_wheels.tar';guard(started,stop)
    with archive.open('xb') as f:api.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],f)
    check(archive,ref);native=home/'native_wheels';unpack(archive,native)
    if sha(native/'manifest.json')!=ref['manifest_sha256']:raise ValueError('NATIVE_WHEEL_MANIFEST')
    for row in read(native/'manifest.json')['assets']:
        guard(started,stop);check(childpath(native,row['path']),row)
    lock=home/'native_compatible.lock';lock.write_text(native_lock_without_fsspec((native/'requirements.lock').read_text()))
    command([sys.executable,'-m','pip','--python',python,'install','--no-index','--no-deps','--require-hashes','--find-links',native,'-r',lock])
    command([sys.executable,'-m','pip','--python',python,'check'])
    if ctypes.util.find_library('OSMesa') is None:
        command(['apt-get','update','-qq']);command(['apt-get','install','-y','--no-install-recommends','libosmesa6'])
    if ctypes.util.find_library('OSMesa') is None:raise ValueError('OSMESA_UNAVAILABLE')
    package=home/'native_package';package.mkdir()
    for name,row in catalog['package'].items():
        if not (name.startswith('native/') or name=='cold_inputs/environment_metadata.json'):continue
        guard(started,stop);p=childpath(mount(row['ref']),row['source']);check(p,row)
        target=childpath(package,name);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    metadata=read(package/'cold_inputs/environment_metadata.json')
    versions=dict(metadata['versions'],torch='2.10.0+cu128',torchvision='0.25.0+cu128',lerobot='0.4.4',fsspec='2026.2.0')
    code='import sys,hashlib,importlib.metadata as m;from pathlib import Path;import mujoco;'
    code+='assert sys.version=='+repr(EXACT)+';assert all(m.version(k)==v for k,v in '+repr(versions)+'.items());'
    code+='assert hashlib.sha256((Path(mujoco.__file__).parent/"libmujoco.so.3.3.7").read_bytes()).hexdigest()=='+repr(metadata['mujoco_library_sha256'])
    command([python,'-B','-c',code])
    command([python,'-B','-m',__spec__.name,'restore','--source',source,'--home',home,'--started',started])
    save(home/'ENVIRONMENT.json',dict(status='ORIGINAL_JOINT_IMPORTS_NOT_NATIVE_QUALIFICATION',python=EXACT,versions=versions,native_manifest_sha256=sha(package/'native/MANIFEST.json'),model_calls=0,native_calls=0))
    save(home/'EXEC_ENV.json',{'LD_LIBRARY_PATH':env['LD_LIBRARY_PATH']})

def restore(source,home,started):
    from research.pusht_formal_eval_20261024.restore_model import restore as original_restore
    source=Path(source).resolve();home=Path(home).resolve();stop=home/'STOP'
    mapping=read(source/'reports/project_status_20261028/act_resume_science019/ASSET_MAP001.json')
    common=Path(os.path.commonpath([str(source),str(home)]));payload=home/'payload';(payload/'shared').mkdir(parents=True)
    def get(ref,path):
        guard(started,stop)
        with Path(path).open('xb') as f:make_api().verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],f)
        check(path,ref);guard(started,stop)
    get(mapping['backbone']['provider'],payload/'shared/resnet18-f37072fd.pth')
    shared={k:(source/v['path']).relative_to(common).as_posix() for k,v in mapping['shared'].items()}
    shared['backbone']=(payload/'shared/resnet18-f37072fd.pth').relative_to(common).as_posix()
    training=source/mapping['training']['path'];bindings={}
    for name,item in mapping['models'].items():
        guard(started,stop)
        bindings[name]=original_restore(common,(payload/'models'/name).relative_to(common).as_posix(),source/item['metadata']['model_manifest']['path'],source/item['metadata']['model_provider_ref']['path'],shared,read(training),name,get)
    save(home/'BINDINGS.json',bindings)
    save(home/'INPUTS.json',dict(assets_root=str(common),training=str(training),native_manifest=str(home/'native_package/native/MANIFEST.json')))

def archive_measurement(measurement,destination,started,stop,secret=''):
    """Strict path allowlist, bounded bytes, no cache/checkpoint/log traversal."""
    measurement=Path(measurement);destination=Path(destination)
    files=[];total=0
    for p in sorted(measurement.rglob('*')):
        guard(started,stop,2390)
        if p.is_symlink():raise ValueError('NO_OUTPUT_SYMLINK')
        if not p.is_file():continue
        name=p.relative_to(measurement).as_posix()
        if not OUTPUT_PATTERN.fullmatch(name):raise ValueError('NON_MEASUREMENT_OUTPUT')
        total+=p.stat().st_size
        if total>CAP:raise ValueError('MEASUREMENT_CAP')
        raw=p.read_bytes()
        if secret and secret.encode() in raw:raise ValueError('SECRET_IN_OUTPUT')
        files.append(dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    # USTAR avoids variable PAX headers. Charge actual TAR padding and the
    # complete inventory JSON, plus64KiB for final sanitized closeout receipts.
    tar_bytes=((sum(512+((r['bytes']+511)//512)*512 for r in files)+1024+10239)//10240)*10240
    record=dict(files=files,measurement_bytes=total,archive_bytes=tar_bytes,archive_sha256='0'*64,cap_bytes=CAP,partial_evidence_preserved=True,model_payloads_included=False)
    metadata_bytes=len(json.dumps(record,indent=2,allow_nan=False).encode())
    existing=sum(p.stat().st_size for p in destination.iterdir() if p.is_file())
    if existing+tar_bytes+metadata_bytes+65536>CAP:raise ValueError('ACTUAL_RETURN_OUTPUT_CAP')
    with tarfile.open(destination/'MEASUREMENT.tar','w',format=tarfile.USTAR_FORMAT) as tar:
        for row in files:
            guard(started,stop,2390)
            info=tarfile.TarInfo(row['path']);info.size=row['bytes'];info.mode=0o644;info.mtime=0
            with (measurement/row['path']).open('rb') as f:tar.addfile(info,f)
    if (destination/'MEASUREMENT.tar').stat().st_size!=tar_bytes:raise ValueError('TAR_SIZE_ACCOUNTING')
    record['archive_sha256']=sha(destination/'MEASUREMENT.tar');save(destination/'ARCHIVE.json',record)

def notebook_main(source,scratch,output,environment,started,short_path,short_sha):
    source=Path(source);home=Path(scratch);out=Path(output);home.mkdir(exist_ok=False);out.mkdir(exist_ok=False)
    token='';slot=home/'short.json';status='FAILED'
    save(out/'CLOCK.json',dict(started_monotonic=started,total_seconds=2400,setup_seconds=900,measurement_seconds=900,closeout_seconds=600,plan_sha256=PLAN_SHA))
    env=dict(os.environ,PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',PIP_NO_INDEX='1',CUDA_VISIBLE_DEVICES='0',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',ACT019_SHORT_PATH=str(slot))
    try:
        short=read_short(short_path,short_sha,max(0,started+900-time.monotonic()));token=short['access_token']
        fd=os.open(slot,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'w') as f:json.dump(short,f)
        command=[sys.executable,'-B','-m',__spec__.name,'setup','--source',str(source),'--home',str(home),'--started',str(started)]
        if bounded(command,source,env,started+895,home/'STOP',home/'SETUP.log'):raise RuntimeError('SETUP_FAILED')
        slot.unlink();env.pop('ACT019_SHORT_PATH');env.update(read(home/'EXEC_ENV.json'))
        inputs=read(home/'INPUTS.json')
        argv=[str(home/'venv/bin/python'),'-B','-m','research.act_continuation_20261027.feedback038.collect','--worker','--plan',str(source/REPORT/'PLAN.json'),'--plan-sha256',PLAN_SHA,'--bindings',str(home/'BINDINGS.json'),'--cache',str(home/'cache'),'--output',str(home/'measurement'),'--stop',str(home/'STOP'),'--started',str(started)]
        for k,v in inputs.items():argv+=['--'+k.replace('_','-'),v]
        rc=bounded(argv,source,env,started+1792,home/'STOP',home/'WORKER.log')
        status='WORKER_EXITED' if rc==0 else 'WORKER_FAILED'
    except BaseException as e:save(out/'FAILURE.json',failure(e))
    finally:
        slot.unlink(missing_ok=True)
        try:
            # STOP prevents new science; it must not suppress bounded closeout.
            archive_measurement(home/'measurement',out,started,home/'CLOSEOUT_STOP',token)
            if (home/'ENVIRONMENT.json').is_file():shutil.copyfile(home/'ENVIRONMENT.json',out/'ENVIRONMENT.json')
            for name in ('SETUP_FAILURE.json','RESTORE_FAILURE.json'):
                if (home/name).is_file():shutil.copyfile(home/name,out/name)
            # Logs are excluded: only sanitized exception locations are exported.
        except BaseException as e:status='CLOSEOUT_FAILED';save(out/'CLOSEOUT_FAILURE.json',failure(e))
        save(out/'NOTEBOOK_TERMINAL.json',dict(status=status,elapsed_seconds=time.monotonic()-started,scientific_result_verified=False,provider_release_verified=False,automatic_replay=False))
        if sum(p.stat().st_size for p in out.iterdir() if p.is_file())>CAP:raise ValueError('FINAL_RETURN_CAP')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['setup','restore'])
    p.add_argument('--source',required=True);p.add_argument('--home',required=True);p.add_argument('--started',type=float,required=True)
    a=p.parse_args()
    try:globals()[a.command](a.source,a.home,a.started)
    except BaseException as e:
        save(Path(a.home)/(a.command.upper()+'_FAILURE.json'),failure(e));raise SystemExit(2) from None
