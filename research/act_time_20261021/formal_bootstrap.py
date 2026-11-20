"""Standalone cloud staging for formal36. Imported without network/model side effects."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile


def read(path):return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,allow_nan=False);f.flush();os.fsync(f.fileno())


def inside(root,name):
    path=(Path(root)/name).resolve();path.relative_to(Path(root).resolve())
    if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Relative stage path required')
    return path


def extract(archive,target,maximum):
    target=Path(target);target.mkdir(parents=True,exist_ok=False)
    with tarfile.open(archive) as tf:
        members=tf.getmembers()
        if sum(m.size for m in members)>maximum:raise ValueError('Stage archive exceeds frozen capacity')
        for m in members:
            if not (m.isfile() or m.isdir()) or m.issym() or m.islnk():raise ValueError('Unsafe stage member')
            p=inside(target,m.name)
            if m.isdir():p.mkdir(parents=True,exist_ok=True)
            else:
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as out:shutil.copyfileobj(tf.extractfile(m),out)


def check_config(cfg):
    if (cfg.get('task_id')!='ACT-TIME-FORMAL36-001' or cfg.get('owner_thread')!='01a15f00-677a-7382-b9ae-2cfbdee04592'
            or cfg.get('status')!='FROZEN_ACT_FORMAL36_READY' or len(cfg.get('contract_sha256',''))!=64):
        raise ValueError('Actual bound formal staging configuration required')
    for blob in cfg['blobs']:
        ref=blob['ref']
        if not ref.get('file_id') or type(ref.get('bytes')) is not int or ref['bytes']<=0 or len(ref.get('sha256',''))!=64:
            raise ValueError('UNBOUND staging provider reference')
    if not cfg['installations']:raise ValueError('Explicit pinned offline environment required')
    if not 120<=cfg['access_exchange']['required_validity_seconds']<=3300:raise ValueError('Actual unit credential margin required')


def run(config_path):
    cfg=read(config_path);check_config(cfg)
    base=Path(config_path).resolve().parent;work=base/'work';work.mkdir(exist_ok=False)
    if sys.platform!='linux' or sys.version_info[:2]!=(3,13):raise ValueError('Pinned cloud Linux CPython3.13 required')
    source=base/'drive_transport.py'
    if sha(source)!=cfg['transport_sha256']:raise ValueError('Frozen Drive transport differs')
    spec=importlib.util.spec_from_file_location('act_formal_boot_drive',source)
    tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
    auth=tr.ShortAuth(base/'private/access.json');api=tr.DriveAPI(auth);store=tr.Store(api,private=work/'private')
    store.bind_namespace(read(base/'NAMESPACE.json'),'act_time')
    def put(path,label):return store.put(path,'act_time',cfg['task_id']+'-'+cfg['notebook_uuid'][:8]+'-'+label,sha(path),path.stat().st_size)
    result=None
    try:
        probe=work/'BOOT_PROBE.json';write(probe,{k:cfg[k] for k in ('task_id','endpoint','notebook_uuid','contract_sha256')})
        write(work/'BOOT_PROBE_PROVIDER.json',put(probe,'bootstrap-probe'))
        for blob in cfg['blobs']:
            if (base/'STOP').exists():raise RuntimeError('STOP during staging')
            target=inside(work,blob['download_path']);target.parent.mkdir(parents=True,exist_ok=True)
            ref=blob['ref']
            with target.open('xb') as f:count=api.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],f)
            if count!=ref['bytes'] or sha(target)!=ref['sha256']:raise ValueError('Actual staging bytes differ')
            if blob.get('extract_to'):extract(target,inside(work,blob['extract_to']),blob['max_unpacked_bytes'])
        for asset in cfg['asset_installs']:
            src=inside(work,asset['source']);dest=inside(work,asset['destination'])
            if sha(src)!=asset['sha256']:raise ValueError('Formal asset bytes differ')
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                if sha(dest)!=asset['sha256']:raise ValueError('Existing scientific asset conflict')
            else:
                with src.open('rb') as i,dest.open('xb') as o:shutil.copyfileobj(i,o)
        package=inside(work,cfg['package_relative']);contract=package/cfg['contract_relative']
        if sha(contract)!=cfg['contract_sha256']:raise ValueError('Staged scientific contract differs')
        subprocess.run([sys.executable,'-m','venv','--without-pip',str(work/'venv')],check=True)
        python=work/'venv/bin/python'
        with (work/'INSTALL.log').open('xb') as log:
            for install in cfg['installations']:
                if (base/'STOP').exists():raise RuntimeError('STOP during environment restore')
                lock=inside(work,install['lock_path'])
                if sha(lock)!=install['lock_sha256']:raise ValueError('Offline dependency lock differs')
                subprocess.run([sys.executable,'-m','pip','--python',str(python),'install','--no-index','--require-hashes',
                    '--find-links',str(inside(work,install['wheels_path'])),'-r',str(lock)],stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run([sys.executable,'-m','pip','--python',str(python),'check'],stdout=log,stderr=subprocess.STDOUT,check=True)
        job=dict(task_id=cfg['task_id'],owner_thread=cfg['owner_thread'],package_root=str(package),
                 output=str(work/'run'),contract_path=cfg['contract_relative'],contract_sha256=cfg['contract_sha256'],
                 transport_path=str(source),transport_sha256=cfg['transport_sha256'],namespace_path=str(base/'NAMESPACE.json'),
                 access_path=str(base/'private/access.json'),remote_base=str(base),access_exchange=cfg['access_exchange'],
                 attempt_id='attempt001',endpoint=cfg['endpoint'],notebook_uuid=cfg['notebook_uuid'])
        write(work/'JOB.json',job)
        env=dict(os.environ,PYTHONPATH=str(package),PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                 MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with (work/'SCIENTIFIC_STDOUT.log').open('xb') as log:
            child=subprocess.run([str(python),'-B','-m','research.act_time_20261021.formal_job','--config',str(work/'JOB.json')],
                                 cwd=package,env=env,stdout=log,stderr=subprocess.STDOUT)
        final=work/'run/attempts/attempt001/FINAL.json'
        if not final.is_file():raise RuntimeError('Scientific child has no durable final receipt')
        result=read(final);result['scientific_exit_code']=child.returncode
    except BaseException as exc:
        result=dict(status='BOOTSTRAP_OR_CHILD_FAILURE',error_type=type(exc).__name__,actual_optimizer_updates='UNKNOWN_NO_CLOSED_RECEIPT')
        # Preserve small staging diagnostics; model/environment objects stay out of result archives.
        import traceback
        write(work/'BOOT_FAILURE.json',dict(error_type=type(exc).__name__,frames=traceback.format_tb(exc.__traceback__)))
        target=base/'bootstrap-failure.tar'
        with tarfile.open(target,'x') as tf:
            for name in ('BOOT_PROBE.json','BOOT_PROBE_PROVIDER.json','BOOT_FAILURE.json','INSTALL.log','SCIENTIFIC_STDOUT.log'):
                p=work/name
                if p.exists():tf.add(p,arcname=name,recursive=False)
        try:result['artifact']=put(target,'bootstrap-failure')
        except BaseException as save:result['persistence_error_type']=type(save).__name__
    finally:write(base/'CLOUD_FINAL.json',result)
    return 0 if result['status'] in ('FORMAL36_COMPLETE','PAUSED_AT_UNIT_BOUNDARY') else 2


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True)
    raise SystemExit(run(p.parse_args().config))
