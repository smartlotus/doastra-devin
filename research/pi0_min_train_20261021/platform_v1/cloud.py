"""Standalone future cloud bootstrap; data-unbound configurations refuse all work."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path,PurePosixPath,PureWindowsPath
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2),b''):h.update(chunk)
    return h.hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def unpack(source,dest):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=False)
    with tarfile.open(source) as t:
        for m in t:
            rel=PurePosixPath(m.name)
            if not m.isfile() or rel.is_absolute() or '..' in rel.parts or '\\' in m.name or PureWindowsPath(m.name).drive:
                raise ValueError('Nonportable archive member')
            target=dest.joinpath(*rel.parts);target.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(m) as a,target.open('xb') as b:shutil.copyfileobj(a,b)


def configuration(path):
    c=read(path)
    if c.get('status')!='PUBLIC_ADMITTED_FRESH_RUNTIME' or c.get('data') is None:
        raise ValueError('FORMAL_DATA_UNBOUND_OR_SCOPE_NOT_ADMITTED_NO_EXECUTION')
    # This file is uploaded before package imports exist. Defer schema parsing
    # to the hash-verified packaged consumer; never use generic get for data.
    if c['data']['provider_ref'].get('transport_schema')!='doastra.ordered-tar-shards.v1':
        raise ValueError('UNSUPPORTED_DATA_TRANSPORT_SCHEMA: explicit ordered shards required')
    if c['owner_thread']!='01a15efa-5115-7262-9b5e-9f2796bd831e':raise ValueError('Wrong owner')
    case=read(c['case_path'])
    if (sha(c['case_path'])!=c['case_sha256'] or c['data']!=case['data']
            or c['platform_archive_sha256']!=case['platform']['sha256']
            or c['scientific_contract_sha256']!=case['scientific_contract_sha256']):
        raise ValueError('Exact uploaded case/config binding differs')
    if sha(c['platform_archive'])!=c['platform_archive_sha256']:raise ValueError('Platform archive differs')
    return c


def run(path):
    c=configuration(path)
    if sys.platform!='linux' or sys.version_info[:2]!=(3,13):raise ValueError('Frozen LinuxCP313 required')
    work=Path(c['work']);work.mkdir(exist_ok=False);root=work/'package'
    import psutil
    if shutil.disk_usage(work).free<c['capacity']['min_free_bytes'] or psutil.virtual_memory().available<c['capacity']['min_host_available_bytes']:
        raise RuntimeError('Actual complete-package storage/RAM capacity unavailable')
    unpack(c['platform_archive'],root)
    for name,digest in c['members_sha256'].items():
        if sha(root/name)!=digest:raise ValueError('Platform member differs: '+name)
    access=Path(c['access_path']).resolve()
    if access!=work.parent/'private/access.json':raise ValueError('Only this owned runtime access slot')
    (root/'.private').mkdir(mode=0o700);(root/'.private/access.json').symlink_to(access)
    sys.path.insert(0,str(root))
    from research.pi0_min_train_20261021.storage import Storage
    from research.pi0_min_train_20261021.platform_v1.data_transport import Boundary,restore_dataset
    from research.pi0_min_train_20261021.platform_v1.renewal import worker_event,write as replaceable
    storage=Storage(root);assets=read(root/'SCIENCE_PLATFORM_ASSETS.json')
    renew_binding=dict(endpoint=c['endpoint'],notebook_uuid=c['notebook_uuid'],science_contract_sha256=c['scientific_contract_sha256'])
    def boundary():
        if (root/'STOP').exists():raise RuntimeError('Scoped STOP during preparation')
        if read(access)['expires_at_epoch']<time.time()+1800:
            if not worker_event(root,renew_binding,storage,'phase',minimum=3000):raise RuntimeError('Preparation renewal failed')
    def state(name):replaceable(work/'STATE.json',dict(phase=name,epoch=time.time()),replace=True)
    def get(ref,target):
        boundary()
        with Path(target).open('xb') as f:storage.store.api.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],output=f)
        if sha(target)!=ref['sha256'] or Path(target).stat().st_size!=ref['bytes']:raise ValueError('Provider asset differs')
    def command(argv,label,env=None):
        boundary();state(label)
        with (work/(label+'.log')).open('xb') as log:subprocess.run(list(map(str,argv)),cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    result={};passed=False
    try:
        state('STORAGE_PROBE');probe=root/'bootstrap_probe.json';write(probe,dict(endpoint=c['endpoint']))
        storage.commit(probe,'bootstrap_probe')
        get(assets['environment'],work/'environment.tar');unpack(work/'environment.tar',work/'environment')
        get(assets['environment_support']['supplements'],work/'supplements.tar');unpack(work/'supplements.tar',work/'supplements')
        get(assets['native_additions']['archive'],work/'native.tar');unpack(work/'native.tar',work/'native')
        command([sys.executable,'-m','venv','--without-pip',work/'venv'],'CREATE_VENV');py=work/'venv/bin/python'
        pip=[sys.executable,'-m','pip','--python',py]
        command([*pip,'install','--no-index','--require-hashes','--find-links',work/'environment/wheels','-r',work/'environment/linux_requirements.lock'],'BASE_ENVIRONMENT')
        command([*pip,'install','--no-index','--no-deps',*sorted((work/'supplements').rglob('*.whl'))],'SUPPLEMENTS')
        selected=[]
        for item in assets['native_additions']['selected_wheels']:
            wheel=work/'native'/item['path']
            if sha(wheel)!=item['sha256'] or wheel.stat().st_size!=item['bytes']:raise ValueError('Native wheel differs')
            selected.append(wheel)
        command([*pip,'install','--no-index','--no-deps',*selected],'NATIVE_WHEELS')
        env=dict(os.environ,PYTHONPATH=str(root),PYTHONDONTWRITEBYTECODE='1',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2')
        command([py,'-B','-m','research.pi0_min_train_20261021.environment_overlay','install','--plan',root/'ENVIRONMENT_OVERLAY_R2.json',
                 '--case-root',root,'--logs',work/'overlay','--installer-python',sys.executable],'PI0_OVERLAY',env)
        import ctypes.util
        if ctypes.util.find_library('OSMesa') is None:
            command(['apt-get','update','-qq'],'APT_INDEX')
            command(['apt-get','install','-y','--no-install-recommends','libosmesa6'],'OSMESA')
        command([*pip,'check'],'PIP_CHECK')
        state('ORIGINAL_DESCRIPTOR_AND_ORDERED_DATA_PARTS')
        transport=restore_dataset(c['data']['provider_ref'],lambda:storage.store.api,Boundary(boundary),
                                  work/'data.tar',work/'DATA_DESCRIPTOR.json',work/'DATA_TRANSPORT_RECEIPT.json')
        unpack(work/'data.tar',root/'data')
        if sha(root/'data/manifest.json')!=c['data']['manifest_sha256']:raise ValueError('Restored data manifest differs')
        base=assets['public_base'];target=root/base['target'];pending=target.with_suffix('.pending')
        boundary();state('EXACT_PUBLIC_BASE')
        with urllib.request.urlopen(base['url'],timeout=90) as response,pending.open('xb') as f:
            shutil.copyfileobj(response,f,4*1024**2);f.flush();os.fsync(f.fileno())
        if sha(pending)!=base['sha256'] or pending.stat().st_size!=base['bytes']:raise ValueError('Official Base differs')
        os.link(pending,target);pending.unlink()
        runtime=dict(status='R0_SCOPE_AND_PUBLIC_RUNTIME_BOUND',owner_thread=c['owner_thread'],endpoint=c['endpoint'],notebook_uuid=c['notebook_uuid'],
          scientific_contract_sha256=c['scientific_contract_sha256'],source_and_asset_sha256=c['members_sha256'],
          data_root='data',data_manifest_sha256=c['data']['manifest_sha256'],stats_sha256=c['data']['stats_sha256'],
          closeout_reserve_seconds=900,renew_before_seconds=1800,renew_minimum_validity_seconds=3000,cross_vm_compute_resume='NOT_QUALIFIED')
        write(root/'RUNTIME_BINDING.json',runtime)
        command([py,'-B','-m','research.pi0_min_train_20261021.platform_v1.worker',str(root)],'SCIENTIFIC_PHASES',env)
        result=read(root/'WORKER_RESULT.json');passed=result['status']=='SCIENCE_PHASES_DURABLE_PENDING_FINAL_HOST_CLOSEOUT'
    except BaseException as error:
        result=dict(status='PLATFORM_OR_SCIENCE_STOPPED',error_type=type(error).__name__,actual_optimizer_updates='UNKNOWN_USE_DURABLE_PHASE_RECORDS')
    finally:
        write(work/'LOCAL_RESULT.json',result)
        summary=root/'platform_final.json';write(summary,dict(result=result,scientific_contract_sha256=c['scientific_contract_sha256'],endpoint=c['endpoint']))
        final=root/'platform_final.tar'
        with tarfile.open(final,'x') as archive:
            archive.add(summary,arcname='platform_final.json',recursive=False)
            for folder in ('science_run','provider_receipts'):
                parent=root/folder
                if not parent.is_dir():continue
                for item in sorted(parent.rglob('*')):
                    if (item.is_file() and item.suffix in ('.json','.jsonl')
                            and not any(x.startswith('.') for x in item.relative_to(parent).parts)):
                        item.resolve().relative_to(parent.resolve())
                        archive.add(item,arcname=item.relative_to(root).as_posix(),recursive=False)
            for name in ('WORKER_RESULT.json','RUNTIME_BINDING.json','SCIENCE_CONTRACT.json'):
                if (root/name).is_file():archive.add(root/name,arcname=name,recursive=False)
        try:
            ref=storage.commit(final,'science_final')
            write(work/'FINAL.json',dict(child_pass=passed,terminal_provider_commit=True,provider=ref,science_result=result,
                  actual_optimizer_updates=result.get('formal_optimizer_updates','UNKNOWN')))
        except BaseException as error:write(work/'PERSISTENCE_FAILED.json',dict(error_type=type(error).__name__))
        state('FINISHED')

if __name__=='__main__':run(sys.argv[1])
