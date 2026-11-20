"""One CPU Kaggle invocation of unchanged hold006; root supplies real admission.

No provider client, credential parser, grant issuer, retry or periodic monitor.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import sys
import tarfile
import time
import exact_runtime
from bounded_process import run as bounded_run

HERE = Path(__file__).resolve().parent
ROOT_OWNER = '01a1697a-601b-7c50-bc59-0cda4d940adf'
SETUP_SECONDS, PROVIDER_SECONDS, CLOSEOUT_SECONDS = 360, 2400, 600
SCIENCE_REQUIRED = 8*180+CLOSEOUT_SECONDS
HEADROOM = 2*1024**3
PEAK_RESERVATION = 1024**3+512*1024**2


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
        return h.hexdigest()


def verify(path, row):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
        raise ValueError('ASSET_IDENTITY_MISMATCH:'+str(path))
    return path


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def mounted(path):
    p = Path(path).resolve()
    if not p.is_relative_to('/kaggle/input'):
        raise ValueError('ROOT_VERIFIED_READONLY_MOUNT_REQUIRED')
    return p


def unpack(archive, destination, cap):
    """Bounded regular-file extraction only; never extract links/devices."""
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive, 'r:') as tar:
        seen, total = set(), 0
        for member in tar:
            path = destination/member.name
            path.resolve().relative_to(destination.resolve())
            if member.name in seen or not member.isfile() or '\\' in member.name:
                raise ValueError('UNSAFE_OR_DUPLICATE_ARCHIVE_MEMBER')
            seen.add(member.name); total += member.size
            if total > cap:
                raise ValueError('RESTORE_BYTE_CAP')
            path.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, path.open('xb') as target:
                shutil.copyfileobj(source, target, 1024**2)
    return destination


def admission(c, assets, now, *, mount=mounted):
    """Consume existing root receipts; only public allowlisted metadata returned.

    This does not authenticate the provider itself. Root must bind these SHA
    inputs from its existing actual provider/source/storage observations.
    No credential/token value is needed by this offline scientific worker.
    """
    if c['owner'] != ROOT_OWNER or c['cpu_only'] is not True:
        raise ValueError('ROOT_CPU_SCOPE_REQUIRED')
    receipts = {}
    allowed = {
        'provider': {'kind','owner','kernel_id','version','ref','source_verified','accelerator','observed_epoch','started_epoch','hard_deadline_epoch'},
        'resource': {'kind','owner','kernel_id','version','ref','cpu_only','render_slot_exclusive','hard_deadline_epoch'},
        'storage': {'kind','owner','kernel_id','version','ref','output_cap_bytes','persistence','hard_deadline_epoch'},
        'short_grant': {'kind','owner','kernel_id','version','ref','issued_epoch','expires_at_epoch','native_authorized','plan_sha256','freeze_sha256','source_packet_sha256'}
    }
    for name, keys in allowed.items():
        ref = c['receipts'][name]
        raw = read(verify(mount(ref['path']), ref))
        if set(raw) != keys or raw['owner'] != ROOT_OWNER:
            raise ValueError('PUBLIC_RECEIPT_SCHEMA_OR_OWNER:'+name)
        if raw['kind'] != 'ROOT_ACTUAL_'+name.upper():
            raise ValueError('ROOT_ACTUAL_RECEIPT_REQUIRED:'+name)
        if any(raw[k] != c['provider'][k] for k in ('kernel_id','version','ref')):
            raise ValueError('EXACT_PROVIDER_IDENTITY:'+name)
        receipts[name] = raw
    p, r, s, g = (receipts[k] for k in ('provider','resource','storage','short_grant'))
    if (type(p['kernel_id']) is not int or p['kernel_id'] <= 0 or type(p['version']) is not int or p['version'] < 1
            or p['source_verified'] is not True or p['accelerator'] != 'none'
            or r['cpu_only'] is not True or r['render_slot_exclusive'] is not True
            or g['native_authorized'] is not True or s['output_cap_bytes'] != 512*1024**2
            or s['persistence'] != 'KAGGLE_OUTPUT_ROOT_COLLECTION_REQUIRED'):
        raise ValueError('CPU_SOURCE_STORAGE_RESOURCE_ADMISSION_MISSING')
    if (g['plan_sha256'] != assets['plan_sha256'] or g['freeze_sha256'] != assets['freeze_sha256']
            or g['source_packet_sha256'] != assets['source_packet']['sha256']):
        raise ValueError('GRANT_FROZEN_SOURCE_MISMATCH')
    times = [p['observed_epoch'],p['started_epoch'],p['hard_deadline_epoch'],r['hard_deadline_epoch'],
             s['hard_deadline_epoch'],g['issued_epoch'],g['expires_at_epoch']]
    if any(type(t) not in (int,float) or not math.isfinite(t) for t in times):
        raise ValueError('INVALID_DEADLINE')
    if not p['started_epoch'] <= p['observed_epoch'] <= now or not g['issued_epoch'] <= now:
        raise ValueError('FUTURE_RECEIPT')
    deadline = min(p['started_epoch']+PROVIDER_SECONDS,p['hard_deadline_epoch'],
                   r['hard_deadline_epoch'],s['hard_deadline_epoch'],g['expires_at_epoch'])
    if deadline-now < SCIENCE_REQUIRED:
        raise ValueError('INSUFFICIENT_EIGHT_ATTEMPTS_PLUS_CLOSEOUT')
    return receipts, deadline


def prepare_environment(c, assets, base, setup_deadline, *, run=bounded_run, mount=mounted):
    """Original small B2 offline installation, exact Can011 Python bootstrap."""
    logs=base/'logs'; logs.mkdir(exist_ok=True)
    runtime=base/'runtime'; runtime.mkdir()
    env=exact_runtime.clean_environment(runtime, HERE)
    env.update(TMPDIR=str(base),PIP_CONFIG_FILE='/dev/null',PIP_NO_CACHE_DIR='1',
        MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    python_assets=mount(c['python_root'])
    for i, package in enumerate(exact_runtime.PACKAGES):
        run(['dpkg-deb','--extract',python_assets/'packages'/(package+'_3.13.16-1+noble1_amd64.deb'),runtime],
            env,setup_deadline,logs/('DEB_%d.json'%i))
    binary=runtime/'usr/bin/python3.13'
    if sha(binary)!=exact_runtime.BINARY_SHA:raise ValueError('EXACT_BINARY_MISMATCH')
    hook=runtime/'usr/lib/python3.13/sitecustomize.py'
    if not hook.is_symlink() or str(hook.readlink())!='/etc/python3.13/sitecustomize.py' or (runtime/'etc/python3.13/sitecustomize.py').read_bytes()!=b'':
        raise ValueError('ORIGINAL_HOOK_LAYOUT')
    hook.unlink();hook.symlink_to('../../../etc/python3.13/sitecustomize.py')
    library=base/'lib'; library.mkdir()
    for name,row in assets['libraries'].items():
        target=verify(mount(c['libraries'][name]),row)
        (library/Path(name).name).symlink_to(target)
    aliases={'libOSMesa.so.6':'libOSMesa.so.8.0.0','libOSMesa.so.8':'libOSMesa.so.8.0.0',
        'libz.so.1':'libz.so.1.3','libdrm.so.2':'libdrm.so.2.125.0','libstdc++.so.6':'libstdc++.so.6.0.33',
        'libffi.so.8':'libffi.so.8.1.4','libedit.so.2':'libedit.so.2.0.72','libzstd.so.1':'libzstd.so.1.5.5',
        'libxml2.so.2':'libxml2.so.2.9.14','libtinfo.so.6':'libtinfo.so.6.4','libbsd.so.0':'libbsd.so.0.12.1',
        'libicuuc.so.74':'libicuuc.so.74.2','liblzma.so.5':'liblzma.so.5.4.5','libmd.so.0':'libmd.so.0.1.0',
        'libicudata.so.74':'libicudata.so.74.2'}
    for name,target in aliases.items():(library/name).symlink_to(target)
    env['LD_LIBRARY_PATH']=str(library)+':'+env['LD_LIBRARY_PATH']
    venv=base/'venv'; python=venv/'bin/python'
    run([binary,'-I','-m','venv','--without-pip',venv],env,setup_deadline,logs/'VENV.json')
    run([python,'-I','-m','ensurepip','--default-pip'],env,setup_deadline,logs/'ENSUREPIP.json')
    wheels=unpack(mount(c['native_environment']),base/'wheels',128*1024**2)
    supplement=unpack(mount(c['psutil_supplement']),base/'psutil',8*1024**2)
    if sha(wheels/'manifest.json')!=assets['environment_manifest_sha256']:
        raise ValueError('ORIGINAL_ENVIRONMENT_MANIFEST')
    for row in read(wheels/'manifest.json')['assets']:
        path=(wheels/row['path']).resolve();path.relative_to(wheels.resolve());verify(path,row)
    lock=read(supplement/'LOCK.json'); extra=(supplement/lock['file']).resolve()
    if extra.parent!=supplement.resolve() or lock['package']!='psutil' or lock['version']!='7.2.2':
        raise ValueError('ORIGINAL_PSUTIL_LOCK')
    verify(extra,lock)
    run([python,'-m','pip','install','--no-index','--no-cache-dir','--no-compile','--require-hashes',
         '--find-links',wheels,'-r',wheels/'requirements.lock'],env,setup_deadline,logs/'WHEELS.json')
    run([python,'-m','pip','install','--no-index','--no-deps','--no-cache-dir','--no-compile',extra],env,setup_deadline,logs/'PSUTIL.json')
    run([python,'-m','pip','check'],env,setup_deadline,logs/'PIP_CHECK.json')
    code='import sys,json,importlib.metadata as m;print(json.dumps({"python":sys.version,"versions":{k:m.version(k) for k in '+repr(list(assets['versions']))+'}}))'
    stdout,stderr=run([python,'-B','-c',code],env,setup_deadline,logs/'ENVIRONMENT.json')
    observed=json.loads(stdout)
    if stderr or observed!={'python':exact_runtime.EXPECTED,'versions':assets['versions']}:
        raise ValueError('EXACT_ENVIRONMENT_REQUIRED')
    return python,env


def execute(c, *, assets=None, mount=mounted, prepare=prepare_environment, run=bounded_run,
            clock=time.time, monotonic=time.monotonic, boot=lambda:Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            check_host=True):
    assets=assets or read(HERE/'ASSETS.json')
    base=Path(c['output']).resolve()
    if check_host and (base.parent!=Path('/kaggle/working') or platform.system()!='Linux'
                       or platform.machine()!='x86_64' or platform.libc_ver()!=('glibc','2.39')):
        raise ValueError('EXACT_KAGGLE_LINUX_HOST_REQUIRED')
    base.mkdir(parents=True,exist_ok=False)  # existing output is never replayed
    save(base/'OPENED.json',{'revision':'HOLD008','started_epoch':clock(),'no_replay':True})
    start=clock(); start_mono=monotonic()
    try:
        receipts, deadline=admission(c,assets,clock(),mount=mount)
        free=shutil.disk_usage(base).free
        save(base/'HOST_OBSERVATION.json',{'boot_id':boot(),'system':platform.system(),
            'machine':platform.machine(),'libc':list(platform.libc_ver()),'cpu_count':os.cpu_count(),
            'free_bytes':free,'required_setup_science_headroom_bytes':HEADROOM+PEAK_RESERVATION,
            'resource_receipt_sha256':c['receipts']['resource']['sha256'],
            'observation_is_not_resource_admission':True,'provider_deadline_epoch':deadline})
        if free<HEADROOM+PEAK_RESERVATION:
            raise OSError('SETUP_OUTPUT_HEADROOM_CAPACITY')
        for name,row in assets['python_files'].items():verify(mount(c['python_root'])/name,row)
        for key in ('native_environment','psutil_supplement','source_packet'):verify(mount(c[key]),assets[key])
        if set(c['libraries'])!=set(assets['libraries']):raise ValueError('LIBRARY_SET_MISMATCH')
        for name,row in assets['libraries'].items():verify(mount(c['libraries'][name]),row)
        project=unpack(mount(c['source_packet']),base/'project',64*1024**2)
        for rel,row in assets['source_files'].items():verify(project/rel,row)
        setup_deadline=monotonic()+max(0,min(SETUP_SECONDS-(monotonic()-start_mono),deadline-clock()-SCIENCE_REQUIRED))
        python,env=prepare(c,assets,base,setup_deadline,run=run,mount=mount)
        setup_elapsed=monotonic()-start_mono
        remaining=deadline-clock()
        save(base/'SETUP_ACCOUNTING.json',{'setup_elapsed_seconds':setup_elapsed,'provider_remaining_seconds':remaining,
            'provider_deadline_epoch':deadline,'minimum_science_and_closeout_seconds':SCIENCE_REQUIRED,
            'engineering_charged_separately':True,'science_started':False})
        if setup_elapsed>SETUP_SECONDS or remaining<SCIENCE_REQUIRED:
            raise RuntimeError('SETUP_USED_FULL_EIGHT_ATTEMPT_MARGIN_NO_SCIENCE')
        admission(c,assets,clock(),mount=mount)  # expiry/source inputs rechecked at boundary
        science=project/'reports/b2_kaggle_20261026/hold006/native_run'; science.mkdir(parents=True)
        if (base/'STOP').exists():raise RuntimeError('SCOPED_STOP_BEFORE_SCIENCE')
        (base/'STOP').symlink_to(science/'STOP')
        for name in ('resource','storage'):
            shutil.copyfile(mount(c['receipts'][name]['path']),science/(name+'.json'))
        science_start=clock()
        binding={'status':'LAUNCH_ADMITTED','owner':ROOT_OWNER,'run':str(science),
            'plan_sha256':assets['plan_sha256'],'freeze_sha256':assets['freeze_sha256'],
            'boot_id':boot(),'render_slot_exclusive':True,
            'public_storage_admission':'storage.json','public_storage_admission_sha256':sha(science/'storage.json'),
            'public_resource_grant':'resource.json','public_resource_grant_sha256':sha(science/'resource.json'),
            'wall_started_epoch':science_start,'stop_new_work_at_epoch':deadline-CLOSEOUT_SECONDS}
        save(science/'EXECUTION_BINDING.json',binding)
        save(base/'ACTUAL_BINDING.json',{'boot_id':binding['boot_id'],'provider':c['provider'],
            'root_receipt_hashes':{k:v['sha256'] for k,v in c['receipts'].items()},
            'setup_elapsed_seconds':setup_elapsed,'science_started_epoch':science_start,
            'provider_deadline_epoch':deadline,'worker_deadline_never_extends_provider':True})
        env['PYTHONPATH']=str(project)
        entry=project/'research/b2_kaggle_20261026/hold006/worker.py'
        run([python,'-B',entry,'--mode','native','--run',science,'--binding',science/'EXECUTION_BINDING.json'],
            env,monotonic()+max(0,deadline-CLOSEOUT_SECONDS-clock()),base/'logs/SCIENCE_PROCESS.json')
        commit=read(science/'COMMITTED.json')
        if commit.get('synthetic') is not False or len(commit.get('units',[]))!=8:
            raise ValueError('FULL_NATIVE_EIGHT_UNIT_COMMIT_REQUIRED')
        for unit,digest in commit['unit_commits'].items():
            path=science/'units'/unit/'COMMITTED.json'
            if sha(path)!=digest:raise ValueError('UNIT_COMMIT_HASH')
            for name,expected in read(path)['files'].items():
                if sha(path.parent/name)!=expected:raise ValueError('RAW_OUTPUT_HASH')
        save(base/'WORKER_COMPLETE.json',{'status':'VM_LOCAL_EIGHT_UNIT_COMMIT_ROOT_COLLECTION_REQUIRED',
            'science_commit_sha256':sha(science/'COMMITTED.json'),'science_elapsed_seconds':clock()-science_start,
            'setup_elapsed_seconds':setup_elapsed,'total_elapsed_seconds':clock()-start,
            'provider_deadline_epoch':deadline,'independent_roots_added':0,'provider_release_confirmed':False})
        return science
    except BaseException as exc:
        # Error text is intentionally excluded; no receipt/secret payload leaks.
        save(base/'FAILED_NO_REPLAY.json',{'error_type':type(exc).__name__,
            'setup_or_science_elapsed_seconds':monotonic()-start_mono,
            'reason_code':str(exc) if str(exc).isupper() and len(str(exc))<120 else 'INSPECT_LOCAL_STAGE_ARTIFACTS',
            'no_replay':True,'partial_retained':True,'provider_release_confirmed':False})
        raise RuntimeError('HOLD008_FAILED_NO_REPLAY_INSPECT_SANITIZED_RECEIPT') from None


def main():
    def stop(signum,frame):raise TimeoutError('Owned launcher terminated')
    signal.signal(signal.SIGTERM,stop)
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args()
    for name,row in read(HERE/'SOURCE_SHA256.json')['files'].items():verify(HERE/name,row)
    config=mounted(args.config)
    if sha(config)!=args.sha256:raise ValueError('ROOT_CONFIGURATION_HASH')
    execute(read(config))


if __name__=='__main__':main()
