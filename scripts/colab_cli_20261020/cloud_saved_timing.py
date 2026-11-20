"""Prospective one-CPU bootstrap/supervisor; consumes an explicit finite lease."""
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

ROOT=Path('/content/pusht_saved_timing_20261021_v1')
ARCHIVE=Path('/content/pusht_saved_timing_bundle.tar')
CONTROL=Path('/content/pusht_saved_timing_control.json')
AUTH=Path('/content/pusht_saved_timing_authorization.json')
LIFECYCLE=Path('/content/pusht_saved_timing_lifecycle.json')
SESSION='pusht-mainline-timing-diagnostic-cpu-20261021'


def require(value,message):
    if not value: raise ValueError(message)


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def unpack(archive,target,maximum):
    require(not target.exists(),'Immutable extraction target exists')
    with tarfile.open(archive) as tf:
        members=tf.getmembers();seen=set();size=0
        for m in members:
            p=PurePosixPath(m.name);size+=m.size
            require(m.isfile() and p.as_posix()==m.name and not p.is_absolute() and
                    '..' not in p.parts and '\\' not in m.name and ':' not in m.name and
                    m.name not in seen and size<=maximum,'Unsafe or excessive archive')
            seen.add(m.name)
        target.mkdir(parents=True)
        for m in members:
            p=target.joinpath(*PurePosixPath(m.name).parts);p.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(m) as src,p.open('xb') as out:shutil.copyfileobj(src,out)


def stop_owned_child(child):
    """Only the retained Popen child; no PID search, descendant guessing or retry."""
    if child.poll() is not None:return 'ALREADY_EXITED'
    child.terminate()
    try:child.wait(timeout=5);return 'TERMINATED'
    except subprocess.TimeoutExpired:
        child.kill();child.wait(timeout=5);return 'KILLED_AFTER_TERMINATE_TIMEOUT'


def main():
    started=time.time();l=read(LIFECYCLE);auth=read(AUTH)
    require(sha(Path(__file__))==l['source_sha256']['cloud_saved_timing.py'], 'Cloud supervisor source drift')
    require(os.environ.get('PUSHT_TIMING_LIFECYCLE_SHA')==sha(LIFECYCLE),'Lifecycle input mismatch')
    require(auth['status']=='USER_AUTHORIZED' and auth['contract_id']==l['diagnostic_contract_id'] and
            auth['lifecycle_id']==l['lifecycle_id'],'New resource authority differs')
    require(auth['maximum_cpu_assignments']==1 and auth['maximum_gpu_assignments']==0 and
            auth['maximum_lease_seconds']==900 and auth['maximum_shared_account_decrease_cu']==.5 and
            auth['native_seconds']==180 and auth.get('direct_human_authorization_reference'),
            'Finite CPU-only authorization required')
    require(sys.platform=='linux' and sys.version_info[:2]==(3,13),'Frozen Linux CPython3.13 required')
    require(not ROOT.exists(),'No automatic retry/redeployment')
    ROOT.mkdir()
    durable=None;child=None;forced=None;error=None;worker_started=False
    deadline=auth['hard_deadline']
    def guard(reserve=210):
        now=time.time();c=read(CONTROL)
        require(now<deadline-reserve and c['valid_until']>=now and c['continue_work'] is True and
                c['contract_id']==auth['contract_id'] and c['endpoint']==auth['endpoint'],
                'Finite lease/account controller expired or stopped')
    def command(args,name,seconds):
        guard();remaining=min(seconds,deadline-time.time()-210)
        require(remaining>0,'No preparation time remaining')
        with (ROOT/(name+'.log')).open('x') as out:
            p=subprocess.Popen([str(a) for a in args],stdout=out,stderr=subprocess.STDOUT,
                env=dict(os.environ,MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',
                         PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
            until=time.time()+remaining
            try:
                while p.poll() is None:
                    guard();require(time.time()<until,'Bounded preparation stage timeout:'+name)
                    time.sleep(.25)
            finally:
                if p.poll() is None:stop_owned_child(p)
        require(p.returncode==0,'Preparation stage failed:'+name)
    try:
        guard();require(sha(ARCHIVE)==l['bundle_sha256'],'Bundle SHA differs')
        drive=Path('/content/drive/MyDrive/doastra_round2/mainline_pusht')
        require(drive.is_dir() and shutil.disk_usage(ROOT).free>=8*1024**3,'Mounted Drive/disk reserve required')
        candidate=drive/('timing_diagnostic_'+auth['contract_id'][:16])
        require(not candidate.exists(),'Existing durable diagnostic, no repeat')
        candidate.mkdir();durable=candidate
        probe=dict(contract_id=auth['contract_id'],endpoint=auth['endpoint'],session=SESSION,
                   boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),wall=time.time())
        write(durable/'DRIVE_PROBE.json',probe)
        require(read(durable/'DRIVE_PROBE.json')==probe,'Drive small write/readback failed')
        bundle=ROOT/'bundle';unpack(ARCHIVE,bundle,32*1024**2)
        manifest=read(bundle/'BUNDLE_MANIFEST.json')
        require(manifest['contract_id']==auth['contract_id'],'Bundle contract differs')
        for a in manifest['assets']:
            p=bundle/a['path'];p.resolve().relative_to(bundle.resolve())
            require(p.stat().st_size==a['bytes'] and sha(p)==a['sha256'],'Bundle member differs')
        saved=durable/'SOURCE_PACKAGE.tar';shutil.copyfile(ARCHIVE,saved)
        require(sha(saved)==l['bundle_sha256'],'Source Drive readback differs')
        write(durable/'LIFECYCLE.json',l);write(durable/'AUTHORIZATION.json',auth)
        env=read(bundle/'NATIVE_ENVIRONMENT_ARCHIVE.json');envpath=Path(env['archive'])
        require(envpath.stat().st_size==env['bytes'] and sha(envpath)==env['sha256'],
                'Preserved native wheelhouse missing/changed; no rebuild')
        wheels=ROOT/'wheels';unpack(envpath,wheels,128*1024**2)
        locked=read(wheels/'manifest.json')
        require(sha(wheels/'manifest.json')==env['manifest_sha256'],'Environment manifest differs')
        for a in locked['assets']:
            p=wheels/a['path'];p.resolve().relative_to(wheels.resolve())
            require(p.stat().st_size==a['bytes'] and sha(p)==a['sha256'],'Environment wheel/lock differs')
        command([sys.executable,'-m','venv','--without-pip',ROOT/'venv'],'venv',30)
        py=ROOT/'venv/bin/python'
        command([sys.executable,'-m','pip','--python',py,'install','--no-index','--require-hashes',
                 '--find-links',wheels,'-r',wheels/'requirements.lock'],'restore_exact_wheels',90)
        command([sys.executable,'-m','pip','--python',py,'check'],'pip_check',20)
        if ctypes.util.find_library('OSMesa') is None:
            command(['apt-get','update','-qq'],'apt_index',45)
            command(['apt-get','install','-y','--no-install-recommends','libosmesa6'],'osmesa',45)
        write(durable/'ENVIRONMENT_RESTORED.json',dict(status='WHEELHOUSE_HASH_RESTORED_NOT_NATIVE_QUALIFIED',
            archive=env['archive'],sha256=env['sha256'],readback='SAME_MOUNT_ONLY',native_calls=0))
        guard(reserve=400)
        run=durable/'run'
        process_env=dict(os.environ,PYTHONPATH=str(bundle),MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',
                         PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with (durable/'worker_stdout.log').open('x') as out:
            child=subprocess.Popen([str(py),'-B','-m','scripts.colab_cli_20261020.saved_timing_native',
                'run','--package',str(bundle/'fixture_package'),'--contract',str(bundle/'DIAGNOSTIC_CONTRACT.json'),
                '--authorization',str(AUTH),'--output',str(run)],cwd=bundle,env=process_env,
                stdout=out,stderr=subprocess.STDOUT)
            worker_started=True;native_until=time.time()+180
            write(durable/'WORKER_DISPATCH.json',dict(pid=child.pid,contract_id=auth['contract_id'],
                boot_id=probe['boot_id'],started_wall=time.time(),native_deadline=native_until))
            while child.poll() is None:
                try:guard()
                except BaseException:
                    forced='COST_OR_LEASE_OR_CONTROL_LOST';stop_owned_child(child);raise
                if time.time()>=native_until:
                    forced='EXTERNAL180S_LIMIT';stop_owned_child(child);break
                time.sleep(.25)
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if child is not None and child.poll() is None:
            forced=forced or 'SUPERVISOR_ERROR';stop_owned_child(child)
        evidence=dict(contract_id=auth['contract_id'],started_wall=started,exited_wall=time.time(),
            worker_started=worker_started,worker_pid=child.pid if child else None,
            worker_returncode=child.poll() if child else None,forced_stop=forced,error=error,
            status='FORCED_NATIVE_UNKNOWN' if worker_started and forced else
                   'WORKER_EXITED_CHECK_RAW_RESULT' if worker_started else 'PREPARATION_FAILED_NO_WORKER',
            native_result='Inspect run/RESULT.json and OWNER_EXIT; absent opened terminal is UNKNOWN',
            old_gate='FAIL_UNCHANGED',storage_level='DRIVE_MOUNT_READBACK',formal_updates=0)
        write(ROOT/'CLOUD_EXIT.json',evidence)
        if durable is not None:write(durable/'CLOUD_EXIT.json',evidence)
        print(json.dumps(evidence),flush=True)
    if error or forced or child is None or child.returncode:raise SystemExit(1)


if __name__=='__main__':main()
