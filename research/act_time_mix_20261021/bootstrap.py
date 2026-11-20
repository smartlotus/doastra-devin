"""Restore exact existing cloud assets, then invoke the finite MX job."""
import json
from pathlib import Path
import importlib.util
import shutil
import subprocess
import sys
import tarfile
import traceback
import time


def unpack(archive,destination):
    destination.mkdir(exist_ok=False)
    with tarfile.open(archive) as tf:
        for m in tf.getmembers():
            p=Path(m.name)
            if p.is_absolute() or '..' in p.parts or not m.isfile():raise ValueError('Unsafe asset member')
            target=destination/p;target.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(m) as src,target.open('xb') as out:shutil.copyfileobj(src,out)


def run(path):
    c=json.loads(Path(path).read_text());root=Path(c['work_root']);root.mkdir(exist_ok=False)
    spec=importlib.util.spec_from_file_location('mx_bootstrap_transport',c['transport_path'])
    tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
    api=tr.DriveAPI(tr.ShortAuth(c['access_path']));store=tr.Store(api,private=root/'private')
    store.bind_namespace(c['namespace'],c['line_id'])
    def state(phase,**kw):tr.save(root/'STATE.json',dict(phase=phase,utc=time.time(),case_id=c['bundle']['case_id'],**kw))
    def get(ref,dest):
        with dest.open('xb') as out:api.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],output=out)
        if dest.stat().st_size!=ref['bytes']:raise ValueError('Provider asset length differs')
    try:
        state('STORAGE_PROBE_BEFORE_RESTORE')
        probe=root/'probe.json';tr.save(probe,dict(endpoint=c['endpoint'],case_id=c['bundle']['case_id']))
        receipt=store.put(probe,c['line_id'],'MX01-'+c['bundle']['case_id'][:12]+'-BOOT-PROBE',tr.digest(probe)['sha256'],probe.stat().st_size)
        tr.save(root/'PROBE_PROVIDER.json',receipt)
        if sys.version_info[:2]!=(3,13):raise ValueError('Existing frozen environment requires actual CPython3.13')
        if shutil.disk_usage(root).free<c['environment']['bytes']*3+c['bundle']['bytes']*2+8*1024**3:
            raise ValueError('Actual VM free storage insufficient for frozen assets and retained state')
        state('RESTORE_EXISTING_ENVIRONMENT')
        archive=root/'environment.tar';get(c['environment'],archive);unpack(archive,root/'frozen')
        subprocess.run([sys.executable,'-m','venv',str(root/'venv')],check=True)
        py=root/'venv/bin/python'
        with (root/'install.log').open('x') as log:
            subprocess.run([str(py),'-m','pip','install','--no-index','--require-hashes','--find-links',str(root/'frozen/wheels'),
                '-r',str(root/'frozen/linux_requirements.lock')],stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run([str(py),'-m','pip','check'],stdout=log,stderr=subprocess.STDOUT,check=True)
        state('RESTORE_REAL_INPUT_PACKAGE')
        package=root/'inputs.tar';get(c['bundle'],package);unpack(package,root/'package')
        job=dict(package_root=str(root/'package'),run_root=str(root/'job'),python=str(py),
            transport_path=c['transport_path'],access_path=c['access_path'],namespace=c['namespace'],line_id=c['line_id'],
            endpoint=c['endpoint'],case_id=c['bundle']['case_id'],storage=c['storage'])
        tr.save(root/'JOB_CONFIG.json',job)
        state('RUNNING_MX_JOB')
        with (root/'job.log').open('x') as log:
            result=subprocess.run([str(py),'-B','-m','research.act_time_mix_20261021.job',str(root/'JOB_CONFIG.json')],
                cwd=root/'package',stdout=log,stderr=subprocess.STDOUT)
        state('JOB_EXITED',child_returncode=result.returncode)
    except BaseException as exc:
        tr.save(root/'BOOT_FAILURE.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        state('BOOT_FAILED',bootstrap_failed=True)
    finally:
        small=root/'bootstrap_evidence.tar'
        with tarfile.open(small,'x') as tf:
            for name in ('STATE.json','PROBE_PROVIDER.json','BOOT_FAILURE.json','install.log','job.log'):
                if (root/name).is_file():tf.add(root/name,arcname=name,recursive=False)
        try:
            r=store.put(small,c['line_id'],'MX01-'+c['bundle']['case_id'][:12]+'-BOOT-EVIDENCE',tr.digest(small)['sha256'],small.stat().st_size)
            tr.save(root/'BOOT_PROVIDER.json',r)
            state('FINISHED',bootstrap_evidence_saved=True)
        except BaseException as exc:
            tr.save(root/'BOOT_PERSISTENCE_ERROR.json',dict(type=type(exc).__name__))
            state('FINISHED',bootstrap_evidence_saved=False)


if __name__=='__main__':run(sys.argv[1])
