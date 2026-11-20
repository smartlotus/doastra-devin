"""One finite ACT job, same-VM two processes, one final immutable provider commit."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import traceback


def load_transport(path):
    s=importlib.util.spec_from_file_location('min_drive_transport',path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def install_runtime_driver(packaged,cfg):
    from hashlib import sha256
    source=Path(cfg['driver_source_path'])
    if sha256(source.read_bytes()).hexdigest()!=cfg['driver_source_sha256']:
        raise ValueError('Actual external driver source differs from runtime contract')
    target=Path(packaged)/'research/pusht_min_train_20261021/driver_runtime_r3.py'
    if target.exists():raise FileExistsError('Immutable runtime overlay already exists')
    shutil.copyfile(source,target)
    return target


def run(config_path):
    cfg=json.loads(Path(config_path).read_text());root=Path(cfg['work']);root.mkdir(exist_ok=False)
    m=load_transport(cfg['transport_path']);api=m.DriveAPI(m.ShortAuth(cfg['access_path']))
    store=m.Store(api,private=root/'private');store.bind_namespace(cfg['namespace'],'mainline')
    result={};run_dir=root/'run';run_dir.mkdir();ready=False
    m.save(root/'OWNER.json',dict(pid=os.getpid(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        startticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],endpoint=cfg['endpoint'],case_id=cfg['bundle']['case_id']))
    def state(phase,**kw):
        m.save(root/'STATE.json',dict(phase=phase,utc=time.time(),case_id=cfg['bundle']['case_id'],**kw))
    def get(reference,target):
        with target.open('xb') as stream:
            api.verify_bytes(reference['file_id'],reference['sha256'],reference['bytes'],output=stream)
        if target.stat().st_size!=reference['bytes']:raise ValueError('Provider input bytes differ')
    try:
        state('PROVIDER_PROBE')
        probe=root/'probe.json';m.save(probe,dict(case_id=cfg['bundle']['case_id'],endpoint=cfg['endpoint']))
        receipt=store.put(probe,'mainline','MIN-ACT-'+cfg['bundle']['case_id'][:12]+'-PROBE',m.digest(probe)['sha256'],probe.stat().st_size)
        m.save(root/'PROVIDER_PROBE.json',receipt)
        if sys.version_info[:2]!=(3,13):raise RuntimeError('Existing ACT wheelhouse requires actualCPython3.13')
        if shutil.disk_usage(root).free<cfg['environment']['bytes']*3+cfg['bundle']['bytes']*2:
            raise RuntimeError('Actual VM disk cannot hold existing environment and fixed inputs')
        state('RESTORE_EXISTING_ENVIRONMENT');archive=root/'environment.tar';get(cfg['environment'],archive)
        envdir=root/'frozen';envdir.mkdir()
        with tarfile.open(archive) as tf:
            for member in tf.getmembers():
                p=Path(member.name)
                if p.is_absolute() or '..' in p.parts or not member.isfile():raise ValueError('Unsafe frozen wheelhouse member')
                target=envdir/p;target.parent.mkdir(parents=True,exist_ok=True)
                with tf.extractfile(member) as source,target.open('xb') as dest:shutil.copyfileobj(source,dest)
        subprocess.run([sys.executable,'-m','venv','--without-pip',root/'venv'],check=True)
        py=root/'venv/bin/python'
        with (root/'install.log').open('w') as log:
            subprocess.run([sys.executable,'-m','pip','--python',py,'install','--no-index','--require-hashes','--find-links',envdir/'wheels',
                            '-r',envdir/'linux_requirements.lock'],stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run([sys.executable,'-m','pip','--python',py,'check'],stdout=log,stderr=subprocess.STDOUT,check=True)
        state('REAL_INPUT_INITIALIZATION');bundle=root/'inputs.tar';get(cfg['bundle'],bundle)
        packaged=root/'package';packaged.mkdir()
        with tarfile.open(bundle) as tf:
            for member in tf.getmembers():
                p=Path(member.name)
                if p.is_absolute() or '..' in p.parts or not member.isfile():raise ValueError('Unsafe input member')
                target=packaged/p;target.parent.mkdir(parents=True,exist_ok=True)
                with tf.extractfile(member) as source,target.open('xb') as dest:shutil.copyfileobj(source,dest)
        install_runtime_driver(packaged,cfg)
        env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONPATH=str(packaged),HF_HUB_OFFLINE='1',PUSHT_MIN_RUNTIME_ID=cfg['contract_id'])
        for mode in ('preflight','A','B'):
            state('ACT_'+mode)
            with (run_dir/(mode+'.log')).open('w') as log:
                subprocess.run([py,'-B','-m','research.pusht_min_train_20261021.driver_runtime_r3',mode,
                                '--root',packaged,'--run',run_dir],cwd=packaged,env=env,
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        result=json.loads((run_dir/'FINAL.json').read_text());ready=True
    except BaseException as exc:
        result=dict(status='MINIMAL_TRAINING_LOOP_FAILED',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),formal_updates=0)
        calls=[]
        for p in run_dir.glob('*_CALLS.jsonl'):
            for line in p.read_text().splitlines():
                try:calls.append(json.loads(line))
                except ValueError:pass
        completed=0
        for mode in ('A','B'):
            counts=[json.loads(p.read_text())['actual_optimizer_updates_this_process'] for p in run_dir.glob(mode+'_STEP_*.json')]
            completed+=max(counts,default=0)
        api_returns=sum(x['event']=='optimizer_step_returned' for x in calls)
        result.update(successful_model_census=len(list(run_dir.glob('*_CENSUS.json'))),
            optimizer_step_API_returns=api_returns,proven_completed_updates=completed,
            actual_optimizer_updates=completed if api_returns==completed else 'UNKNOWN_PARTIAL',
            training_forward_entered=sum(x['event']=='training_forward_entered' for x in calls))
    finally:
        m.save(root/'LOCAL_RESULT.json',result);state('FINAL_PERSISTENCE',local_status=result['status'])
        m.save(root/'RUN_IDENTITIES.json',dict(case_id=cfg['bundle']['case_id'],endpoint=cfg['endpoint'],
            environment=cfg['environment'],input_bundle=cfg['bundle'],formal_updates=0))
        final=root/'final.tar'
        with tarfile.open(final,'x') as tf:
            for directory in (run_dir,):
                for p in sorted(directory.rglob('*')):
                    if p.is_file():tf.add(p,arcname='run/'+p.relative_to(directory).as_posix(),recursive=False)
            for name in ('LOCAL_RESULT.json','PROVIDER_PROBE.json','install.log','RUN_IDENTITIES.json'):
                if (root/name).is_file():tf.add(root/name,arcname=name,recursive=False)
            if (root/'package/CASE.json').is_file():tf.add(root/'package/CASE.json',arcname='CASE.json',recursive=False)
            if (root/'frozen/manifest.json').is_file():tf.add(root/'frozen/manifest.json',arcname='ENVIRONMENT_MANIFEST.json',recursive=False)
        try:
            receipt=store.put(final,'mainline','MIN-ACT-'+cfg['bundle']['case_id'][:12]+'-FINAL',m.digest(final)['sha256'],final.stat().st_size)
            m.save(root/'FINAL_PROVIDER_RECEIPT.json',receipt)
            m.save(root/'FINAL.json',dict(result,terminal_provider_commit=True,provider=receipt,
                local_training_pass=ready,release_status='LOCAL_CONTROLLER_MUST_CONFIRM'))
        except BaseException as exc:
            m.save(root/'PERSISTENCE_ERROR.json',dict(error_type=type(exc).__name__,local_result=result['status']))
        state('FINISHED',local_training_pass=ready)


if __name__=='__main__':run(sys.argv[1])
