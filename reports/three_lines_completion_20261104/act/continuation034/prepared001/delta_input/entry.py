"""ACT finite original prefix CLI lease. Root credentials never enter VM."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import subprocess
import sys
import tarfile
import time

TASK='ACT-CLI-FORMAL001-20261031'
sys.path.insert(0,str(Path(__file__).resolve().parent))
def read(path): return json.loads(Path(path).read_bytes())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def checked(path,row):
    path=Path(path)
    if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']: raise ValueError('Asset identity differs')
    return path
def save(path,value):
    with Path(path).open('x',encoding='utf8') as stream:
        json.dump(value,stream,sort_keys=True);stream.write('\n');stream.flush();os.fsync(stream.fileno())
CUBLAS_WORKSPACE = ':4096:8'
def check_launch_environment(stage, output=None):
    expected = {'CUBLAS_WORKSPACE_CONFIG': CUBLAS_WORKSPACE}
    if stage != 'supervise':
        expected.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
            HF_HUB_OFFLINE='1', MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa')
    actual = {key: os.environ.get(key) for key in expected}
    if actual != expected:
        raise RuntimeError('ACT005_LAUNCH_ENVIRONMENT_MISMATCH_' + stage)
    receipt = dict(stage=stage, environment=actual, python=sys.version,
        executable=sys.executable, torch_already_imported='torch' in sys.modules)
    if output is not None: save(output, receipt)
    return receipt

def mount(ref):
    if len(ref.split('/'))!=3 or not ref.split('/')[-1].isdigit():raise ValueError('Versioned dataset required')
    return Path('/kaggle/input/datasets')/ref.rsplit('/',1)[0]
def unpack(source,target):
    target.mkdir(parents=True,exist_ok=False)
    with tarfile.open(source) as archive:
        seen=set()
        for member in archive:
            name=PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or '..' in name.parts or member.name in seen:
                raise ValueError('Unique regular relative source members required')
            seen.add(member.name);p=target.joinpath(*name.parts);p.parent.mkdir(parents=True,exist_ok=True)
            with archive.extractfile(member) as src,p.open('xb') as dst:shutil.copyfileobj(src,dst)
def validate(payload):
    from batch import validate_admission
    validate_admission(payload)
    import uuid
    if str(uuid.UUID(payload['notebook_uuid']))!=payload['notebook_uuid']:raise ValueError('Actual frozen nonce required')
    if set(payload['models'])!={'24_7101','96_7101','24_7102','96_7102'}:raise ValueError('Four models required')
    for row in list(payload['models'].values())+list(payload['auxiliary'].values()):
        mount(row['dataset_ref'])
        name=PurePosixPath(row['filename'])
        if name.is_absolute() or '..' in name.parts:raise ValueError('Relative mount member required')
    return payload
def stopped(payload):
    root=Path(payload['root'])
    from session_policy import policy_for_admission
    policy=policy_for_admission(payload['formal_admission'])
    if (root/'STOP').exists() or time.time()>=payload['started_wall']+policy['work_deadline_seconds']:
        raise RuntimeError('STOP_OR_LEASE_SAVE_RESERVE')

def exact_restore(payload):
    """Run only under restored exact cp313; all bytes come from mounted datasets."""
    check_launch_environment('restore')
    root=Path(payload['root']);sys.path.insert(0,str(root));stopped(payload)
    from research.pusht_formal_eval_20261024 import restore_environment
    spec=importlib.util.spec_from_file_location('act_cli_expanded_restore',Path(payload['input'])/'expanded_restore.py')
    expanded=importlib.util.module_from_spec(spec);spec.loader.exec_module(expanded)
    cfg=read(root/'CONFIG.json');old=read(root/'BOOTSTRAP_PLAN.json')
    def stop():
        stopped(payload)
        if time.time()>=payload['started_wall']+1800:raise RuntimeError('SETUP_BUDGET_EXHAUSTED')
    sources={}
    for name,row in payload['auxiliary'].items():sources[row['sha256']]=mount(row['dataset_ref'])/row['filename']
    for name,row in payload['models'].items():sources[row['sha256']]=mount(row['dataset_ref'])/row['filename']
    def get(proof,target):
        stop();source=checked(sources[proof['sha256']],proof)
        target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
        with source.open('rb') as src,target.open('xb') as dst:shutil.copyfileobj(src,dst,8*1024*1024)
        checked(target,proof);stop()
    restore=expanded.make_restore(str(mount(payload['training_ref'])),restore_environment,payload['training_provenance'])
    python,receipt=restore(root,old['training_environment'],old['native_environment'],
        read(root/old['environment_metadata']['path']),read(root/old['environment_archive_metadata']['path']),get,stop)
    for row in old['downloads']:get(row['provider'],root/row['asset']['path'])
    from research.pusht_formal_eval_20261024.restore_model import restore as restore_model
    training=read(root/cfg['training']['path'])
    for key,bindings in cfg['models'].items():
        stop();inputs=old['model_inputs'][key]
        actual=restore_model(root,Path(bindings['model_manifest']['path']).parent,
            root/inputs['model_manifest']['path'],root/inputs['model_provider_ref']['path'],
            {k:bindings[k]['path'] for k in ('data_manifest','config','backbone')},training,key,get)
        if actual!=bindings:raise ValueError('Original final5000 restore binding differs')
    save(root/'CLI_RESTORE.json',dict(status='EXACT_ORIGINAL_INPUTS_RESTORED',environment=receipt,
        model_constructions=0,native_calls=0,neural_queries=0,formal_episodes=0))
    os.execv(str(python),[str(python),'-B',str(Path(__file__).resolve()),'formal','--payload',payload['payload_path']])

def formal(payload):
    check_launch_environment('formal',Path(payload['output'])/'FORMAL_ENVIRONMENT.json')
    from batch import run
    return run(payload)


def supervise(payload):
    check_launch_environment('supervise')
    validate(payload);started=time.time();root=Path(payload['root']);out=Path(payload['output'])
    source=Path(payload['input']);checked(source/'SOURCE_PACKET.tar.bin',payload['source_packet'])
    unpack(source/'SOURCE_PACKET.tar.bin',root);out.mkdir(parents=True,exist_ok=False)
    check_launch_environment('supervise',out/'LAUNCH_ENVIRONMENT.json')
    Path(payload['home']).mkdir(exist_ok=False)
    for relative,row in payload['source_overlay'].items():
        raw=(source/row['filename']).read_bytes()
        if len(raw)!=row['bytes'] or hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError('CLI source overlay differs')
        target=root/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
    sys.path.insert(0,str(root))
    from supervisor import supervise as owned
    payload=dict(payload,started_wall=started,payload_path=str(root/'CLI_PAYLOAD.json'))
    from batch import scope_and_units,permitted_generations
    scope,evidence,selected=scope_and_units(root,payload)
    from research.pusht_formal_eval_20261024.ledger import digest
    from research.act_continuation_20261027.recovery351.adapter import admission
    admission(root,scope,evidence,deployment_identity=scope['deployment_identity'],actual_notebook_uuid=payload['notebook_uuid'])
    save(root/'CLI_PAYLOAD.json',payload)
    save(out/'ADMISSION.json',dict(task_id=TASK,scope=payload['scope'],notebook_uuid=payload['notebook_uuid'],
        source_packet=payload['source_packet'],started_wall=started,credentials_used=False))
    def request_stop(signum,frame): (root/'STOP').touch(exist_ok=True)
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,request_stop)
    error=None
    try:
        from session_policy import policy_for_admission
        policy=policy_for_admission(payload['formal_admission'])
        remaining=policy['scope_wall_seconds']-(time.time()-started)
        if remaining<=180:raise RuntimeError('NO_LEASE_REMAINING')
        command=[sys.executable,'-B',str(source/'runtime_bootstrap.py'),'--payload',str(root/'CLI_PAYLOAD.json')]
        with (out/'BOOTSTRAP.log').open('xb') as log:
            owned(command,
                root/'STOP',remaining,grace=180,lifecycle=out/'LIFECYCLE.json',stdout=log,stderr=subprocess.STDOUT,cwd=root)
    except BaseException as exc:error=type(exc).__name__;raise
    finally:
        if (root/'CLI_RESTORE.json').exists():shutil.copyfile(root/'CLI_RESTORE.json',out/'CLI_RESTORE.json')
        if (root/'formal_work').exists():
            inherited={digest(u) for u in scope['formal_batch'].get('previous_committed',[])}
            def ignore_prior(path,names):
                return inherited.intersection(names) if Path(path)==root/'formal_work/evaluation/episodes' else set()
            shutil.copytree(root/'formal_work',out/'formal_work',ignore=ignore_prior)
        save(out/'ENTRY_EXIT.json',dict(task_id=TASK,notebook_uuid=payload['notebook_uuid'],error_type=error,
            observed_wall=time.time(),formal_terminal_written=(root/'formal_work/WORKER_TERMINAL.json').exists(),scientific_complete=False,
            provider_release_confirmed=False,automatic_replay=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('supervise','restore','formal'));p.add_argument('--payload',required=True)
    a=p.parse_args();value=read(a.payload)
    {'supervise':supervise,'restore':exact_restore,'formal':formal}[a.mode](value)
