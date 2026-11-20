"""Finite Kaggle ACT019 entry. No refresh credentials, upload or provider release."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ENV_SHA='008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c'
SPEC={'versions':{'lerobot':'0.4.4'},'lerobot_source_hashes':{'policies/act/modeling_act.py':'69301fff11cbb8f4ba7bfe473a55ba488c3d2f89c25ecdfe512347a93b4ad04f'}}
OUTPUTS=('ROWS.jsonl','EVENTS.jsonl','ERRORS.jsonl','TERMINAL.json','CHILD_RETURN.json','EXIT_UNCONFIRMED.json','INPUT_RESOLUTION.json','DATA_RESTORE.json')


def save(path,value):
    with Path(path).open('x',encoding='utf8') as f:json.dump(value,f,indent=2,allow_nan=False)


def budgets(started,now):
    # A one-second conservative handoff allowance prevents the legacy worker's
    # internal start timestamp from extending the notebook's absolute deadlines.
    result=dict(setup_seconds=started+900-now-1,total_seconds=started+1788-now-1)
    if not all(math.isfinite(v) and v>0 for v in result.values()):raise TimeoutError('SETUP_EXHAUSTED')
    return result


def validate_short(value,remaining,now=None):
    from research.pusht_formal_act_20261024.runtime_assets.drive_transport import SCOPES
    now=time.time() if now is None else now
    if set(value)!={'access_token','expires_at_epoch','scopes'}:raise ValueError('SHORT_ONLY')
    expiry=value['expires_at_epoch']
    if not isinstance(expiry,(float,int)) or not math.isfinite(expiry) or expiry<=now+remaining+60:raise ValueError('SHORT_EXPIRES_BEFORE_SETUP')
    if not isinstance(value['access_token'],str) or not value['access_token'] or not set(SCOPES)<=set(value['scopes']):raise ValueError('SHORT_INVALID')
    return value


def make_api():
    from research.pusht_formal_act_20261024.runtime_assets.drive_transport import DriveAPI,ShortAuth
    auth=ShortAuth(os.environ['ACT019_SHORT_PATH']);auth.bearer()
    return DriveAPI(auth)


def read_short(path,expected_sha,remaining):
    path=Path(path)
    if not path.is_file() or path.is_symlink():raise ValueError('REGULAR_SHORT_MOUNT_REQUIRED')
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('SHORT_MOUNT_SHA')
    return validate_short(json.loads(raw),remaining)


def bounded(argv,cwd,env,deadline,stop,log):
    if Path(stop).exists() or time.monotonic()>=deadline:raise TimeoutError('STOP_OR_DEADLINE')
    with Path(log).open('xb') as stream:
        p=subprocess.Popen(argv,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while True:
                remaining=deadline-time.monotonic()
                if Path(stop).exists() or remaining<=0:raise TimeoutError('STOP_OR_DEADLINE')
                try:p.wait(timeout=min(1,remaining));break
                except subprocess.TimeoutExpired:pass
        finally:
            # Only this newly created session; bounded reap, no provider claim.
            try:os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                try:p.wait(timeout=2)
                except subprocess.TimeoutExpired:raise RuntimeError('OWNED_PROCESS_EXIT_UNCONFIRMED')
            # Descendants can outlive the leader: close the original session too.
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
    return p.returncode


def collect(worker,logs,output,secret):
    output=Path(output);output.mkdir(exist_ok=False);inventory=[]
    candidates=[(Path(worker)/name,name) for name in OUTPUTS]
    candidates += [(Path(logs)/name,name) for name in ('SETUP.log','WORKER.log')]
    for path,name in candidates:
        if not path.is_file() or path.is_symlink():continue
        if path.stat().st_size>4*1024**2:raise ValueError('OUTPUT_TOO_LARGE')
        raw=path.read_bytes()
        if secret and secret.encode() in raw:raise ValueError('SECRET_IN_OUTPUT')
        (output/name).write_bytes(raw)
        inventory.append(dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    save(output/'INVENTORY.json',dict(files=inventory,payload_bytes=0,credentials_included=False))
    return inventory


def run_worker(source,scratch,started):
    from research.act_continuation_20261027.runtime024.worker import run
    cfg=dict(source_root=source,output=str(Path(scratch)/'worker'),stop_path=str(Path(scratch)/'STOP'),
             api_factory='research.act_continuation_20261027.cloud026.entry:make_api',**budgets(started,time.monotonic()))
    return run(cfg)


def notebook_main(source,scratch,output,environment,started,short_path,short_sha):
    source=Path(source).resolve();scratch=Path(scratch).resolve();output=Path(output).resolve()
    scratch.mkdir(exist_ok=False);output.mkdir(exist_ok=False)
    slot=scratch/'short.json';token='';status='FAILED'
    save(output/'CLOCK.json',dict(started_monotonic=started,total_seconds=2400,setup_seconds=900,inference_seconds=900,
                                closeout_reserved_seconds=600,automatic_replay=False))
    env=dict(os.environ,PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',PIP_NO_INDEX='1',
             CUDA_VISIBLE_DEVICES='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',ACT019_SHORT_PATH=str(slot))
    try:
        remaining=budgets(started,time.monotonic())['setup_seconds']
        short=read_short(short_path,short_sha,remaining);token=short['access_token']
        fd=os.open(slot,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'w') as f:json.dump(short,f)
        runtime=scratch/'runtime'
        code='from research.kaggle_adapter_20261024.environment import prepare; import json,sys; prepare(sys.argv[1],sys.argv[2],sys.argv[3],json.loads(sys.argv[4]))'
        rc=bounded([sys.executable,'-B','-c',code,str(environment),str(runtime),ENV_SHA,json.dumps(SPEC)],source,env,started+895,scratch/'STOP',scratch/'SETUP.log')
        if rc:raise RuntimeError('ENVIRONMENT_FAILED')
        budgets(started,time.monotonic())
        argv=[str(runtime/'venv/bin/python'),'-B','-m','research.act_continuation_20261027.cloud026.entry',
              '--source',str(source),'--scratch',str(scratch),'--started',str(started)]
        rc=bounded(argv,source,env,started+1792,scratch/'STOP',scratch/'WORKER.log')
        status='WORKER_EXITED' if rc==0 else 'WORKER_FAILED'
    except BaseException as exc:
        save(output/'FAILURE.json',dict(type=type(exc).__name__,automatic_replay=False))
    finally:
        slot.unlink(missing_ok=True)
        try:
            if time.monotonic()>=started+2400:raise TimeoutError('CLOSEOUT_EXHAUSTED')
            collect(scratch/'worker',scratch,output/'results',token)
        except BaseException as exc:
            status='CLOSEOUT_FAILED';save(output/'CLOSEOUT_FAILURE.json',dict(type=type(exc).__name__))
        save(output/'NOTEBOOK_TERMINAL.json',dict(status=status,elapsed_seconds=time.monotonic()-started,
              scientific_result_verified=False,provider_release_verified=False,persistence_verified=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--scratch',required=True);p.add_argument('--started',required=True,type=float)
    p.add_argument('--environment');p.add_argument('--output');p.add_argument('--short-path');p.add_argument('--short-sha')
    a=p.parse_args()
    if a.environment:
        if not all((a.output,a.short_path,a.short_sha)):p.error('Pinned short path/SHA and output required')
        notebook_main(a.source,a.scratch,a.output,a.environment,a.started,a.short_path,a.short_sha)
    else:
        r=run_worker(a.source,a.scratch,a.started)
        raise SystemExit(0 if r['status']=='COMPLETE_FIXED_384' else 2)
