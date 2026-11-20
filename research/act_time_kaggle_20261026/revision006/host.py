"""Root-only bounded host exchange for the one prospective006 execution."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from research.act_time_20261021.formal_contract import read,digest,file_sha
from research.act_time_20261021.formal_access import credential
from research.act_time_20261021.formal_ledger import durable_new
from research.act_time_kaggle_20261026.revision003.boundary_mailbox import serve_request,ExistingWindowsProducer
from research.act_time_kaggle_20261026.revision005.host import setup_host,process_identity,ROOT
from research.act_time_kaggle_20261026.revision006.worker import validate,PLAN_ID


def working_guard(bootstrap,private):
    """Copy once inside protected host root; service may advance this work slot."""
    target=Path(private)/'WORKING_ACCESS.json'
    fd=os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb') as output:
        output.write(Path(bootstrap).read_bytes());output.flush();os.fsync(output.fileno())
    if file_sha(target)!=file_sha(bootstrap):raise ValueError('Working guard copy differs')
    return target


def serve_child(config_path,private,guard):
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    cfg=read(config_path);validate(cfg);private=Path(private);guard=Path(guard)
    claim=read(private/'CLAIM.json')
    if claim['parent']['pid']!=os.getppid() or claim['nonce']!=cfg['nonce']:
        raise ValueError('Exact claimed parent required')
    durable_new(private/'SERVICE_ENTERED.json',dict(nonce=cfg['nonce'],owner=process_identity()))
    mailbox=setup_host(dict(cfg,launch_nonce=cfg['nonce']),private,guard)
    requests=['prospective-qualification']+cfg['units']
    end=time.monotonic()+cfg['wall_seconds'];producer=ExistingWindowsProducer(ROOT)
    def protection(path):protect(path if Path(path).is_dir() else Path(path).parent)
    completed=[];index=0;pause=3
    while time.monotonic()<end:
        if (private/'STOP').exists():return dict(status='HOST_STOP_NO_REENTRY',completed=completed)
        terminal=private/'TERMINAL.json'
        try:mailbox.download(mailbox.base+'/TERMINAL.json',terminal)
        except FileNotFoundError:pass
        else:
            result=read(terminal)
            if result.get('nonce')!=cfg['nonce']:raise ValueError('Foreign terminal')
            return dict(status='WORKER_TERMINAL_OBSERVED',worker=result,completed=completed)
        if index<len(requests):
            rid=f'{index+1:03d}-'+digest(requests[index])[:16]
            try:
                done=serve_request(rid,mailbox=mailbox,identity=cfg['identity'],private=private,
                    guard_access=guard,producer=producer,protect_fn=protection)
            except FileNotFoundError:done=False
            if done:completed.append(rid);index+=1;pause=3;continue
        time.sleep(min(pause,max(0,end-time.monotonic())));pause=min(15,pause*2)
    return dict(status='HOST_DEADLINE_UNKNOWN_NO_REENTRY',completed=completed)


def serve(config_path,private,guard):
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    cfg=read(config_path);validate(cfg);private=Path(private).resolve();guard=Path(guard).resolve()
    private.relative_to(ROOT/'.runtime');guard.relative_to(ROOT/'.runtime')
    if guard==ExistingWindowsProducer(ROOT).target:raise ValueError('Separate bootstrap guard required')
    credential(guard,cfg['bootstrap_sha256'],time.time()+420)
    # Claim the one new qualification identity, not just an arbitrarily new nonce.
    claim_root=ROOT/'.runtime/act_time_kaggle_20261026/prospective006_claims'
    durable_new(claim_root/(PLAN_ID+'.json'),dict(nonce=cfg['nonce'],parent=process_identity(),
        config_sha256=__import__('hashlib').sha256(Path(config_path).read_bytes()).hexdigest(),private=str(private)))
    private.mkdir(parents=True,exist_ok=False);protect(private)
    work_guard=working_guard(guard,private)
    durable_new(private/'CLAIM.json',dict(nonce=cfg['nonce'],parent=process_identity()))
    argv=[sys.executable,'-B','-m','research.act_time_kaggle_20261026.revision006.host',
          'child','--config',str(Path(config_path).resolve()),'--private',str(private),'--guard',str(work_guard)]
    with (private/'stdout.log').open('xb') as out,(private/'stderr.log').open('xb') as err:
        child=subprocess.Popen(argv,stdout=out,stderr=err,stdin=subprocess.DEVNULL)
        durable_new(private/'CHILD.json',dict(pid=child.pid,parent=process_identity()))
        try:code=child.wait(timeout=cfg['wall_seconds'])
        except subprocess.TimeoutExpired:
            child.kill();child.wait(timeout=10);code=child.returncode
        result=dict(status='HOST_EXIT_NO_REENTRY',exit_code=code,nonce=cfg['nonce'])
        durable_new(private/'EXIT.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['serve','child'])
    p.add_argument('--config',required=True);p.add_argument('--private',required=True);p.add_argument('--guard',required=True)
    a=p.parse_args()
    result=serve(a.config,a.private,a.guard) if a.command=='serve' else serve_child(a.config,a.private,a.guard)
    if a.command=='child':durable_new(Path(a.private)/'RESULT.json',result)
    print(json.dumps(result))
