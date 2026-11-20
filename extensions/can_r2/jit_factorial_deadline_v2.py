"""Existing local WSL release pattern, scoped to the new granted CPU."""
from pathlib import Path
import json
import os
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from extensions.can_r2.jit_factorial_cli_v2 import budget_decision,PRECISION_SOURCE
R=ROOT/'reports/branch3_can_r2_20261020/jit_factorial_v2'
SESSION='doastra-can-c2-jit-factorial-v2-20261021'


def save(p,value):
    with p.open('x') as f:json.dump(value,f,indent=2)


def ready(value):
    try:save(R/'RELEASE_READY.json',value)
    except FileExistsError:pass


def qualified_budget_sample(completed,grant,now=None):
    if completed.returncode!=0:raise ValueError('Official precise budget request failed')
    value=json.loads(completed.stdout.strip().splitlines()[-1])
    now=time.time() if now is None else now
    if value.get('status')!='EXACT_OFFICIAL_BUDGET_SAMPLE' or value.get('precision_source')!=PRECISION_SOURCE or not 0<=now-value['sample_epoch']<=35:raise ValueError('Missing, unqualified or stale exact numeric sample')
    return budget_decision(grant,value),value


def main():
    b=json.loads((R/'CPU_BINDING.json').read_text());g=json.loads((R/'RESOURCE_GRANT.json').read_text())
    assert b['owner_chat']=='01a15680-b37d-7193-9190-f5410765f9a7' and b['session']==SESSION
    save(R/'DEADLINE_OWNER.json',dict(pid=os.getpid(),epoch=time.time(),endpoint=b['endpoint'],release_at=b['allocation_epoch']+780,hard_deadline=b['allocation_epoch']+900))
    cli=[sys.executable,'-B',str(ROOT/'extensions/can_r2/jit_factorial_cli_v2.py'),'--jit-factorial-v2'];last=0.
    while not (R/'RELEASE_READY.json').exists() and time.time()<b['allocation_epoch']+780:
        if time.time()-last>=60:
            last=time.time()
            try:
                p=subprocess.run(cli+['budget-json'],cwd=ROOT,capture_output=True,text=True,timeout=30)
                save(R/('EXACT_BUDGET_'+str(time.time_ns())+'.json'),dict(epoch=time.time(),exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr))
                verdict,value=qualified_budget_sample(p,g)
                if verdict['decision']!='ADMIT':
                    ready(dict(status=verdict['reason'],epoch=time.time(),exact_budget=value,costs_preserved=True))
            except (subprocess.TimeoutExpired,ValueError,KeyError,IndexError):
                ready(dict(status='PRECISE_BUDGET_UNAVAILABLE_STOP_NEW_WORK',epoch=time.time(),costs_preserved=True))
        time.sleep(2)
    if not (R/'RELEASE_READY.json').exists():ready(dict(status='DEADLINE_CLOSEOUT_120SECOND_RESERVE',epoch=time.time(),no_new_work=True))
    attempts=[]
    for _ in range(2):
        try:
            p=subprocess.run(cli+['stop','-s',SESSION],cwd=ROOT,capture_output=True,text=True,timeout=60)
            attempts.append(dict(epoch=time.time(),exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr))
            if p.returncode==0:break
        except subprocess.TimeoutExpired:attempts.append(dict(epoch=time.time(),status='STOP_TIMEOUT_NOT_RELEASE_PROOF'))
    save(R/'RELEASE_COMMAND.json',dict(endpoint=b['endpoint'],attempts=attempts,seconds_since_allocation=time.time()-b['allocation_epoch']))
    p=subprocess.run(cli+['sessions'],cwd=ROOT,capture_output=True,text=True,timeout=60)
    save(R/'POST_RELEASE_INVENTORY.json',dict(epoch=time.time(),exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr,owned_endpoint=b['endpoint']))


if __name__=='__main__':main()
