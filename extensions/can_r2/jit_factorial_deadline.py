"""Existing local WSL release pattern, scoped to the new granted CPU."""
from pathlib import Path
import json
import os
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
R=ROOT/'reports/branch3_can_r2_20261020/jit_factorial_v1'
SESSION='doastra-can-c2-jit-factorial-v1-20261021'


def save(p,value):
    with p.open('x') as f:json.dump(value,f,indent=2)


def ready(value):
    try:save(R/'RELEASE_READY.json',value)
    except FileExistsError:pass


def main():
    b=json.loads((R/'CPU_BINDING.json').read_text());g=json.loads((R/'RESOURCE_GRANT.json').read_text())
    assert b['owner_chat']=='01a15680-b37d-7193-9190-f5410765f9a7' and b['session']==SESSION
    save(R/'DEADLINE_OWNER.json',dict(pid=os.getpid(),epoch=time.time(),endpoint=b['endpoint'],release_at=b['allocation_epoch']+780,hard_deadline=b['allocation_epoch']+900))
    cli=[sys.executable,'-B',str(ROOT/'extensions/can_r2/jit_factorial_cli.py'),'--jit-factorial-v1'];last=0.
    while not (R/'RELEASE_READY.json').exists() and time.time()<b['allocation_epoch']+780:
        if time.time()-last>=60:
            last=time.time()
            try:
                p=subprocess.run(cli+['usage'],cwd=ROOT,capture_output=True,text=True,timeout=30)
                save(R/('USAGE_'+str(time.time_ns())+'.json'),dict(epoch=time.time(),exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr))
                match=re.search(r'Current balance:\s*([0-9.]+)',p.stdout)
                if match and (g['original_account_baseline']-float(match[1])>=g['shared_account_cap'] or g['package_account_baseline']-float(match[1])>=g['package_shared_account_cap'] or float(match[1])>g['package_account_baseline']):
                    ready(dict(status='GRANTED_SHARED_ACCOUNT_CU_CEILING',epoch=time.time(),own_fee='UNKNOWN',baseline=g['original_account_baseline'],cap=g['shared_account_cap']))
            except subprocess.TimeoutExpired:pass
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
