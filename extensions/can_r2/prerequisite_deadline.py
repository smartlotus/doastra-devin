"""Bounded release controller for this one explicitly authorized CPU only."""
from pathlib import Path
import json
import os
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
VERSION='v2' if '--repair-v2' in sys.argv else 'v1'
R=ROOT/('reports/branch3_can_r2_20261020/c1_prerequisite_c_'+VERSION)
SESSION='doastra-can-c1-prerequisite-c-'+VERSION+'-20261021'


def save(p,value):
    with p.open('x',encoding='utf8') as f:json.dump(value,f,indent=2)


def main():
    b=json.loads((R/'CPU_BINDING.json').read_text())
    sys.path.insert(0,str(ROOT))
    from extensions.can_r2.cost_admission import preparation_contract_path,shared_cost_policy
    path=preparation_contract_path(R) if VERSION=='v2' else R/'CPU_PREPARATION_CONTRACT.json'
    c=json.loads(path.read_text());resources=c['resources_proposal']
    release_at=b['allocation_epoch']+resources['release_trigger_after_allocation']
    hard_deadline=b['allocation_epoch']+resources['hard_release_after_allocation']
    assert b['owner_chat']=='01a15680-b37d-7193-9190-f5410765f9a7' and b['session']==SESSION
    save(R/'DEADLINE_OWNER.json',dict(pid=os.getpid(),epoch=time.time(),endpoint=b['endpoint'],release_at=release_at,hard_deadline=hard_deadline))
    cli=[sys.executable,'-B',str(ROOT/'extensions/can_r2/scripts/cli.py'),'--c1-prerequisite-c-'+VERSION]
    last_usage=0.0
    policy=shared_cost_policy(R,c)
    baseline=policy['baseline'];cap=policy['cap']
    while not (R/'RELEASE_READY.json').exists() and time.time()<release_at:
        if time.time()-last_usage>=60:
            last_usage=time.time()
            try:
                usage=subprocess.run(cli+['usage'],cwd=ROOT,capture_output=True,text=True,timeout=30)
                match=re.search(r'Current balance:\s*([0-9.]+)',usage.stdout)
                save(R/('USAGE_'+str(time.time_ns())+'.json'),dict(epoch=time.time(),exit_code=usage.returncode,stdout=usage.stdout,stderr=usage.stderr))
                if match and baseline-float(match[1])>=cap:
                    save(R/'RELEASE_READY.json',dict(status='CONSERVATIVE_ACCOUNT_CU_CAP',epoch=time.time(),isolated_own_cu='UNKNOWN',baseline=baseline,cap=cap,reason='Approved shared-account CU decrease ceiling reached'))
            except subprocess.TimeoutExpired:pass
        time.sleep(2)
    if not (R/'RELEASE_READY.json').exists():
        save(R/'RELEASE_READY.json',dict(status='BOUNDED_DEADLINE_RESCUE',epoch=time.time(),environment_persistence='UNKNOWN_UNLESS_DRIVE_RECEIPT_EXISTS',reason='300-second release reserve; no lease expansion',endpoint=b['endpoint']))
    attempts=[]
    for i in range(2):
        try:
            p=subprocess.run(cli+['stop','-s',SESSION],cwd=ROOT,capture_output=True,text=True,timeout=60)
            attempts.append(dict(epoch=time.time(),exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr))
            if p.returncode==0:break
        except subprocess.TimeoutExpired:attempts.append(dict(epoch=time.time(),status='STOP_TIMEOUT_NOT_PROOF_OF_RELEASE'))
    save(R/'RELEASE_COMMAND.json',dict(endpoint=b['endpoint'],attempts=attempts,seconds_since_allocation=time.time()-b['allocation_epoch']))
    # Server inventory is the final authority; do not infer release from process exit.
    p=subprocess.run(cli+['sessions'],cwd=ROOT,capture_output=True,text=True,timeout=60)
    save(R/'POST_RELEASE_INVENTORY.json',dict(epoch=time.time(),exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr,owned_endpoint=b['endpoint']))
    print(json.dumps(dict(status='RELEASE_COMMANDS_FINISHED_VERIFY_INVENTORY',endpoint=b['endpoint'])))


if __name__=='__main__':main()
