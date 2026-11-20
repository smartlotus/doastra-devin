"""Same C4 lease owner starts before assign; all closeout shares one hard end."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from extensions.can_r2.reset_publication_allocation_r2 import save,ticks
from extensions.can_r2.reset_publication_cli_r2 import budget_decision,PRECISION_SOURCE
R=ROOT/'reports/branch3_can_r2_20261020/can_publication_evidence_r2'
SESSION='doastra-can-publication-evidence-r2-20261021'

def ready(value):
    try:save(R/'RELEASE_READY.json',value)
    except FileExistsError:pass

def bounded_call(cli,args,absolute_end,max_wait,runner=subprocess.run,clock=time.time):
    remaining=absolute_end-clock()
    if remaining<=0:raise TimeoutError('Absolute C4 command budget exhausted')
    return runner(cli+args,cwd=ROOT,capture_output=True,text=True,timeout=min(max_wait,remaining),env=dict(os.environ,CAN_C4_API_DEADLINE=str(absolute_end)))

def qualified_budget_sample(completed,grant,now=None):
    if completed.returncode!=0:raise ValueError('Official precise budget request failed')
    value=json.loads(completed.stdout.strip().splitlines()[-1]);now=time.time() if now is None else now
    if value.get('status')!='EXACT_OFFICIAL_BUDGET_SAMPLE' or value.get('precision_source')!=PRECISION_SOURCE or not 0<=now-value['sample_epoch']<=35:raise ValueError('Missing or stale exact numeric budget sample')
    return budget_decision(grant,value),value

def release_flow(cli,binding,hard,runner=subprocess.run,clock=time.time):
    """No per-retry reset; inventory receives only the remaining hard budget."""
    attempts=[];inventories=[];remaining=max(0.,hard-clock());stop_end=hard-min(30.,remaining/3)
    for _ in range(2):
        if clock()>=stop_end:break
        try:
            p=bounded_call(cli,['stop','-s',SESSION],stop_end,60,runner,clock)
            attempts.append(dict(epoch=clock(),exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr))
            if p.returncode==0:break
        except (subprocess.TimeoutExpired,TimeoutError):attempts.append(dict(epoch=clock(),status='STOP_TIMEOUT_RELEASE_UNKNOWN'))
    absent=False
    for _ in range(2):
        if clock()>=hard:break
        try:
            p=bounded_call(cli,['inventory-json'],hard,30,runner,clock)
            row=dict(epoch=clock(),exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr);inventories.append(row)
            if p.returncode==0:
                value=json.loads(p.stdout.strip().splitlines()[-1])
                absent=value.get('status')=='OFFICIAL_ACCOUNT_INVENTORY' and binding['endpoint'] not in value['endpoints']
                if absent:break
        except (subprocess.TimeoutExpired,TimeoutError,ValueError,KeyError,IndexError):inventories.append(dict(epoch=clock(),status='INVENTORY_UNCONFIRMED'))
    return dict(status='RELEASE_CONFIRMED_BY_OFFICIAL_ABSENCE' if absent else 'RELEASE_UNKNOWN',endpoint=binding['endpoint'],attempts=attempts,inventories=inventories,hard_deadline=hard,closed_epoch=clock(),client_wait_past_hard_seconds=max(0.,clock()-hard),provider_release_guaranteed=absent)

def main():
    intent=json.loads((R/'ALLOCATION_REQUEST.json').read_text());g=json.loads((R/'RESOURCE_GRANT.json').read_text())
    if intent['owner_chat']!='01a15680-b37d-7193-9190-f5410765f9a7' or intent['session']!=SESSION:raise ValueError('Wrong lease intent')
    hard=intent['epoch']+900;trigger=intent['epoch']+780
    save(R/'DEADLINE_OWNER.json',dict(pid=os.getpid(),start_ticks=ticks(os.getpid()),epoch=time.time(),intent_nonce=intent['intent_nonce'],session=SESSION,release_at=trigger,hard_deadline=hard,starts_before_assign=True))
    cli=[sys.executable,'-B',str(ROOT/'extensions/can_r2/reset_publication_cli_r2.py'),'--can-publication-evidence-r2'];last=0.
    while not (R/'RELEASE_READY.json').exists() and time.time()<trigger:
        if time.time()-last>=60:
            last=time.time()
            try:
                p=bounded_call(cli,['budget-json'],min(hard-90,time.time()+30),30)
                save(R/('EXACT_BUDGET_'+str(time.time_ns())+'.json'),dict(epoch=time.time(),exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr))
                verdict,value=qualified_budget_sample(p,g)
                if verdict['decision']!='ADMIT':ready(dict(status=verdict['reason'],epoch=time.time(),exact_budget=value,costs_preserved=True))
            except (subprocess.TimeoutExpired,TimeoutError,ValueError,KeyError,IndexError):ready(dict(status='PRECISE_BUDGET_UNAVAILABLE_STOP_NEW_WORK',epoch=time.time(),costs_preserved=True))
        time.sleep(min(2,max(0.,trigger-time.time())))
    if not (R/'RELEASE_READY.json').exists():ready(dict(status='C4_DEADLINE_CLOSEOUT_300SECOND_RESERVE',epoch=time.time(),no_new_work=True))
    if not (R/'CPU_BINDING.json').exists() and time.time()<hard-60:
        try:bounded_call(cli,['reconcile-allocation'],min(time.time()+45,hard-60),45)
        except (subprocess.TimeoutExpired,TimeoutError):pass
    if (R/'CPU_BINDING.json').exists():
        binding=json.loads((R/'CPU_BINDING.json').read_text());result=release_flow(cli,binding,hard)
    else:
        result=dict(status='ALLOCATION_UNKNOWN_NO_UNPROVEN_STOP' if (R/'ASSIGN_CALL.json').exists() else 'ASSIGN_NOT_CALLED_NO_VM_REQUESTED',hard_deadline=hard,closed_epoch=time.time(),no_other_endpoint_stopped=True)
    save(R/'RELEASE_COMMAND.json',result)
    save(R/'POST_RELEASE_INVENTORY.json',dict(epoch=time.time(),owned_endpoint=result.get('endpoint'),owned_endpoint_absent_verified=result.get('provider_release_guaranteed',False),observations=result.get('inventories',[]),status=result['status']))

if __name__=='__main__':main()
