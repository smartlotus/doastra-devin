"""C2 policy around the existing official CLI configuration and transport."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
REPORT=ROOT/'reports/branch3_can_r2_20261020/jit_factorial_v1'
SESSION='doastra-can-c2-jit-factorial-v1-20261021'
OWNER='01a15680-b37d-7193-9190-f5410765f9a7'
if '--jit-factorial-v1' in sys.argv:sys.argv.remove('--jit-factorial-v1')
spec=importlib.util.spec_from_file_location('can_existing_cli_library',ROOT/'extensions/can_r2/scripts/cli.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
base.PRIVATE=ROOT/'.runtime/can_r2_colab/jit_factorial_v1/private'
base.REPORT=REPORT;base.SESSION=SESSION;base.CONSTRUCTION=True
redact=base.redact
invocation=None


def configure():return base.configure()
def save(path,value):return base.save(path,value)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def owned_dns(session,assignments):
    base.invocation=invocation
    return base.owned_dns(session,assignments)


def cost_check(grant,balance):
    from extensions.can_r2.cost_admission import check_shared_budget
    if grant['original_account_baseline']!=195.77 or not 0<grant['shared_account_cap']<=2:raise ValueError('Original cumulative cap must remain')
    if not 0<grant['package_shared_account_cap']<=.15:raise ValueError('C2 package cap exceeded')
    if balance>grant['package_account_baseline']:raise ValueError('Credit/cost attribution requires public reconciliation')
    return dict(cumulative=check_shared_budget(195.77,balance,grant['shared_account_cap']),package=check_shared_budget(grant['package_account_baseline'],balance,grant['package_shared_account_cap']))


def main():
    global invocation
    args=sys.argv[1:]
    if not args:raise ValueError('Command required')
    help_only='--help' in args
    if not help_only:
        if args not in [['sessions'],['usage'],['version']]:
            if args[0] not in ['new','status','exec','upload','download','ls','stop']:raise ValueError('C2 existing CLI commands only; no mount/login')
            if [args[i+1] for i,x in enumerate(args[:-1]) if x in ['-s','--session']]!=[SESSION] or any(x.startswith(('--gpu','--tpu','--high-mem')) for x in args):raise ValueError('Exact C2 CPU only')
    invocation=REPORT/('CLI_INVOCATION_'+str(time.time_ns()));invocation.mkdir(parents=True)
    state=configure();command=args[0]
    allocation=REPORT/'ALLOCATION_REQUEST.json';binding=REPORT/'CPU_BINDING.json';preparation=REPORT/'CPU_PREPARATION_CONTRACT.json'
    if not help_only and command=='new':
        grant=json.loads((REPORT/'RESOURCE_GRANT.json').read_text());c=json.loads(preparation.read_text())
        if grant['status']!='PUBLIC_COORDINATOR_GRANTED_CAN_C2_JIT_FACTORIAL' or grant['owner_chat']!=OWNER:raise ValueError('Actual new C2 resource ticket required')
        for key,value in [('cpu_vms',1),('gpu_vms',0),('max_lease_seconds',900),('automatic_replacement',0)]:
            if grant[key]!=value:raise ValueError('C2 resource scope differs')
        if time.time()>grant['allocation_not_after_epoch'] or state.store.get(SESSION) is not None or allocation.exists() or binding.exists():raise ValueError('Expired or consumed allocation; no replacement')
        if c['job']!='CAN_C2_JIT_FACTORIAL_V1' or c['status']!='FROZEN_CAN_C2_JIT_FACTORIAL' or c['resource_grant_sha256']!=sha(REPORT/'RESOURCE_GRANT.json'):raise ValueError('Exact frozen C2 contract required')
        from extensions.can_r2.jit_factorial_binding import load_binding
        storage,auxiliary=load_binding(ROOT,REPORT)
        if c['storage']!=storage or c['auxiliary_files']!=auxiliary or grant['t0_receipt_sha256']!=storage['t0_sha256']:raise ValueError('Exact public storage/source binding required')
        for rel,h in c['local_sources'].items():
            if sha(ROOT/rel)!=h:raise ValueError('Frozen local source drift')
        info=state.client.get_consumption_user_info();cost=cost_check(grant,info.paid_compute_units_balance)
        save(invocation/'COST_ADMISSION.json',dict(status='ADMITTED',epoch=time.time(),**cost))
        inventory=state.client.list_assignments()
        save(allocation,dict(epoch=time.time(),session=SESSION,owner_chat=OWNER,prior_endpoints=[a.endpoint for a in inventory],max_lease_seconds=900,own_fee='UNKNOWN_SHARED_ACCOUNT'))
    elif not help_only and command not in ['sessions','usage','version']:
        b=json.loads(binding.read_text());session=state.get_session(SESSION);assignments=state.client.list_assignments()
        if b['owner_chat']!=OWNER or session.endpoint!=b['endpoint'] or session.endpoint not in [a.endpoint for a in assignments]:raise ValueError('Exact owned C2 endpoint required; no replacement')
        if command=='stop' and not (REPORT/'RELEASE_READY.json').exists():raise ValueError('Closeout/release readiness required')
        if command not in ['stop','status','download','ls'] and time.time()>b['allocation_epoch']+900:raise TimeoutError('Only closeout/release after lease')
        if command not in ['stop','status']:owned_dns(session,assignments)
        if command=='exec':session.session_id=None;state.store.add(session)
    history=base.PRIVATE/'history'/(SESSION+'.jsonl');offset=history.stat().st_size if history.exists() else 0
    import colab_cli.cli as upstream
    upstream.setup_logging=lambda _:None
    sys.argv=['colab','--auth=oauth2','--config',str(base.PRIVATE/'sessions.json'),*args]
    error=None
    try:upstream.main()
    except SystemExit as exc:
        if exc.code not in (0,None):error=exc
    finally:
        if not help_only and command=='new':
            session=state.store.get(SESSION)
            if session is not None:
                reservation=json.loads(allocation.read_text())
                if session.endpoint in reservation['prior_endpoints'] or session.accelerator not in ('NONE','',None):raise ValueError('New reserved CPU scope differs')
                save(binding,dict(owner_chat=OWNER,session=SESSION,endpoint=session.endpoint,hardware='CPU',allocation_epoch=reservation['epoch'],contract_sha256=sha(preparation)))
    if error:raise error
    if command=='exec' and history.exists():
        outputs=[]
        with history.open('rb') as f:
            f.seek(offset)
            for line in f:outputs.extend(json.loads(line).get('outputs',[]))
        error=base.describe_remote_errors(command,outputs)
        if error:save(invocation/'REMOTE_ERROR.json',error);raise RuntimeError('Remote Python error; no replay')


if __name__=='__main__':main()
