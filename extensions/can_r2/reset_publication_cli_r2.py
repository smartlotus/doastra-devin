"""C4 policy around the existing official CLI configuration and transport."""
from pathlib import Path
import hashlib
import importlib.util
import json
import math
from decimal import Decimal
import os
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
REPORT=ROOT/'reports/branch3_can_r2_20261020/can_publication_evidence_r2'
SESSION='doastra-can-publication-evidence-r2-20261021'
OWNER='01a15680-b37d-7193-9190-f5410765f9a7'
if '--can-publication-evidence-r2' in sys.argv:sys.argv.remove('--can-publication-evidence-r2')
spec=importlib.util.spec_from_file_location('can_existing_cli_library',ROOT/'extensions/can_r2/scripts/cli.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
base.PRIVATE=ROOT/'.runtime/can_r2_colab/can_publication_evidence_r2/private'
base.REPORT=REPORT;base.SESSION=SESSION;base.CONSTRUCTION=True
redact=base.redact
invocation=None


def configure():
    state=base.configure()
    if not getattr(state.client,'_can_reset_request_bound',False):
        from extensions.can_r2.c4_read_budget_r2 import bind_read_budget
        intent=REPORT/'ALLOCATION_REQUEST.json'
        hard=json.loads(intent.read_text())['epoch']+900 if intent.exists() else time.time()+180
        operation=os.environ.get('CAN_C4_API_DEADLINE')
        state.client._issue_request=bind_read_budget(state.client._issue_request,hard,operation_deadline=float(operation) if operation else None)
        state.client._can_reset_request_bound=True
    return state
def save(path,value):return base.save(path,value)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def owned_dns(session,assignments):
    base.invocation=invocation
    return base.owned_dns(session,assignments)


PRECISION_SOURCE='get_consumption_user_info.paid_compute_units_balance'


def budget_decision(grant,sample):
    if sample.get('precision_source')!=PRECISION_SOURCE:raise ValueError('Exact official numeric field required; display text forbidden')
    names=['original_account_baseline','shared_account_cap','package_account_baseline','package_shared_account_cap']
    values=[grant[k] for k in names]+[sample['balance']]
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in values):raise ValueError('Finite numeric budget fields required')
    old,oldcap,phase,cap,balance=map(lambda x:Decimal(str(x)),values)
    if old!=Decimal('195.77') or not 0<oldcap<=2 or not 0<=phase<=old or not 0<cap<=Decimal('.5'):raise ValueError('Original C4 cumulative baselines/caps must remain')
    if balance<0:raise ValueError('Negative balance')
    reason='ADMITTED'
    if balance>phase:reason='REAL_CREDIT_RECONCILIATION_REQUIRED'
    elif old-balance>=oldcap:reason='HISTORICAL_SHARED_CAP_REACHED'
    elif phase-balance>=cap:reason='C4_CUMULATIVE_SHARED_CAP_REACHED'
    return dict(decision='ADMIT' if reason=='ADMITTED' else 'STOP',reason=reason,precision_source=PRECISION_SOURCE,balance=sample['balance'],phase_baseline=float(phase),phase_drawdown=str(phase-balance),historical_drawdown=str(old-balance),prior_attempt_costs_preserved=True,own_endpoint_fee='UNKNOWN')


def cost_check(grant,balance):
    result=budget_decision(grant,dict(precision_source=PRECISION_SOURCE,balance=balance))
    if result['decision']!='ADMIT':raise ValueError(result['reason'])
    return result


def main():
    global invocation
    args=sys.argv[1:]
    if not args:raise ValueError('Command required')
    if args==['guard-status']:
        from extensions.can_r2.reset_publication_allocation_r2 import guard_alive
        value=guard_alive(REPORT);print(json.dumps(dict(status='GUARD_ALIVE' if value else 'GUARD_UNCONFIRMED',alive=value)))
        if not value:raise SystemExit(3)
        return
    if args==['inventory-json']:
        state=configure();rows=state.client.list_assignments()
        print(json.dumps(dict(status='OFFICIAL_ACCOUNT_INVENTORY',endpoints=[x.endpoint for x in rows],observed_epoch=time.time())));return
    if args==['reconcile-allocation']:
        from extensions.can_r2.reset_publication_allocation_r2 import reconcile,save as save_recovery
        import signal
        intent=json.loads((REPORT/'ALLOCATION_REQUEST.json').read_text());end=min(time.time()+40,intent['epoch']+900)
        signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Finite exact-notebook reconciliation')));signal.setitimer(signal.ITIMER_REAL,max(.01,end-time.time()))
        try:result=reconcile(REPORT,configure(),OWNER,SESSION,end)
        except Exception as exc:
            result=dict(status='ALLOCATION_UNKNOWN_NO_REPLAY',epoch=time.time(),error_type=type(exc).__name__,no_stop_other_endpoint=True)
            if not (REPORT/'ALLOCATION_UNKNOWN.json').exists():save_recovery(REPORT/'ALLOCATION_UNKNOWN.json',result)
        finally:signal.setitimer(signal.ITIMER_REAL,0)
        print(json.dumps(result))
        if result['status']!='OWN_ALLOCATION_BOUND_SAME_ATTEMPT':raise SystemExit(3)
        return
    if args==['budget-json']:
        try:
            state=configure();info=state.client.get_consumption_user_info()
            sample=dict(precision_source=PRECISION_SOURCE,balance=info.paid_compute_units_balance)
            result=budget_decision(json.loads((REPORT/'RESOURCE_GRANT.json').read_text()),sample)
            print(json.dumps(dict(status='EXACT_OFFICIAL_BUDGET_SAMPLE',sample_epoch=time.time(),**result)))
            return
        except Exception as exc:
            print(json.dumps(dict(status='BUDGET_SAMPLE_UNAVAILABLE',reason=type(exc).__name__,new_work_allowed=False)))
            raise SystemExit(3)
    help_only='--help' in args
    if not help_only:
        if args not in [['sessions'],['usage'],['version']]:
            if args[0] not in ['new','status','exec','upload','download','ls','stop']:raise ValueError('C4 existing CLI commands only; no mount/login')
            if [args[i+1] for i,x in enumerate(args[:-1]) if x in ['-s','--session']]!=[SESSION] or any(x.startswith(('--gpu','--tpu','--high-mem')) for x in args):raise ValueError('Exact C4 CPU only')
    invocation=REPORT/('CLI_INVOCATION_'+str(time.time_ns()));invocation.mkdir(parents=True)
    state=configure();command=args[0]
    allocation=REPORT/'ALLOCATION_REQUEST.json';binding=REPORT/'CPU_BINDING.json';preparation=REPORT/'CPU_PREPARATION_CONTRACT.json'
    if not help_only and command=='new':
        grant=json.loads((REPORT/'RESOURCE_GRANT.json').read_text());c=json.loads(preparation.read_text())
        if grant['status']!='PUBLIC_COORDINATOR_GRANTED_CAN_PUBLICATION_EVIDENCE_R2' or grant['owner_chat']!=OWNER:raise ValueError('Actual new C4 resource ticket required')
        for key,value in [('cpu_vms',1),('gpu_vms',0),('max_lease_seconds',900),('automatic_replacement',0)]:
            if grant[key]!=value:raise ValueError('C4 resource scope differs')
        if time.time()>grant['allocation_not_after_epoch'] or state.store.get(SESSION) is not None or allocation.exists() or binding.exists():raise ValueError('Expired or consumed allocation; no replacement')
        if c['job']!='CAN_RESET_COMPONENT_R1' or c['status']!='FROZEN_CAN_RESET_COMPONENT_R1' or c['resource_grant_sha256']!=sha(REPORT/'RESOURCE_GRANT.json'):raise ValueError('Exact frozen C4 contract required')
        from extensions.can_r2.reset_publication_binding_r2 import load_binding
        storage,auxiliary=load_binding(ROOT,REPORT)
        if c['storage']!=storage or c['auxiliary_files']!=auxiliary or grant['t0_receipt_sha256']!=storage['t0_sha256']:raise ValueError('Exact public storage/source binding required')
        for rel,h in c['local_sources'].items():
            if sha(ROOT/rel)!=h:raise ValueError('Frozen local source drift')
        info=state.client.get_consumption_user_info();cost=cost_check(grant,info.paid_compute_units_balance)
        save(invocation/'COST_ADMISSION.json',dict(status='ADMITTED',epoch=time.time(),**cost))
        inventory=state.client.list_assignments()
        save(allocation,dict(epoch=time.time(),session=SESSION,owner_chat=OWNER,intent_nonce=uuid.uuid4().hex,allocation_not_after_epoch=grant['allocation_not_after_epoch'],prior_endpoints=[a.endpoint for a in inventory],max_lease_seconds=900,own_fee='UNKNOWN_SHARED_ACCOUNT'))
        from extensions.can_r2.reset_publication_allocation_r2 import ensure_guard,install_capture
        # The SAME existing deadline controller is confirmed before assign().
        ensure_guard(ROOT,REPORT)
        if (REPORT/'RELEASE_READY.json').exists():raise RuntimeError('Closeout requested before allocation API')
        install_capture(REPORT,state,OWNER,SESSION)
    elif not help_only and command not in ['sessions','usage','version']:
        if command=='stop':
            from extensions.can_r2.reset_publication_allocation_r2 import release_owned
            print(json.dumps(release_owned(REPORT,state,OWNER,SESSION)));return
        b=json.loads(binding.read_text());session=state.get_session(SESSION);assignments=state.client.list_assignments()
        if b['owner_chat']!=OWNER or session.endpoint!=b['endpoint'] or session.endpoint not in [a.endpoint for a in assignments]:raise ValueError('Exact owned C4 endpoint required; no replacement')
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
        if not help_only and command=='new' and not binding.exists():
            # Caller/guard may reconcile this exact notebook later. Never infer
            # ownership from a newly appearing endpoint in shared inventory.
            save(invocation/'ALLOCATION_RESPONSE_UNBOUND.json',dict(epoch=time.time(),assign_call_recorded=(REPORT/'ASSIGN_CALL.json').exists(),no_new_replay=True))
    if error:raise error
    if command=='exec' and history.exists():
        outputs=[]
        with history.open('rb') as f:
            f.seek(offset)
            for line in f:outputs.extend(json.loads(line).get('outputs',[]))
        error=base.describe_remote_errors(command,outputs)
        if error:save(invocation/'REMOTE_ERROR.json',error);raise RuntimeError('Remote Python error; no replay')


if __name__=='__main__':main()
