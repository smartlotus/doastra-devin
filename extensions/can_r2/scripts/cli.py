"""Can-only official CLI adapter. Never controls other owners' assignments."""
from pathlib import Path
import hashlib
import json
import logging
import os
import sys
import time
import traceback
import socket
import urllib.request
import urllib.parse
import re
import io

ROOT = Path(__file__).resolve().parents[3]
PRIVATE = ROOT / '.runtime/can_r2_colab/private'
REPORT = ROOT / 'reports/branch3_can_r2_20261020'
SESSION = 'doastra-can-r2-cpu-20261020'
OWNER = '01a15680-b37d-7193-9190-f5410765f9a7'
FILE_ENTRY = '--file-entry-v1' in sys.argv
CONSTRUCTION = '--construction-diag-v1' in sys.argv
if CONSTRUCTION:
    if any(x in sys.argv for x in ('--file-entry-v1','--c1-prepare-v1','--c1-repair-v2','--c1-recovery-v3','--c1-prerequisite-c-v1','--c1-prerequisite-c-v2')):raise RuntimeError('One independent Can scope only')
    sys.argv.remove('--construction-diag-v1')
C1_PREREQUISITE_V2 = '--c1-prerequisite-c-v2' in sys.argv
C1_PREREQUISITE = '--c1-prerequisite-c-v1' in sys.argv or C1_PREREQUISITE_V2
C1_RECOVERY_V3 = '--c1-recovery-v3' in sys.argv
C1_REPAIR = '--c1-repair-v2' in sys.argv or C1_RECOVERY_V3
C1_PREP = '--c1-prepare-v1' in sys.argv or C1_REPAIR or C1_PREREQUISITE or CONSTRUCTION
LIVE_CONSENT = '--drive-consent-live' in sys.argv
if LIVE_CONSENT:
    sys.argv.remove('--drive-consent-live')
    live_args=[s for s in sys.argv[1:] if s not in ('--c1-prepare-v1','--c1-repair-v2','--c1-recovery-v3','--c1-prerequisite-c-v1','--c1-prerequisite-c-v2')]
    if not C1_PREP or live_args[:1]!=['drivemount']:
        raise RuntimeError('Live consent is restricted to owned C1 Drive mount')
if FILE_ENTRY and C1_PREP:raise RuntimeError('One Can scope only')
if C1_REPAIR and '--c1-prepare-v1' in sys.argv:raise RuntimeError('One C1 version only')
if C1_RECOVERY_V3 and '--c1-repair-v2' in sys.argv:raise RuntimeError('One recovery version only')
if C1_PREREQUISITE and any(x in sys.argv for x in ('--c1-prepare-v1','--c1-repair-v2','--c1-recovery-v3')):raise RuntimeError('One prerequisite version only')
LEASE_SECONDS = 3500 if C1_PREREQUISITE_V2 else (3600 if C1_PREREQUISITE else (2700 if C1_RECOVERY_V3 else (1200 if C1_REPAIR else (1800 if C1_PREP else (900 if FILE_ENTRY else 3600)))))
CU_CAP = .25 if C1_REPAIR or C1_PREREQUISITE else (.5 if C1_PREP else (.25 if FILE_ENTRY else 1))
if FILE_ENTRY:
    sys.argv.remove('--file-entry-v1')
    PRIVATE=ROOT/'.runtime/can_r2_colab/file_entry_v1/private'
    REPORT=REPORT/'file_entry_v1'
    SESSION='doastra-can-r2-file-entry-cpu-20261020'
if C1_PREP and not CONSTRUCTION:
    sys.argv.remove(('--c1-prerequisite-c-v2' if C1_PREREQUISITE_V2 else '--c1-prerequisite-c-v1') if C1_PREREQUISITE else ('--c1-recovery-v3' if C1_RECOVERY_V3 else ('--c1-repair-v2' if C1_REPAIR else '--c1-prepare-v1')))
    PRIVATE=ROOT/'.runtime/can_r2_colab/c1_prepare_v1/private'
    REPORT=ROOT/'reports/branch3_can_r2_20261020/c1_prepare_v1'
    SESSION='doastra-can-c1-prepare-cpu-20261021'
if C1_REPAIR:
    PRIVATE=ROOT/'.runtime/can_r2_colab/c1_repair_v2/private'
    REPORT=ROOT/'reports/branch3_can_r2_20261020/c1_repair_v2'
    SESSION='doastra-can-c1-repair-cpu-v2-20261021'
if C1_RECOVERY_V3:
    PRIVATE=ROOT/'.runtime/can_r2_colab/c1_recovery_v3/private'
    REPORT=ROOT/'reports/branch3_can_r2_20261020/c1_recovery_v3'
    SESSION='doastra-can-c1-recovery-cpu-v3-20261021'
if C1_PREREQUISITE:
    PRIVATE=ROOT/'.runtime/can_r2_colab/c1_prerequisite_c_v1/private'
    REPORT=ROOT/'reports/branch3_can_r2_20261020/c1_prerequisite_c_v1'
    SESSION='doastra-can-c1-prerequisite-c-v1-20261021'
if C1_PREREQUISITE_V2:
    PRIVATE=ROOT/'.runtime/can_r2_colab/c1_prerequisite_c_v2/private'
    REPORT=ROOT/'reports/branch3_can_r2_20261020/c1_prerequisite_c_v2'
    SESSION='doastra-can-c1-prerequisite-c-v2-20261021'
if CONSTRUCTION:
    PRIVATE=ROOT/'.runtime/can_r2_colab/construction_diag_v1/private'
    REPORT=ROOT/'reports/branch3_can_r2_20261020/construction_crash_diagnostic_v1'
    SESSION='doastra-can-c1-construction-diag-v1-20261021'


def redact(value):
    value=re.sub(r'https://accounts\.google\.com/[^\s\"\x27<>]+','[REDACTED_GOOGLE_AUTH_URI]',value)
    value=re.sub(r'colab-runtime-proxy-token=[^&\s\"\x27()]+','colab-runtime-proxy-token=[REDACTED]',value)
    return re.sub(r'eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+','[REDACTED_JWT]',value)


def describe_remote_errors(command, outputs):
    errors=[]
    for output in outputs:
        if output.get('output_type')!='error':continue
        errors.append(dict(name=redact(str(output.get('ename','UnknownError'))),
                           value=redact(str(output.get('evalue',''))),
                           traceback=[redact(str(line)) for line in output.get('traceback',[])]) )
    if not errors:return None
    stage='GOOGLE_DRIVE_MOUNT' if command=='drivemount' else 'REMOTE_PYTHON'
    return dict(status='REMOTE_COMMAND_FAILED',stage=stage,session=SESSION,
                observed_epoch=time.time(),errors=errors,
                interpretation='This command failed; this alone does not diagnose training, MuJoCo, CUDA or hardware.',
                next='Preserve this attempt. Check the current stage and actual mount/worker receipts before any retry.')


def owned_dns(session,assignments=None):
    if C1_PREREQUISITE_V2 or CONSTRUCTION:
        sys.path.insert(0,str(ROOT))
        from extensions.can_r2.owned_transport import runtime_host
        try:host=runtime_host(session,assignments)
        except ValueError as exc:
            save(invocation/'TRANSPORT_REJECTION.json',dict(endpoint=session.endpoint,hostname=urllib.parse.urlparse(session.url).hostname,reason=str(exc),epoch=time.time(),official_inventory_checked=True))
            raise
        save(invocation/'TRANSPORT_IDENTITY.json',dict(endpoint=session.endpoint,hostname=host,epoch=time.time(),source='Authenticated official Colab list_assignments exact endpoint and URL; no endpoint-in-host or old suffix assumption'))
    else:
        host=urllib.parse.urlparse(session.url).hostname
        if not host or session.endpoint not in host or not host.endswith('.prod.colab.dev'):
            raise RuntimeError('Unexpected owned runtime hostname')
    try:socket.getaddrinfo(host,443,socket.AF_INET,socket.SOCK_STREAM);return
    except socket.gaierror:pass
    evidence=REPORT/('DNS_EVIDENCE_'+str(time.time_ns())+'.json' if C1_REPAIR or C1_PREREQUISITE or CONSTRUCTION else 'DNS_EVIDENCE.json')
    if evidence.exists():
        d=json.loads(evidence.read_text())
        if d['host']!=host or time.time()>d['epoch']+d['ttl']:raise RuntimeError('Owned DNS evidence stale')
    else:
        url='https://dns.google/resolve?'+urllib.parse.urlencode(dict(name=host,type='A'))
        with urllib.request.urlopen(url,timeout=15) as response:raw=response.read(65536)
        d=json.loads(raw);answers=[a for a in d.get('Answer',[]) if a.get('type')==1]
        if d.get('Status')!=0 or not answers:raise RuntimeError('No official DNS IPv4 answer')
        import ipaddress
        address=ipaddress.ip_address(answers[0]['data'])
        if address.version!=4 or not address.is_global:raise RuntimeError('Unsafe DNS address')
        d=dict(host=host,ipv4=str(address),epoch=time.time(),ttl=int(answers[0]['TTL']),source=url,
               endpoint=session.endpoint,scope='This process/owned hostname only; original TLS retained; no systemDNS change')
        save(evidence,d)
    original=socket.getaddrinfo
    socket.getaddrinfo=lambda name,port,*a,**k:original(d['ipv4'] if name==host else name,port,*a,**k)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2)
        f.write('\n')


def configure():
    if sys.platform != 'linux':
        raise RuntimeError('Use the installed official Linux CLI via Ubuntu WSL')
    os.umask(0o077)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    token = PRIVATE / 'token.json'
    if not token.exists():
        original = ROOT / '.runtime/colab_cli_20261020/private/token.json'
        with token.open('xb') as f:
            f.write(original.read_bytes())
    import colab_cli.auth as auth
    import colab_cli.common as common
    from colab_cli.history import HistoryLogger
    from colab_cli.state import SettingsStore, Settings
    auth.TOKEN_CONFIG_PATH = str(token)
    common.state.config_path = str(PRIVATE / 'sessions.json')
    common.state._settings_store = SettingsStore(str(PRIVATE / 'settings.json'))
    if not (PRIVATE / 'settings.json').exists():
        common.state._settings_store.save(Settings(enable_update_check=False))
    common.state._history = HistoryLogger(str(PRIVATE / 'history'))
    logging.basicConfig(level=logging.WARNING, filename=PRIVATE / 'client.log', force=True)
    return common.state


def scope(args):
    if not args:
        raise ValueError('Specify a command')
    if '--help' in args or args == ['version']:
        return
    if args[0] in ('sessions', 'usage') and len(args) == 1:
        return
    if args[0] not in ('new', 'status', 'exec', 'upload', 'download', 'ls', 'drivemount', 'stop'):
        raise ValueError('Unsupported command')
    names = [args[i + 1] for i, x in enumerate(args[:-1]) if x in ('-s', '--session')]
    if names != [SESSION] or any(x.startswith(('--gpu', '--tpu', '--high-mem')) for x in args):
        raise ValueError('Exactly the owned Can CPU session is allowed; no GPU/TPU/high-memory allocation')


def main():
    args = sys.argv[1:]
    scope(args)
    # This file is deliberately named cli.py, never colab_cli.py: the latter
    # shadows the installed official package when Python starts in this folder.
    state = configure()
    command = args[0]
    help_only = '--help' in args
    allocation = REPORT / 'ALLOCATION_REQUEST.json'
    binding = REPORT / 'CPU_BINDING.json'
    if not help_only and command == 'new':
        if CONSTRUCTION:
            grant=json.loads((REPORT/'RESOURCE_GRANT.json').read_text())
            if grant.get('status')!='PUBLIC_COORDINATOR_GRANTED_NEW_CONSTRUCTION_DIAGNOSTIC' or grant.get('owner_chat')!=OWNER or grant.get('cpu_vms')!=1 or grant.get('gpu_vms')!=0 or grant.get('max_lease_seconds')!=1800 or grant.get('automatic_replacement')!=0:
                raise RuntimeError('New diagnostic needs its explicit public resource grant within human20CU')
            if grant.get('original_account_baseline')!=195.77 or not 0<grant.get('shared_account_cap',0)<=2 or time.time()>grant['allocation_not_after_epoch']:
                raise RuntimeError('Original cost ceiling/baseline or finite allocation window differs')
        if C1_PREREQUISITE:
            resource=json.loads((REPORT/'RESOURCE_AUTHORIZATION.json').read_text())
            required_authority='USER_AUTHORIZED_C1_PREREQUISITE_EXTENSION_ONE_CPU_3500S_CUMULATIVE025CU' if C1_PREREQUISITE_V2 else 'USER_AUTHORIZED_C1_PREREQUISITE_ONE_CPU_3600S_025CU'
            if resource.get('status')!=required_authority or resource.get('owner_chat')!=OWNER:
                raise RuntimeError('Exact finite native prerequisite resource decision required')
        if C1_REPAIR:
            resource=json.loads((REPORT/'RESOURCE_AUTHORIZATION.json').read_text())
            required_resource='USER_AUTHORIZED_ONE_CPU_2700S_CUMULATIVE025CU' if C1_RECOVERY_V3 else 'USER_AUTHORIZED_ONE_CPU_1200S_025CU'
            if resource.get('status')!=required_resource or resource.get('owner_chat')!=OWNER:
                raise RuntimeError('New finite repair CPU needs its explicit human resource decision')
        if state.store.get(SESSION) is not None or binding.exists() or allocation.exists():
            raise RuntimeError('Already bound; no second allocation')
        preparation_file=REPORT/'CPU_PREPARATION_CONTRACT.json'
        if C1_PREREQUISITE_V2:
            sys.path.insert(0,str(ROOT))
            from extensions.can_r2.cost_admission import preparation_contract_path
            preparation_file=preparation_contract_path(REPORT)
        if not preparation_file.is_file():
            raise RuntimeError('Frozen CPU preparation contract required')
        contract = json.loads(preparation_file.read_text())
        required_status='FROZEN_CAN_CONSTRUCTION_DIAGNOSTIC' if CONSTRUCTION else ('FROZEN_C1_PREREQUISITE_C' if C1_PREREQUISITE else ('FROZEN_C1_ENV_PREPARATION' if C1_PREP else ('FROZEN_C0_FILE_ENTRY' if FILE_ENTRY else 'FROZEN_CPU_PREPARATION_ONLY')))
        if contract['status'] != required_status or contract['owner_chat'] != OWNER:
            raise RuntimeError('Incorrect contract or owner')
        if CONSTRUCTION:
            sys.path.insert(0,str(ROOT))
            from extensions.can_r2.construction_binding import load_binding
            storage,auxiliary=load_binding(ROOT,REPORT)
            if grant.get('t0_status')!='T0_PASS' or grant.get('t0_receipt_sha256')!=storage['t0_sha256'] or contract.get('storage')!=storage or contract.get('auxiliary_files')!=auxiliary:
                raise RuntimeError('New ticket/source must bind actual public T0 and API transport; no mount fallback')
        if FILE_ENTRY or C1_PREP:
            for rel,h in contract['local_sources'].items():
                p=(ROOT/rel).resolve();p.relative_to(ROOT)
                if hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise RuntimeError('New ingress local source drift')
        if C1_PREREQUISITE_V2:
            sys.path.insert(0,str(ROOT))
            from extensions.can_r2.cost_admission import check_shared_budget,shared_cost_policy
            # Check the unchanged human-approved cost condition before even
            # reserving a provider allocation. A future amendment must be
            # explicitly bound to a new frozen source/contract revision.
            info=state.client.get_consumption_user_info()
            policy=shared_cost_policy(REPORT,contract)
            baseline=policy['baseline'];cap=policy['cap']
            try:
                admission=check_shared_budget(baseline,info.paid_compute_units_balance,cap)
            except ValueError as exc:
                save(invocation/'COST_ADMISSION.json',dict(status='REFUSED_BEFORE_ALLOCATION',epoch=time.time(),baseline=baseline,current_balance=info.paid_compute_units_balance,cap=cap,reason=str(exc),allocation_requested=False))
                raise
            save(invocation/'COST_ADMISSION.json',dict(status='COST_CONDITION_ADMITTED',epoch=time.time(),**admission))
        if CONSTRUCTION:
            sys.path.insert(0,str(ROOT))
            from extensions.can_r2.cost_admission import check_shared_budget
            if contract['resource_grant_sha256']!=hashlib.sha256((REPORT/'RESOURCE_GRANT.json').read_bytes()).hexdigest():raise RuntimeError('Resource grant identity differs')
            info=state.client.get_consumption_user_info()
            admission=check_shared_budget(grant['original_account_baseline'],info.paid_compute_units_balance,grant['shared_account_cap'])
            cap=grant['shared_account_cap']
            save(invocation/'COST_ADMISSION.json',dict(status='COST_CONDITION_ADMITTED',epoch=time.time(),**admission))
        inventory = state.client.list_assignments()
        save(allocation, dict(status='RESERVED_BEFORE_ALLOCATION', owner_chat=OWNER, session=SESSION,
                             epoch=time.time(), prior_endpoints=[a.endpoint for a in inventory],
                             lease_seconds=LEASE_SECONDS, max_cu=cap if C1_PREREQUISITE_V2 or CONSTRUCTION else CU_CAP, replacements=0, hardware='CPU'))
    elif not help_only and command not in ('sessions', 'usage', 'version'):
        b = json.loads(binding.read_text())
        s = state.get_session(SESSION)
        if b['owner_chat'] != OWNER or s.endpoint != b['endpoint']:
            raise RuntimeError('Wrong endpoint/owner')
        assignments=state.client.list_assignments()
        if s.endpoint not in [a.endpoint for a in assignments]:
            raise RuntimeError('Owned endpoint absent; do not allocate a replacement')
        if command == 'stop' and not (REPORT / 'RELEASE_READY.json').is_file():
            raise RuntimeError('Evidence synchronization/closeout receipt required before release')
        if command not in ('stop', 'download', 'status', 'ls') and time.time() > b['allocation_epoch'] + LEASE_SECONDS:
            raise RuntimeError('Lease exhausted; only observation/download/release allowed')
        if C1_PREP and command not in ('stop','status'):
            owned_dns(s,assignments)
            if command=='exec':s.session_id=None;state.store.add(s)
    history = PRIVATE / 'history' / (SESSION + '.jsonl')
    offset = history.stat().st_size if history.exists() else 0
    import colab_cli.cli as upstream
    upstream.setup_logging = lambda _: None
    if (C1_RECOVERY_V3 or C1_PREREQUISITE or CONSTRUCTION) and command=='drivemount':
        import colab_cli.commands.automation as automation
        original_automation=automation.run_automation
        def bounded_drive_automation(name,op,code,**kwargs):
            if name!=SESSION or op!='drivemount' or code!="from google.colab import drive\ndrive.mount('/content/drive')":
                raise RuntimeError('Unexpected Drive automation; no code substitution')
            code="from google.colab import drive\ndrive.mount('/content/drive', timeout_ms=600000)"
            kwargs['timeout']=660
            return original_automation(name,op,code,**kwargs)
        automation.run_automation=bounded_drive_automation
    sys.argv = ['colab', '--auth=oauth2', '--config', str(PRIVATE / 'sessions.json'), *args]
    if command=='drivemount':
        print('[Can session='+SESSION+'] Starting this Drive authorization attempt. Earlier terminal errors are historical; verify this session result.',flush=True)
    error = None
    try:
        upstream.main()
    except SystemExit as exc:
        if exc.code not in (0, None):
            error = exc
    finally:
        if not help_only and command == 'new':
            s = state.store.get(SESSION)
            if s is not None:
                before = json.loads(allocation.read_text())
                if s.endpoint in before['prior_endpoints'] or s.accelerator not in ('NONE', '', None):
                    raise RuntimeError('New assignment does not match the reserved CPU scope')
                save(binding, dict(owner_chat=OWNER, session=SESSION, endpoint=s.endpoint,
                                   hardware='CPU', allocation_epoch=before['epoch'],
                                   contract_sha256=hashlib.sha256(preparation_file.read_bytes()).hexdigest()))
    if error:
        raise error
    if command in ('exec', 'drivemount') and history.exists():
        remote_outputs=[]
        with history.open('rb') as f:
            f.seek(offset)
            for line in f:
                remote_outputs.extend(json.loads(line).get('outputs', []))
        remote_error=describe_remote_errors(command,remote_outputs)
        if remote_error:
            save(invocation/'REMOTE_ERROR.json',remote_error)
            first=remote_error['errors'][0]
            raise RuntimeError('['+SESSION+']['+remote_error['stage']+'] '+first['name']+': '+first['value']+
                               '; attempt receipt '+str(invocation/'REMOTE_ERROR.json')+'; no automatic replay')
        if command=='drivemount':
            print('[Can session='+SESSION+'] Drive command completed. Actual directory write/readback is still required before preparation.',flush=True)


if __name__ == '__main__':
    REPORT.mkdir(parents=True, exist_ok=True)
    invocation = REPORT / ('CLI_INVOCATION_' + str(time.time_ns()))
    invocation.mkdir()
    save(invocation/'REQUEST.json', dict(args=sys.argv[1:], pid=os.getpid(), epoch=time.time(),
                                       scope='LOCAL_CLI_BEFORE_IMPORT_OR_ALLOCATION', owner_chat=OWNER))
    original_stdout,original_stderr=sys.stdout,sys.stderr
    safe_out,safe_err=io.StringIO(),io.StringIO()
    if C1_PREP and not LIVE_CONSENT:sys.stdout=safe_out;sys.stderr=safe_err
    try:
        main()
    except BaseException as exc:
        save(invocation/'EXIT.json', dict(status='EXIT_EXCEPTION', type=type(exc).__name__,
              detail=redact(str(exc)), traceback=redact(traceback.format_exc()), epoch=time.time()))
        if C1_PREP:
            safe_err.write(redact(traceback.format_exc()))
            raise SystemExit(1) from None
        raise
    else:
        save(invocation/'EXIT.json', dict(status='EXIT_NORMAL', epoch=time.time()))
    finally:
        if C1_PREP:
            sys.stdout,sys.stderr=original_stdout,original_stderr
            original_stdout.write(redact(safe_out.getvalue()));original_stderr.write(redact(safe_err.getvalue()))
