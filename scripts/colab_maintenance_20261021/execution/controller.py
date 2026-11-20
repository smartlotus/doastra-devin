"""Original-owner consumer of the finite case and existing lifecycle seam.

Run with the existing WSL SDK Python. This is one attempt, not a scheduler.
No model computation or environment installation is performed on this host.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from case_binding import POLICY, read, sha, write
from scripts.colab_maintenance_20261021.runtime.lifecycle import OfficialProvider, allocate_once, reconcile, release_exact
from scripts.colab_maintenance_20261021.runtime.capture import make_capture, protect


def validate_binding(path, ticket_path):
    b = read(path); case = read(b['case_path']); ticket = read(ticket_path)
    from case_binding import validate
    validate(case, b['owner_thread'])
    if sha(b['case_path']) != b['case_sha256'] or sha(b['contract_path']) != case['contract_sha256']:
        raise ValueError('Original case/contract hash differs before API')
    expected_status = {'act_time':'ACT_TIME_MIN_SERVING_ADMITTED', 'mx01':'MX01_MIN_TRAIN_ADMITTED'}[case['namespace_request']]
    required = dict(status=expected_status, owner_thread=b['owner_thread'], case_id=case['case_id'],
        case_sha256=b['case_sha256'], contract_sha256=case['contract_sha256'], binding_sha256=sha(path),
        policy_mode=POLICY, user_time_cap='NO_USER_CAP', user_CU_cap='NO_USER_CAP', accelerator='T4')
    if any(ticket.get(k) != value for k, value in required.items()):
        raise ValueError('Exact original-owner public ticket/binding required')
    for name, digest in b['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Frozen execution source differs: '+name)
    if read(b['namespace_path'])['line'] != case['namespace_request']:
        raise ValueError('Wrong namespace')
    for name, frozen in [('package',case['package']),('environment',case['environment'])]:
        ref = b['references'][name]
        if not ref.get('file_id') or any(ref[k] != frozen[k] for k in ('bytes','sha256')):
            raise ValueError('Actual provider reference missing/differs: '+name)
    for name, frozen in case.get('external_assets',{}).items():
        if isinstance(frozen,dict) and 'path' in frozen:
            ref = b['references'][name]
            if not ref.get('file_id') or any(ref[k] != frozen[k] for k in ('bytes','sha256')):
                raise ValueError('Actual provider asset missing/differs: '+name)
    transport_spec=importlib.util.spec_from_file_location('admission_short_credential',ROOT/b['transport_path'])
    transport=importlib.util.module_from_spec(transport_spec);transport_spec.loader.exec_module(transport)
    transport.ShortAuth(b['access_path']).bearer()  # Real parser, no network/refresh.
    if read(b['access_path'])['expires_at_epoch'] <= time.time()+b['initial_access_safety_seconds']:
        raise ValueError('Actual initial access validity insufficient; no allocation')
    return b, case


def sdk_state(private, seed):
    """Same isolated official SDK setup as existing owners, with explicit paths."""
    if sys.platform != 'linux': raise RuntimeError('Existing WSL official SDK runtime required')
    os.umask(0o077)
    private.mkdir(parents=True, exist_ok=True, mode=0o700); os.chmod(private,0o700)
    protect(private)
    token = private/'token.json'
    if not token.exists():
        with token.open('xb') as output: output.write(Path(seed).read_bytes())
    os.chmod(token,0o600); protect(private,verify=True)
    import colab_cli.auth as auth
    import colab_cli.common as common
    from colab_cli.history import HistoryLogger
    from colab_cli.state import SettingsStore, Settings
    auth.TOKEN_CONFIG_PATH = str(token)
    common.state.config_path = str(private/'sessions.json')
    common.state._settings_store = SettingsStore(str(private/'settings.json'))
    if not (private/'settings.json').exists(): common.state._settings_store.save(Settings(enable_update_check=False))
    common.state._history = HistoryLogger(str(private/'history'))
    return common.state


def contents(session):
    from colab_cli.contents import ContentsClient
    from urllib.parse import quote
    import requests
    client = ContentsClient(session)
    def bounded(method, path, params=None, json_data=None):
        query = {'authuser':'0','colab-runtime-proxy-token':session.token}; query.update(params or {})
        try:
            response = requests.request(method, session.url.rstrip('/')+'/api/contents/'+quote(path.strip('/'),safe='/'),
                params=query, json=json_data, timeout=(10,60))
            response.raise_for_status()
            return None if method=='DELETE' else response.json()
        except Exception as error:
            raise RuntimeError('Owned contents unavailable: '+type(error).__name__) from None
    client._request = bounded
    return client


def collect_terminal(client, b, attempt, execution_error=False):
    """Same existing attempt only. A websocket failure is not a worker exit."""
    while True:
        try:
            client.download(b['remote_work']+'/STATE.json',str(attempt/'STATE.json'))
            terminal = read(attempt/'STATE.json')
            if terminal['phase']=='FINISHED': break
        except Exception:
            if not execution_error: raise RuntimeError('Remote terminal evidence unavailable') from None
        if time.time()+300 >= read(b['access_path'])['expires_at_epoch']:
            raise RuntimeError('Actual access expiry reached save safety; remote execution/persistence UNKNOWN')
        time.sleep(30)
    for name in ('OWNER.json','LOCAL_RESULT.json','FINAL_PROVIDER_RECEIPT.json','FINAL.json','PERSISTENCE_ERROR.json'):
        try: client.download(b['remote_work']+'/'+name,str(attempt/name))
        except Exception: pass
    return terminal


def run(binding_path, ticket_path):
    b, case = validate_binding(binding_path,ticket_path)
    attempt = Path(b['attempt_dir']); attempt.mkdir(parents=True,exist_ok=False)
    private = attempt/'private'; private.mkdir(mode=0o700); os.chmod(private,0o700); protect(private)
    state = sdk_state(private/'sdk', b['sdk_auth_seed'])
    provider = OfficialProvider(state.client,state.store)
    capture = make_capture(private/'responses')
    scope = dict(owner_thread=b['owner_thread'],run_id=case['task_id'],alias=b['alias'],
        contract_sha256=case['contract_sha256'],ticket_sha256=sha(ticket_path),
        requested=dict(variant='GPU',accelerator='T4',shape=None),user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP')
    def admit(_):
        validate_binding(binding_path,ticket_path)
        info = state.client.get_consumption_user_info()
        if info.paid_compute_units_balance <= 0: raise ValueError('Actual provider paid balance unavailable/exhausted')
        write(attempt/'ACCOUNT_ADMISSION.json',dict(balance_CU=info.paid_compute_units_balance,
            consumption_rate_hourly=info.consumption_rate_hourly,observed_epoch=time.time(),policy_mode=POLICY))
    error = None; release = {'status':'NO_PROVEN_BINDING_NO_GUESSED_STOP'}; terminal = None
    try:
        path = ROOT/b['allocation_transaction_path']
        spec = importlib.util.spec_from_file_location('original_allocation_transaction',path)
        transaction = importlib.util.module_from_spec(spec); spec.loader.exec_module(transaction)
        with transaction.allocation_transaction(owner_thread=b['owner_thread'],task_id=case['task_id']):
            allocate_once(attempt,scope,provider,capture,admit)
        owned = read(attempt/'BINDING.json'); session = state.store.get(b['alias']); client = contents(session)
        remote = b['remote_prefix'].rstrip('/')
        uploads = [(HERE/'case_binding.py',remote+'_case_binding.py'),(HERE/'cloud_case.py',remote+'_cloud_case.py'),
            (Path(b['case_path']),remote+'_case.json'),(Path(b['contract_path']),remote+'_contract.json'),
            (Path(b['namespace_path']),remote+'_namespace.json'),(ROOT/b['transport_path'],remote+'_transport.py'),
            (Path(b['access_path']),remote+'_access.json')]
        # Import uses a short explicit name in this task-specific remote directory.
        for source,target in uploads: client.upload(str(source),target)
        client.download(remote+'_access.json',str(private/'access_readback.json'))
        if Path(b['access_path']).read_bytes() != (private/'access_readback.json').read_bytes():
            raise ValueError('Actual private access transfer readback differs')
        cfg = dict(work=b['remote_work'],case_path=remote+'_case.json',case_sha256=b['case_sha256'],
            contract_path=remote+'_contract.json',contract_sha256=case['contract_sha256'],owner_thread=b['owner_thread'],
            namespace=remote+'_namespace.json',transport_path=remote+'_transport.py',
            transport_sha256=b['source_sha256'][b['transport_path']],access_path=remote+'_access.json',
            references=b['references'],endpoint=owned['endpoint'])
        write(attempt/'CLOUD_CONFIG.json',cfg); client.upload(str(attempt/'CLOUD_CONFIG.json'),remote+'_config.json')
        code = ('import hashlib,importlib.util,sys\nfrom pathlib import Path\n'
            'p='+repr(remote+'_case_binding.py')+'\n'
            'assert hashlib.sha256(Path(p).read_bytes()).hexdigest()=='+repr(sha(HERE/'case_binding.py'))+'\n'
            's=importlib.util.spec_from_file_location("case_binding",p);m=importlib.util.module_from_spec(s);sys.modules["case_binding"]=m;s.loader.exec_module(m)\n'
            'p='+repr(remote+'_cloud_case.py')+'\n'
            'assert hashlib.sha256(Path(p).read_bytes()).hexdigest()=='+repr(sha(HERE/'cloud_case.py'))+'\n'
            's=importlib.util.spec_from_file_location("finite_cloud_case",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)\n'
            'm.run('+repr(remote+'_config.json')+')\n')
        from colab_cli.runtime import ColabRuntime
        runtime = ColabRuntime(session.url, session.token)
        write(attempt/'DISPATCH.json',dict(endpoint=owned['endpoint'],case_id=case['case_id'],epoch=time.time(),
            provider_VM_lease='NOT_EXPOSED_BY_INSTALLED_SDK',cloud_self_release_verified=False))
        execution_error=False
        try:
            outputs = runtime.execute_code(code,timeout=None)
            write(private/'EXEC_OUTPUTS.json',outputs)
        except Exception as exc:
            execution_error=True
            write(attempt/'EXEC_OBSERVATION_ERROR.json',dict(type=type(exc).__name__,remote_exit='UNKNOWN'))
        finally: runtime.stop()
        terminal = collect_terminal(client,b,attempt,execution_error)
        if not (attempt/'FINAL_PROVIDER_RECEIPT.json').is_file():
            raise RuntimeError('Terminal provider save not proven; preserve persistence failure')
    except BaseException as exc:
        error = dict(type=type(exc).__name__,message=str(exc))
        if (attempt/'INTENT.json').exists() and not (attempt/'BINDING.json').exists():
            try: reconcile(attempt,b['owner_thread'],case['task_id'],provider,capture,bind=True)
            except Exception: pass
    finally:
        if (attempt/'BINDING.json').exists():
            try: release = release_exact(attempt,b['owner_thread'],case['task_id'],provider)
            except Exception as exc: release = dict(status='RELEASE_UNKNOWN',error_type=type(exc).__name__)
        write(attempt/'CONTROLLER_EXIT.json',dict(error=error,release=release,remote_terminal=terminal,epoch=time.time()))
    # Post-release provider readback is separate from scientific acceptance.
    if release['status']=='RELEASE_CONFIRMED' and (attempt/'FINAL_PROVIDER_RECEIPT.json').is_file():
        try:
            source = ROOT/b['transport_path']; spec = importlib.util.spec_from_file_location('independent_final_transport',source)
            tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
            receipt = read(attempt/'FINAL_PROVIDER_RECEIPT.json')
            count = tr.DriveAPI(tr.ShortAuth(b['access_path'])).verify_bytes(receipt['file_id'],receipt['sha256'],receipt['bytes'])
            if count != receipt['bytes']: raise ValueError('Independent provider final readback length differs')
            write(attempt/'POST_RELEASE_READBACK.json',dict(receipt,observed_epoch=time.time(),status='FULL_SHA_AFTER_EXACT_RELEASE'))
            final = read(attempt/'FINAL.json')
            passed=final['child_pass'] and error is None
            write(attempt/'FINAL_ACCEPTANCE.json',dict(status='FINITE_CASE_PASS' if passed else 'FINITE_CASE_FAILED',
                actual_counters=final['actual_counters'],provider_full_SHA=True,exact_release=True,
                formal_training_updates=0,native_episodes=0,case_id=case['case_id']))
            if not passed: error=error or dict(type='ScientificChildFailure')
        except Exception as exc:
            error=error or dict(type=type(exc).__name__,phase='POST_RELEASE_READBACK')
            write(attempt/'FINAL_READBACK_ERROR.json',dict(error_type=type(exc).__name__,exact_release=release))
    elif release['status']!='NO_PROVEN_BINDING_NO_GUESSED_STOP':
        error=error or dict(type='ReleaseOrPersistenceUnconfirmed')
    return error


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--binding',required=True);parser.add_argument('--ticket',required=True)
    args=parser.parse_args()
    if run(args.binding,args.ticket):sys.exit(1)
