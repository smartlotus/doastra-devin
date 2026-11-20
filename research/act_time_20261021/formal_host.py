"""ACT formal acceptance on the existing Windows lifecycle, never the 31-query adapter."""
from pathlib import Path
import sys
import time
from .formal_contract import read,file_sha,digest,units,REQUIRED,validate_model_manifest

ROOT=Path(__file__).resolve().parents[2]
SHARED=ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'
OWNER='01a15f00-677a-7382-b9ae-2cfbdee04592'
TASK='ACT-TIME-FORMAL36-001'


def shared():
    if str(SHARED) not in sys.path:sys.path.insert(0,str(SHARED))


def validate(path,ticket_path=None,root=ROOT,require_access=True):
    root=Path(root).resolve();b=read(path)
    expected=dict(owner_thread=OWNER,scientific_task_id=TASK,scope=TASK,
                  ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2',max_new_assignments=1,replacement_attempts=0,
                  sdk_request=dict(variant='GPU',accelerator='T4',shape=0),
                  policy_mode='NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS',
                  user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP')
    if any(b.get(k)!=v for k,v in expected.items()):raise ValueError('Exact formal host scope required')
    for name,sha in b['source_sha256'].items():
        p=(root/name).resolve();p.relative_to(root)
        if file_sha(p)!=sha:raise ValueError('Host source changed: '+name)
    required_sources=['research/act_time_20261021/formal_'+n+'.py' for n in
                      ('host','entry','execute','access','bootstrap','launcher')]
    required_sources+=['scripts/colab_maintenance_20261021/execution/b1_windows_v2/'+n+'.py' for n in
                       ('host_runner','consumer','contents_readback_v6','kernel_timeout_v5','kernel_entry_v3')]
    required_sources+=['scripts/colab_maintenance_20261021/runtime/windows_guard_v1.py']
    if any(n not in b['source_sha256'] for n in required_sources):raise ValueError('Production host closure incomplete')
    inputs=read(root/b['inputs_path'])
    if file_sha(root/b['inputs_path'])!=b['inputs_sha256']:raise ValueError('Host inputs changed')
    c=read(root/inputs['contract_path'])
    if file_sha(root/inputs['contract_path'])!=inputs['contract_sha256']:raise ValueError('Host scientific contract changed')
    if (c['task']!=TASK or c['episodes']!=36 or c['unit_order']!=units(c)
            or inputs.get('status')!='FROZEN_ACT_FORMAL36_READY'
            or inputs.get('model_id')!='96_7101' or inputs.get('selected_step')!=5000):
        raise ValueError('Actual formal inputs are not bound')
    if inputs.get('boundary_access_status')!='LOCAL_ACCESS_R1_VERIFIED_LIVE_PREFIX_REQUIRED':
        raise ValueError('Local ACT access interface and mandatory live prefix required')
    evidence=inputs['access_interface_verification'];ep=root/evidence['path']
    if file_sha(ep)!=evidence['sha256'] or read(ep).get('status')!='LOCAL_REAL_FILE_PROTOCOL_PASS_NOT_LIVE_QUALIFICATION':
        raise ValueError('Actual local access verification differs')
    if set(inputs['bootstrap'])!={'bootstrap.py','launcher.py','drive_transport.py','NAMESPACE.json'}:
        raise ValueError('Exact formal bootstrap closure required')
    from .formal_bootstrap import check_config
    check_config(dict(inputs['cloud_config'],task_id=TASK,owner_thread=OWNER,
                      contract_sha256=inputs['contract_sha256'],status='FROZEN_ACT_FORMAL36_READY'))
    if c['arms']!={'ACT_H6':[16,6,None],'ACT_H1':[16,1,None],'ACT_TE':[16,1,.01]} or c['max_controls']!=1000:
        raise ValueError('Registered three-arm workload differs')
    package=(root/inputs['package_directory']).resolve();package.relative_to(root)
    for key in REQUIRED:
        item=c['bindings'].get(key,{})
        if item.get('status')!='BOUND' or len(item.get('sha256',''))!=64:raise ValueError('UNBOUND formal asset: '+key)
        if key not in ('checkpoint','backbone'):
            p=(package/item['path']).resolve();p.relative_to(package)
            if file_sha(p)!=item['sha256']:raise ValueError('Formal metadata differs: '+key)
    if any(c.get(k)!=v for k,v in c['scientific_scope'].items()):raise ValueError('Scientific scope drift')
    decision=read(package/c['bindings']['scope_decision']['path'])
    if decision['approved_scientific_scope_sha256']!=digest(c['scientific_scope']):raise ValueError('Scope decision differs')
    validate_model_manifest(read(package/c['bindings']['model_manifest']['path']),c,package)
    if inputs['data_manifest_sha256']!=c['bindings']['data_manifest']['sha256'] or inputs['model_manifest_sha256']!=c['bindings']['model_manifest']['sha256']:
        raise ValueError('Host renewal/science identity differs')
    for key in ('source','environment','native_environment','checkpoint'):
        ref=inputs['provider_refs'][key]
        if not ref.get('file_id') or type(ref.get('bytes')) is not int or ref['bytes']<=0 or len(ref.get('sha256',''))!=64:
            raise ValueError('Actual provider reference missing: '+key)
    for name,asset in inputs['bootstrap'].items():
        p=(root/asset['path']).resolve();p.relative_to(root)
        if file_sha(p)!=asset['sha256'] or b['source_sha256'].get(asset['path'])!=asset['sha256']:
            raise ValueError('Bootstrap source is not sealed: '+name)
    prod=inputs['access_producer'];source=root/prod['path']
    if file_sha(source)!=prod['sha256'] or b['source_sha256'].get(prod['path'])!=prod['sha256']:
        raise ValueError('S producer source not sealed')
    for key in ('run_dir','private_dir','access_path','sdk_credential_path'):Path(b[key]).resolve().relative_to(root)
    if b.get('qualification_only') is not False:raise ValueError('Synthetic host binding cannot launch')
    if type(inputs['stop_grace_seconds']) is not int or inputs['stop_grace_seconds']<inputs['cloud_config']['access_exchange']['required_validity_seconds']:
        raise ValueError('STOP grace must cover the frozen current-unit and save allowance')
    if require_access:
        access=read(b['access_path'])
        if not access.get('access_token') or access['expires_at_epoch']<=time.time()+inputs['initial_validity_seconds']:
            raise ValueError('Actual initial credential margin unavailable')
    if ticket_path:
        ticket=read(ticket_path)
        expected=dict(status='ACT_FORMAL36_ADMITTED',scope=TASK,owner_thread=OWNER,
                      host_binding_sha256=file_sha(path),inputs_sha256=b['inputs_sha256'],
                      contract_sha256=inputs['contract_sha256'])
        if any(ticket.get(k)!=v for k,v in expected.items()):raise ValueError('Exact new formal ticket required')
    return b,inputs,c


def verify_final(final,exit_receipt,contract,expected):
    for item in (final,exit_receipt):
        if any(item.get(k)!=v for k,v in expected.items()):raise ValueError('Foreign cloud final/exit')
    if exit_receipt.get('exit_code')!=0 or exit_receipt.get('stdout_closed') is not True:
        raise ValueError('Cloud scientific child did not close normally')
    if final.get('status')!='FORMAL36_COMPLETE' or final.get('actual_optimizer_updates')!=0:
        raise ValueError('Formal worker is incomplete or changed workload')
    if final.get('qualification',{}).get('status')!='FORMAL_NATIVE_CALLER_PREFIX_PASS':
        raise ValueError('Actual in-scope native/neural qualification missing')
    a=final['audit'];rows=a['rows']
    if (a['denominator']!=36 or a['independent_sample_size']!=6
            or [r['id'] for r in rows]!=[u['id'] for u in units(contract)]
            or any(r['status'] not in ('SUCCESS','FAILURE','INVALID_INITIAL') for r in rows)
            or a.get('scientific_complete') is not True):
        raise ValueError('Missing, duplicated or unknown formal episodes')
    counts={s:sum(r['status']==s for r in rows) for s in ('SUCCESS','FAILURE','INVALID_INITIAL','UNKNOWN_OPEN_NO_REPLAY','NOT_RUN')}
    if counts!=a['counts']:raise ValueError('Formal denominator/counts differ')
    ref=final['artifact']
    if ref.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK':raise ValueError('Provider save not verified')
    return dict(status='FORMAL36_SAVED_PENDING_RELEASE_AND_RAW_AUDIT',audit=a,artifact=ref,
                actual_optimizer_updates=0,raw_audit='OWNER_MUST_RECOMPUTE_FROM_FULL_ARTIFACT')


class Plan:
    """Shared lifecycle ABI; the independent host execute is bound before launch."""
    acceptance_file='FORMAL_ACCEPTANCE.json'
    success_status='FORMAL36_SAVED_RELEASED_PENDING_INDEPENDENT_RAW_AUDIT'
    validate=staticmethod(validate)
    def __init__(self,execute=None):
        shared()
        from consumer import guard_identity
        from send_diagnostics_v3 import protected_error
        from contents_readback_v6 import ReadbackLiveV6
        self.guard_identity=guard_identity;self.private_error=protected_error
        if execute is None:
            from .formal_execute import execute
        self.live_factory=ReadbackLiveV6;self.execute=execute
    @staticmethod
    def observation(inputs):return None
    @staticmethod
    def actual_updates(run):
        path=Path(run)/'REMOTE_FINAL.json'
        return read(path).get('actual_optimizer_updates','UNKNOWN') if path.exists() else 'UNKNOWN_NO_RECEIPT'
