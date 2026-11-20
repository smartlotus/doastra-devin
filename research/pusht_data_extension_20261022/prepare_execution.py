"""Freeze the approved32 operational scope without allocating or running native work."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
from datetime import datetime,timezone
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/pusht_data_extension_20261022'
REPORT=ROOT/'reports/pusht_data_extension_20261022'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n',encoding='utf8')


def build(final=False):
    proposal=read(PLAN/'SCIENCE_PROPOSAL.json')
    old=read(ROOT/'plans/pusht_m2_collect_v3_20261021/EXECUTION_CONTRACT.json')
    history=read(ROOT/'reports/pusht_pool_a160_20261021_v1/attempt002/RESULT.json')['units']
    if len(history)!=160 or dict(Counter(x['status'] for x in history))!={'QUALIFIED':99,'LABEL_FAIL':8,'RESOURCE_CENSORED':5,'UNKNOWN':1,'NOT_RUN':47}:
        raise ValueError('Sealed historical denominator changed')
    audit=read(ROOT/'reports/pusht_pool_a160_20261021_v1/attempt002/OLD_RAW_ADMISSION.json')
    save(PLAN/'HISTORY_160.json',dict(rows=history,initial_fingerprints=sorted({v['initial_fingerprint'] for v in audit['audits'].values() if v.get('initial_fingerprint')}),
         disclosure='Old128+closed32 retained; late exposure3113..3127 UNKNOWN, not replayed'))
    save(PLAN/'OBSERVATION_CONTRACT.json',proposal['observation_contract'])
    namespace=read(ROOT/'plans/pusht_min_train_20261021/CONTRACT.json')['namespace'];save(PLAN/'NAMESPACE.json',namespace)
    units=[dict(ordinal=u['ordinal'],root=u['root'],key=str(u['root'])+'|'+u['condition'],condition=u['condition'],delta=u['delta']) for u in proposal['registry']['units']]
    if [x['root'] for x in units]!=list(range(2036205000,2036205032)) or [x['ordinal'] for x in units]!=list(range(160,192)):
        raise ValueError('Reviewed registry changed')
    payload={name:'research/pusht_data_extension_20261022/runtime/'+name for name in ('m2_common.py','m2_child.py','m2_collect_cloud.py','cloud_saved_timing.py')}
    payload.update({'m2_gate.py':'research/pusht_observation_m2_20261021/gate.py',
        'm2_raw_audit.py':'research/pusht_round2_20261020_v1/admission_audit.py',
        'drive_transport.py':old['payload_sources']['drive_transport.py']})
    sources={p.relative_to(ROOT).as_posix() for p in (ROOT/'research/pusht_data_extension_20261022').rglob('*.py')}
    sources.update(payload.values())
    sources.update('research/pusht_min_train_20261021/'+n for n in ('sdk_runtime_r6_windows.py','windows_route_r6.py','windows_route.py','host_transport_r6.py'))
    sources.update(['scripts/colab_maintenance_20261021/execution/b1_windows_v1/sdk_websocket.py',
        'scripts/colab_maintenance_20261021/runtime/windows_account_v1.py',
        'scripts/colab_maintenance_20261021/storage/mainline_access_v2.py',
        'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/drive_transport_models_v2.py',
        'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/drive_transport_models_v2.py',
        'scripts/colab_cli_20261020/allocation_intent.py','scripts/colab_cli_20261020/m2_v4/owner_identity.py',
        'scripts/colab_cli_20261020/Launch_PushT_Data32.ps1'])
    sources.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'scripts/colab_cli_20261020').glob('*_PushT_Data32.bat'))
    c=dict(schema='pusht-data-extension32-execution-v1',status='FROZEN_WAIT_PUBLIC_TICKET' if final else 'LOCAL_TEST_CANDIDATE_NOT_LAUNCHABLE',
        execution_authorized=final,task_id='PUSHT-DATA-EXT32',owner_thread=proposal['owner_thread'],
        authority=dict(standing='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',coordination_source='01a15d04-fa0b-77f2-96f1-9310ae8e1785',
          decision='R0 approved fixed2036205000..5031 after science review; freeze then exact public CPU ticket; T1+WorldA before roots; no replacement or early48 stop',
          scientific_review='reports/science_contract_review_20261022/REVIEW_001.json'),
        scientific_proposal_id=proposal['proposal_id'],policy_mode='NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS',
        user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',provider_VM_lease='NOT_EXPOSED_BY_INSTALLED_SDK',
        maximum_cpu_assignments=1,maximum_gpu_assignments=0,replacement_allocations=0,
        collection_units=units,registered_total=192,historical_rows_fallback=history,
        history_sha256=sha(PLAN/'HISTORY_160.json'),history_bytes=(PLAN/'HISTORY_160.json').stat().st_size,
        historical_raw_bytes=old['historical_raw_bytes'],native_config=proposal['native_config'],
        production_assets=proposal['observation_contract']['production_assets'],observation_contract=proposal['observation_contract'],
        observation_contract_sha256=sha(PLAN/'OBSERVATION_CONTRACT.json'),namespace_sha256=sha(PLAN/'NAMESPACE.json'),
        science_ref=proposal['science_ref'],environment_ref=proposal['environment_ref'],capacity=proposal['capacity'],
        root_limits=proposal['root_limits'],T1=proposal['T1'],backlog=old['backlog'],
        transport_path=payload['drive_transport.py'],public_source_sha256={'drive_transport.py':sha(ROOT/payload['drive_transport.py'])},
        auditor_sha256=sha(ROOT/payload['m2_raw_audit.py']),payload_sources=payload,
        source_sha256={name:sha(ROOT/name) for name in sorted(sources)},
        all32_required_before_dataset_admission=True,no_early_stop_at48=True,stop_on=['qualification failure','UNKNOWN','audit failure','publication failure','renewal failure'],
        known_provider_only_history_omissions='No additional known unindexed registered mainline cohort; unobserved arbitrary provider history is not claimed observed',
        root_dedup_receipt_sha256=sha(REPORT/'ROOT_DEDUP_SCAN.json'),formal_updates=0,dataset_array_export=False,
        actual_native_qualification='NOT_RUN',cloud_self_release='NOT_VERIFIED_LOCAL_CONTROLLER_REQUIRED',
        created_at_utc=datetime.now(timezone.utc).isoformat())
    if final:
        proof=read(REPORT/'EXECUTION_LOCAL_VERIFICATION.json')
        if proof['status']!='PASS' or proof['native_calls']!=0 or proof['VM_requests']!=0:raise ValueError('Actual local production proof required')
        c['local_verification_sha256']=sha(REPORT/'EXECUTION_LOCAL_VERIFICATION.json')
        c['host_launcher_preflight_sha256']=sha(REPORT/'HOST_LAUNCHER_PREFLIGHT.json')
        c['cpu_sdk_preflight_sha256']=sha(REPORT/'CPU_SDK_PREFLIGHT.json')
        c['proxy_refresh_preflight_sha256']=sha(REPORT/'PROXY_REFRESH_PREFLIGHT.json')
    c['contract_id']=sha256(json.dumps(c,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    save(PLAN/'EXECUTION_CONTRACT.json',c)
    print(json.dumps(dict(status=c['status'],contract_id=c['contract_id'],source_files=len(sources),VM_requests=0)))
    return c


if __name__=='__main__':build('--freeze' in sys.argv)
