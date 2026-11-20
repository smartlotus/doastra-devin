"""Prepare only small inputs, then freeze M2 after actual provider staging/tests."""
from pathlib import Path
from datetime import datetime
from collections import Counter
import importlib.util
import json
import sys

from scripts.colab_cli_20261020.m2_v4.m2_common import *


def copy_once(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as out:out.write(source.read_bytes())


def inputs():
    require(not (PLAN/'INPUTS.json').exists(),'M2 input preparation already exists')
    PLAN.mkdir(parents=True,exist_ok=True);LOCAL.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    source_plan=ROOT/'plans/pusht_observation_m2_20261021'
    observation=read(source_plan/'OBSERVATION_CONTRACT.json')
    proposal=read(source_plan/'COLLECTION_PROPOSAL.json')
    m1_plan=ROOT/'plans/pusht_pool_a160_20261021_v1/m1_transport_v2'
    copy_once(source_plan/'OBSERVATION_CONTRACT.json',PLAN/'OBSERVATION_CONTRACT.json')
    copy_once(m1_plan/'T0.json',PLAN/'T0.json');copy_once(m1_plan/'NAMESPACE.json',PLAN/'NAMESPACE.json')
    old_result=read(ROOT/'reports/pusht_pool_a160_20261021_v1/attempt002/RESULT.json')
    historical=[row for row in old_result['units'] if row['ordinal']<128]
    require(len(historical)==128 and dict(Counter(row['status'] for row in historical))==proposal['historical_counts'],
            'Original history denominator/outcomes differ')
    audit=read(ROOT/'reports/pusht_pool_a160_20261021_v1/attempt002/OLD_RAW_ADMISSION.json')
    seen=sorted({value['initial_fingerprint'] for value in audit['audits'].values() if value.get('initial_fingerprint')})
    history=dict(rows=historical,initial_fingerprints=seen,old_raw_audit_sha256=sha(
        ROOT/'reports/pusht_pool_a160_20261021_v1/attempt002/OLD_RAW_ADMISSION.json'),
        disclosure=proposal['historical_disclosure'])
    write(LOCAL/'HISTORY.json',history)
    t0=read(PLAN/'T0.json')
    values=dict(observation_contract=observation,proposal=proposal,
        science_ref=read(m1_plan/'STAGED_SCIENCE.json'),environment_ref=t0['existing_input_receipt'],
        history_local_relative=(LOCAL/'HISTORY.json').relative_to(ROOT).as_posix(),
        history_sha256=sha(LOCAL/'HISTORY.json'),history_bytes=(LOCAL/'HISTORY.json').stat().st_size)
    write(PLAN/'INPUTS.json',values)
    print(json.dumps(dict(status='M2_INPUTS_PREPARED_NO_VM',history_bytes=values['history_bytes'],
                         history_sha256=values['history_sha256'],history_source=values['history_local_relative'])))


def freeze():
    require(not (PLAN/'EXECUTION_CONTRACT.json').exists(),'Executable contract already frozen')
    values=read(PLAN/'INPUTS.json');proposal=values['proposal'];observation=values['observation_contract']
    reference=read(PLAN/'HISTORY_PROVIDER_RECEIPT.json')
    require(reference['tier']=='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            and reference['sha256']==values['history_sha256'] and reference['bytes']==values['history_bytes'],
            'Actual history provider staging required before renting')
    tests=read(REPORT/'OFFLINE_VERIFICATION.json')
    require(tests['status']=='PASS' and tests['VM_allocations']==0 and tests['native_calls']==0,
            'Necessary focused IO/T1/policy verification missing')
    history=read(LOCAL/'HISTORY.json')
    fallback=[]
    for row in history['rows']:
        fallback.append({k:row[k] for k in ['root','ordinal','key','condition','delta','status',
            'label_qualified','source_contract','actual_native_exposure'] if k in row})
    parent_input=ROOT/'inputs/NATIVE_PARENT_CONTRACT.json'
    original=read(parent_input if parent_input.exists() else ROOT/'.runtime/pusht_round2_20261020_v1/bundle/ROUND2_CONTRACT.json')
    exclude={'assets','contract_id','collection_units','holdout_roots','optimization_seeds','updates_per_model',
             'effective_batch','model_count','initialization','doses','condition_counts','selection','source_sha256'}
    native={key:value for key,value in original.items() if key not in exclude}
    require(native['label']==proposal['label'] and native['unit_wall_s']==1800,'Native science config drift')
    base=ROOT/'scripts/colab_cli_20261020/m2_v4'
    payload={name:'scripts/colab_cli_20261020/m2_v4/'+name for name in
             ['m2_common.py','m2_collect_cloud.py','m2_child.py','cloud_saved_timing.py']}
    payload.update({'m2_gate.py':'research/pusht_observation_m2_20261021/gate.py',
        'm2_raw_audit.py':'research/pusht_round2_20261020_v1/admission_audit.py',
        'drive_transport.py':(PUBLIC/'drive_transport.py').relative_to(ROOT).as_posix()})
    sources=[base/name for name in ['m2_common.py','m2_collect_cloud.py','m2_child.py','m2_control.py',
        'm2_cli.py','m2_auth_tick.py','m2_entry.py','m2_bootstrap.py','M2_CLI.ps1','Launch_M2.ps1',
        'Launch_M2.bat','Status_M2.bat','Monitor_M2.bat','Pause_M2.bat','m2_prepare.py','budget_probe.py','__init__.py','cloud_saved_timing.py']]
    sources += [ROOT/path for path in payload.values()]
    sources += [PUBLIC/'controller_access.py', base/'allocation.py',base/'owner_identity.py',
                ROOT/'scripts/colab_cli_20261020/allocation_intent.py']
    sources += [ROOT/'scripts/colab_cli_20261020/cli.py',ROOT/'scripts/colab_cli_20261020/saved_timing_control.py']
    contract=dict(schema='pusht-m2-provider-collect-exec-v1',status='FROZEN_NOT_RESOURCE_TICKET',
        authority='CURRENT_DISPATCH_R0_M2_COLLECT_CONDITIONAL_EXECUTION',owner_thread=OWNER,
        task_id='M2_COLLECT',session=SESSION,source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        payload_sources=payload,public_source_sha256={name:sha(PUBLIC/name) for name in
            ('drive_transport.py','controller_access.py')},namespace_sha256=sha(PLAN/'NAMESPACE.json'),
        t0_sha256=sha(PLAN/'T0.json'),observation_contract_sha256=sha(PLAN/'OBSERVATION_CONTRACT.json'),
        observation_contract=observation,production_assets=observation['production_assets'],
        native_config=native,auditor_sha256=sha(ROOT/payload['m2_raw_audit.py']),
        science_ref=values['science_ref'],environment_ref=values['environment_ref'],history_ref=reference,
        historical_rows_fallback=fallback,historical_raw_bytes=proposal['estimated_old_cost']['raw_bytes_sum'],
        historical_disclosure=proposal['historical_disclosure'],collection_units=proposal['collection_units'],
        maximum_cpu_assignments=1,maximum_gpu_assignments=0,maximum_lease_seconds=10800,cumulative_lease_cap_seconds=14400,
        collection_active_wall_seconds=7200,maximum_shared_account_decrease_cu=2,
        round_baseline_cu=195,round_stop_new_drawdown_cu=19,round_hard_drawdown_cu=20,
        mainline_slice_cap_cu=5,round_cap_cu=20,purchase=False,
        latest_allocation_epoch=datetime.fromisoformat('2026-10-21T20:10:00+08:00').timestamp(),
        original_proposal_id=proposal['contract_id'],root_limits=dict(native1800=1800,seal_audit600=600,
            cumulative_provider180=180,active_root_lookahead=2580,lease_root_lookahead=3180,
            sweeps=25,live_controls=1000,trial_controls=25000),
        capacity=dict(old_plus_new_raw_bytes=16*1024**3,VM_floor_bytes=8*1024**3,next_root_raw_bytes=2*1024**3,
            next_root_peak_local_bytes=3*2*1024**3,provider_required_free_bytes=16*1024**3-proposal['estimated_old_cost']['raw_bytes_sum']+2*1024**3),
        T1=dict(unit_seconds=2400,sync_seconds=180,renew_margin=300,real_qualification_before_roots=True,
            protocol='Immutable access hash slot -> actual download SHA -> complete response selection; old slot retained',
            root_open_min_actual_lifetime=2700,initial_access='BOOTSTRAP_ONLY_MIN900S_NOT_4H',
            first_qualification='Actual forced refresh/private publication/provider probe then A-only source gate'),
        backlog=dict(max_unconfirmed=1,max_age_seconds=180),closeout_seconds=600,
        provider_order='OPENED barrier -> unchanged producer -> immediate raw provider confirmation -> raw audit -> COMMITTED metadata',
        safety='Full160 dispositions; stop cohort on unknown/audit/publish/renewal failure; no replacements or early48stop',
        pause='Manual pause closes at root boundary; cost/lease hard stop preserves unconfirmed UNKNOWN',
        credential_secrets_on_VM='ACCESS_ONLY',cloud_self_release='NOT_VERIFIED_LOCAL_WINDOWS_WSL_NETWORK_REQUIRED',
        formal_updates=0,dataset_array_export=False,manuscript=False,
        prior_M1_cost_lineage=dict(path='reports/pusht_pool_a160_20261021_v1/attempt002/m1_transport_v2/FINAL_ACCEPTANCE.json',
            sha256=sha(ROOT/'reports/pusht_pool_a160_20261021_v1/attempt002/m1_transport_v2/FINAL_ACCEPTANCE.json')))
    revision=read(PLAN/'RESOURCE_REVISION.json')
    require(revision.get('status') == 'R0_APPROVED_FUTURE_FINITE_SCOPE',
            'Input-ready preparation is not a new resource grant')
    contract['latest_allocation_epoch'] = revision['latest_allocation_epoch']
    contract['maximum_lease_seconds'] = revision['maximum_new_lease_seconds']
    require(0 < contract['maximum_lease_seconds'] <= 10800
            and revision['prior_lease_seconds']+contract['maximum_lease_seconds'] <= 14400,
            'Prior rentals and new scope must fit the cumulative cap')
    disposition=revision['prior_allocation_disposition_ref']
    require(sha(ROOT/disposition['path']) == disposition['sha256'], 'Prior allocation resolution evidence differs')
    require(read(ROOT/disposition['path'])['status'] in {'RESOLVED_CLOSED','REQUEST_PROVEN_NOT_ALLOCATED'},
            'Unknown allocation must be resolved before freezing a new paid scope')
    contract.update(budget_revision='MAINLINE_INPUT_READY_FUTURE_FINITE_SCOPE_ONLY',parent_executable_contract='1da3f159f23de9cc4d9c93102c8677f35f37a612f5cf14b48e45204f9ad1db03',original_baseline_raw=revision['original_baseline_raw'],original_hard_deadline=revision['original_hard_deadline'],prior_lease_seconds=revision['prior_lease_seconds'],initial_peak_shared_drawdown=revision['cumulative_peak_shared_drawdown'],resource_revision=revision)
    contract['contract_id']=digest(contract)
    write(PLAN/'EXECUTION_CONTRACT.json',contract)
    print(json.dumps(dict(status='M2_EXECUTION_FROZEN_NOT_LAUNCH_AUTHORITY',contract_id=contract['contract_id'])))


if __name__=='__main__':
    if sys.argv[1:] == ['inputs']:inputs()
    elif sys.argv[1:] == ['freeze']:freeze()
    else:raise ValueError('Use inputs then freeze after actual provider staging and focused checks')
