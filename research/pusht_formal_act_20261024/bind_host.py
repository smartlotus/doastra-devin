"""Prepare a host binding without credentials, tickets, allocation or ledger writes."""
from pathlib import Path
import argparse
import json
from .portable_unit.manifest import atomic, read, sha

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
TASK='PUSHT-FORMAL-ACT-FOUR-MODELS-20261024'
OWNER='01a1697a-601b-7c50-bc59-0cda4d940adf'


def build(packet_receipt, output, sdk_credential, resume_bundle=None, run_number=1):
    prepared_path=Path(packet_receipt).resolve(); prepared_path.relative_to(ROOT)
    sdk=Path(sdk_credential).resolve(); sdk.relative_to(ROOT)
    prepared=read(prepared_path)
    parent_path=ROOT/'plans/pusht_dataset192_cloud_readback_20261023/HOST_BINDING_V2.json'
    parent=read(parent_path)
    intent=read(ROOT/'reports/pusht_dataset192_cloud_readback_20261023/run001/INTENT.json')
    acceptance=read(ROOT/'reports/pusht_dataset192_cloud_readback_20261023/run001/FINAL_ACCEPTANCE.json')
    if intent['contract_sha256']!=sha(parent_path) or acceptance['release']['status']!='RELEASE_CONFIRMED':
        raise ValueError('Use the exact actually executed and released infrastructure binding')
    # Reuse the original frozen infrastructure. Do not rewrite a historical
    # dependency fingerprint to disguise a drift in the qualified adapters.
    dependencies=dict(parent['source_sha256'])
    drift=[name for name,expected in dependencies.items() if not (ROOT/name).is_file() or sha(ROOT/name)!=expected]
    if drift: raise ValueError('Qualified host dependency drift: '+', '.join(drift))
    sources=list(HERE.glob('*.py'))
    sources += [ROOT/'research/pusht_dataset192_mainline_recovery_v7_20261023/route.py',
                ROOT/'scripts/colab_maintenance_20261021/runtime/windows_guard_v1.py']
    for path in sources: dependencies[path.relative_to(ROOT).as_posix()]=sha(path)
    report=ROOT/'reports/pusht_formal_act_20261024'
    if type(run_number) is not int or run_number<1 or (resume_bundle and run_number<2): raise ValueError('Distinct continuation run number required')
    run_name='run'+str(run_number).zfill(3)
    b={k:parent[k] for k in ('allocation_transaction','drive_adapter','drive_transport_path',
        'original_drive_transport_sha256','namespace_path','route_policy','canonical_project_root')}
    b.update(schema='formal-act.host.v1',scope=TASK,scientific_task_id=TASK,owner_thread=OWNER,
        infrastructure_evidence=dict(binding=parent_path.relative_to(ROOT).as_posix(),binding_sha256=sha(parent_path)),
        qualification_only=False,policy_mode='NO_USER_CAP',user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',
        max_new_assignments=1,replacement_attempts=0,ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2',
        sdk_request=dict(variant='GPU',accelerator='T4',shape=0),accelerator='T4',
        alias='formal-act-four-models-20261024-'+str(run_number).zfill(3),run_dir=str(report/run_name),private_dir=str(report/'.private'/run_name),
        access_path=str(report/'.private/initial/active_access.json'),access_projection=str(report/'.private/initial/active_access.json'),
        initial_access_generation=str(report/'.private/initial/initial_generation.json'),sdk_credential_path=str(sdk),
        source_sha256=dependencies,source_packet_path=prepared['source_packet_path'],
        source_packet_sha256=prepared['source_packet_sha256'],
        prepared_packet_path=prepared_path.relative_to(ROOT).as_posix(),
        training_contract_path=(HERE/'FORMAL_EXECUTION_CONTRACT.json').relative_to(ROOT).as_posix(),
        training_contract_sha256=sha(HERE/'FORMAL_EXECUTION_CONTRACT.json'),
        job_config=dict(task_id=TASK,training_contract_id=prepared['training_contract_id'],
                        deployment_manifest_sha256=prepared['deployment_manifest_sha256']),
        auth_preparation=dict(initial_minimum=2700,force_refresh=False,producer='EXISTING_MAINLINE_ACCESS_V4',
                              renewal='CONFIRMED_COMPLETE_COMPUTE_OR_PROVIDER_OBJECT_BOUNDARY'))
    b['bootstrap']={name:(HERE/name).relative_to(ROOT).as_posix() for name in ('cloud_job.py','job_launcher.py','small_bundle.py','resume_bundle.py')}
    b['bootstrap'].update({'common.py':'research/pusht_dataset192_cloud_20261022/common.py',
        'bootstrap_packet.py':'research/pusht_dataset192_export_fix_20261023/bootstrap_packet.py','NAMESPACE.json':b['namespace_path']})
    if resume_bundle:
        from .resume_bundle import inspect
        resume_path=Path(resume_bundle).resolve();resume_path.relative_to(ROOT)
        payload=read(resume_path);inspect(payload)
        if payload['original_context']['source_packet_sha256']!=prepared['source_packet_sha256']:
            raise ValueError('Continuation requires the identical frozen packet')
        b.update(resume_bundle_path=resume_path.relative_to(ROOT).as_posix(),resume_bundle_sha256=sha(resume_path))
        b['job_config'].update(resume_bundle_sha256=sha(resume_path),original_base=payload['original_base'],origin_notebook_uuid=payload['origin_notebook_uuid'])
    path=Path(output).resolve(); path.relative_to(ROOT/'plans/pusht_formal_act_20261024')
    atomic(path,b)
    return dict(status='HOST_BINDING_PREPARED_NO_TICKET_NO_ALLOCATION',path=str(path),sha256=sha(path),
                source_dependencies=len(dependencies),packet_status=prepared['status'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet-receipt',required=True)
    p.add_argument('--output',required=True);p.add_argument('--sdk-credential',required=True)
    p.add_argument('--resume-bundle');p.add_argument('--run-number',type=int,default=1)
    a=p.parse_args();print(json.dumps(build(a.packet_receipt,a.output,a.sdk_credential,a.resume_bundle,a.run_number),indent=2))
