"""Bind actual DATA192 source packet to a fresh CPU owner run; no API calls."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.pusht_dataset192_cloud_20261022.host import validate,TASK,OWNER,SHARED
from binding import read,write,sha,POLICY

def bind(delivery_path,sdk_credential,access_path,output=None):
    delivery=read(delivery_path);packet=Path(delivery['source_packet']).resolve();packet.relative_to(ROOT)
    if sha(packet)!=delivery['sha256'] or packet.stat().st_size!=delivery['bytes']:raise ValueError('Exact cold-verified source packet required')
    report=ROOT/'reports/pusht_dataset192_cloud_20261022';plan=ROOT/'plans/pusht_dataset192_cloud_20261022';plan.mkdir(parents=True,exist_ok=True)
    original=read(ROOT/'plans/pusht_data_extension_20261022/EXECUTION_CONTRACT.json')
    environment=read(ROOT/'reports/branch1_cont100min_r1_20261021/INPUT_OBJECTS.json')
    if any(original['environment_ref'][k]!=environment['native_environment'][k] for k in ('file_id','sha256','bytes')):raise ValueError('Exact shared CPU wheelhouse differs')
    previous=read(ROOT/'reports/smolvla_windows_cpu_20261022/HOST_BINDING.json')
    files=[]
    for name in ('host_runner.py','binding.py','consumer.py','transport.py','sdk_websocket.py','contents_readback_v6.py','kernel_timeout_v5.py','contents_readback_v4.py','oauth_evidence_v4.py','diagnostic_live_v3.py','send_diagnostics_v3.py','error_evidence.py','kernel_entry_v3.py','runtime_diagnostics.py','b1_student_observation_v1.py'):files.append(SHARED/name)
    runtime=ROOT/'scripts/colab_maintenance_20261021/runtime'
    files += [runtime/n for n in ('capture.py','lifecycle.py','lifecycle_v2.py','windows_guard_v1.py','windows_account_v1.py','wsl_short_transaction_v1.py')]
    files += [ROOT/'scripts/colab_cli_20261020/allocation_intent.py',ROOT/'scripts/colab_cli_20261020/m2_v4/owner_identity.py']
    site=ROOT/'.runtime/colab_cli_20261020/venv/lib/python3.12/site-packages'
    for name in ('colab_cli','jupyter_kernel_client','html2text','websocket'):files+=list((site/name).rglob('*.py'))
    files+=list(Path(__file__).parent.glob('*.py'))
    tr=original['transport_path'];namespace='plans/pusht_data_extension_20261022/NAMESPACE.json'
    files += [ROOT/tr,ROOT/namespace,ROOT/previous['drive_adapter']['path'],ROOT/previous['allocation_transaction']['public_module_path']]
    bootstrap={n:(Path(__file__).parent/n).relative_to(ROOT).as_posix() for n in ('cloud_job.py','job_launcher.py','common.py')}
    bootstrap.update({'drive_transport.py':tr,'NAMESPACE.json':namespace})
    cfg=dict(task_id=TASK,source_packet_sha256=delivery['sha256'],pool_contract_id=delivery['pool_contract_id'],collection_contract_id=delivery['collection_contract_id'],
             raw_download_bytes=delivery['raw_download_bytes'],environment_ref=original['environment_ref'],environment_manifest_sha256=environment['environment_manifest_sha256'])
    b=dict(schema='data192.cpu.host.v1',scope=TASK,scientific_task_id=TASK,owner_thread=OWNER,policy_mode=POLICY,
           user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',max_new_assignments=1,replacement_attempts=0,
           ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2',sdk_request=dict(variant='DEFAULT',accelerator='NONE',shape=0),accelerator='NONE',
           canonical_project_root=str(ROOT),run_dir=str(report/'run001'),private_dir=str(report/'.private/run001'),
           access_path=str(Path(access_path).resolve()),sdk_credential_path=str(Path(sdk_credential).resolve()),alias='data192-cpu-export-001',
           source_packet_path=packet.relative_to(ROOT).as_posix(),source_packet_sha256=delivery['sha256'],job_config=cfg,bootstrap=bootstrap,
           namespace_path=namespace,drive_transport_path=tr,original_drive_transport_sha256=sha(ROOT/tr),drive_adapter=previous['drive_adapter'],
           allocation_transaction=previous['allocation_transaction'],qualification_only=False,source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in set(files)})
    if Path(b['run_dir']).exists():raise FileExistsError('Fresh DATA192 run required')
    target=Path(output).resolve() if output else plan/'HOST_BINDING.json';target.relative_to(plan)
    write(target,b);validate(target,require_access=False)
    return dict(binding=str(target),sha256=sha(target),sources=len(b['source_sha256']),VM=0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--delivery',required=True);p.add_argument('--sdk-credential',required=True);p.add_argument('--access',required=True)
    p.add_argument('--output');a=p.parse_args();print(json.dumps(bind(a.delivery,a.sdk_credential,a.access,a.output)))
