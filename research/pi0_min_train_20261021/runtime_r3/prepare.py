"""Freeze a pi0-specific caller over E/L/S code; no credential writes or VM."""
import argparse,json,sys
from pathlib import Path
from .host_adapter import ROOT,SHARED,CASE,CASE_SHA,OWNER,SCOPE,validate
from binding import POLICY,read,sha,write
from case_delivery import transaction

def closure():
 files=list(Path(__file__).parent.glob('*.py'))
 files += [SHARED/name for name in ('binding.py','transport.py','consumer.py','host_runner.py','sdk_websocket.py',
  'diagnostic_live_v3.py','send_diagnostics_v3.py','kernel_entry_v3.py','error_evidence.py','runtime_diagnostics.py',
  'finite_adapter.py','finite_launcher.py','case_delivery.py','oauth_evidence_v4.py','contents_readback_v4.py')]
 files += [ROOT/name for name in ('scripts/colab_maintenance_20261021/runtime/lifecycle.py',
  'scripts/colab_maintenance_20261021/runtime/lifecycle_v2.py','scripts/colab_maintenance_20261021/runtime/capture.py',
  'scripts/colab_maintenance_20261021/runtime/windows_account_v1.py','scripts/colab_maintenance_20261021/runtime/windows_guard_v1.py',
  'scripts/colab_cli_20261020/allocation_intent.py','scripts/colab_cli_20261020/m2_v4/owner_identity.py',
  'scripts/colab_maintenance_20261021/storage/readonly_drive.py')]
 site=ROOT/'.runtime/colab_cli_20261020/venv/lib/python3.12/site-packages'
 for name in ('colab_cli','jupyter_kernel_client','html2text'):files+=list((site/name).rglob('*.py'))
 files+=list((site/'websocket').glob('*.py'))
 return sorted(set(files))

def build(output,run_dir,private_dir,access,sdk):
 case=read(ROOT/CASE);source_refs=read(ROOT/'reports/colab_maintenance_20261021/storage/PI0_R3_PROVIDER_REFS.json')
 references=dict(source_refs,environment=case['environment'],**case['environment_support'])
 public=ROOT/'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment'
 transport=public/'drive_transport_20261021/drive_transport_models_v2.py'
 namespace=public/'drive_transport_20261021/qualification/model_namespaces_v2/namespace-pi0.json'
 tx=transaction();files=closure()+[ROOT/CASE,ROOT/case['contract_path'],transport,namespace,ROOT/tx['path'],ROOT/tx['public_module_path']]
 drive='scripts/colab_maintenance_20261021/storage/readonly_drive.py'
 b=dict(schema='pi0.windows.host_binding.v3',scope=SCOPE,owner_thread=OWNER,scientific_task_id=case['task_id'],case_kind='pi0',
  case_path=CASE,case_sha256=CASE_SHA,ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2',entry_revision='SHARED_INIT_QUERY_R6_PARITY_V3',
  transport_revision='BOUNDED_CONTENTS_GET_AND_OAUTH_EVIDENCE_V4',
  policy_mode=POLICY,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',accelerator='A100',sdk_request=dict(variant='GPU',accelerator='A100',shape=0),
  canonical_project_root=str(ROOT),run_dir=str(Path(run_dir).resolve()),private_dir=str(Path(private_dir).resolve()),
  access_path=str(Path(access).resolve()),sdk_credential_path=str(Path(sdk).resolve()),alias='pi0-r3-a100-'+Path(run_dir).name,
  remote_prefix='/content/pi0_r3',references=references,namespace_path=namespace.relative_to(ROOT).as_posix(),
  remote_transport_path=transport.relative_to(ROOT).as_posix(),drive_transport_path=transport.relative_to(ROOT).as_posix(),
  original_drive_transport_sha256=sha(transport),drive_adapter=dict(path=drive,sha256=sha(ROOT/drive)),
  allocation_transaction=tx,initial_access_minimum_valid_seconds=3000,qualification_only=False,
  source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))})
 if Path(access).is_file():
  b.update(initial_access_sha256=sha(access),initial_access_expiry_epoch=read(access)['expires_at_epoch'])
 write(output,b);validate(output,require_access=False)
 return dict(path=str(output),sha256=sha(output),sources=len(b['source_sha256']),status='PI0_HOST_PREPARED_NO_ALLOCATION',
  required_ticket_status='PI0_WINDOWS_MIN_TRAIN_ADMITTED',source_and_case_frozen=True,actual_models=0,actual_optimizer_updates=0)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--run',required=True);p.add_argument('--private',required=True);p.add_argument('--access',required=True);p.add_argument('--sdk',required=True);a=p.parse_args()
 print(json.dumps(build(a.output,a.run,a.private,a.access,a.sdk)))
