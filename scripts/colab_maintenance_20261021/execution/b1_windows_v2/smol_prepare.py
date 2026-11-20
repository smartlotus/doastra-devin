"""Explicit Smol publication-model revision; original CPU001 bytes are references."""
from pathlib import Path
from binding import ROOT,POLICY,read,sha,write
from prepare import closure
from smol_adapter import SOURCE,FILES,OWNER,SCOPE,TASK,PUBLICATION,G1_SHA,G1_DIGEST,DRIVE,DRIVE_SHA,source_inputs


def bind(output,run_dir,private_dir,access,sdk_credential,transaction,qualification_only=False):
    contract=source_inputs();here=Path(__file__).resolve().parent
    files=closure()+[here/name for name in ('smol_adapter.py','smol_entry.py','smol_launch.py','smol_launcher.py','smol_prepare.py','error_evidence.py','runtime_diagnostics.py','kernel_entry_v3.py','send_diagnostics_v3.py','diagnostic_live_v3.py')]
    files += [ROOT/SOURCE/name for name in FILES];files.append(ROOT/DRIVE)
    drive='scripts/colab_maintenance_20261021/storage/readonly_drive.py';files.append(ROOT/drive)
    if transaction:files += [ROOT/transaction['path'],ROOT/transaction['public_module_path']]
    value=dict(schema='doastra.smol.windows.cpu_host_binding.v2',scope=SCOPE,owner_thread=OWNER,scientific_task_id=TASK,
        parent_contract_sha256=G1_SHA,parent_contract_digest=G1_DIGEST,publication_model=PUBLICATION,
        parent_diagnostic_publisher_sha256=contract['diagnostic_publisher_sha256'],
        parent_publisher_selected=False,old_R2C_CLI_promotion_reproduced=False,
        entry_revision='SHARED_INIT_QUERY_R6_PARITY_V3',
        ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2',policy_mode=POLICY,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',
        accelerator='NONE',sdk_request=dict(variant='DEFAULT',accelerator='NONE',shape=0),canonical_project_root=str(ROOT),
        run_dir=str(Path(run_dir).resolve()),private_dir=str(Path(private_dir).resolve()),access_path=str(Path(access).resolve()),
        sdk_credential_path=str(Path(sdk_credential).resolve()),alias=contract['alias'],drive_transport_path=DRIVE,
        original_drive_transport_sha256=DRIVE_SHA,drive_adapter=dict(path=drive,sha256=sha(ROOT/drive)),allocation_transaction=transaction,
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files if p.name!='AGENTS.md'},qualification_only=qualification_only)
    write(output,value);return dict(binding=str(output),sha256=sha(output),actual_VM=0)
