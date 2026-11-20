"""Bind only the approved Can host metadata; preserve all Linux science bytes."""
from pathlib import Path
from binding import ROOT,POLICY,read,sha,write
from prepare import closure
from can_adapter import PACKET,PACKET_SHA,OWNER,SCOPE,source_packet


def bind(output,run_dir,private_dir,access,sdk_credential,transaction,qualification_only=False):
    packet,parent=source_packet();here=Path(__file__).resolve().parent
    files=closure()+[here/'can_adapter.py',here/'can_prepare.py',ROOT/PACKET]
    files += [ROOT/packet[k]['path'] for k in ('parent_frozen_contract','parent_candidate','science_snapshot','template_archive','source_template','exact_existing_packer')]
    files += [ROOT/name for name in packet['source_files']]
    files += [ROOT/item['path'] for item in packet['public_auxiliary'].values()]
    files += [ROOT/'extensions/can_r2/min_path_policy.py']
    drive='scripts/colab_maintenance_20261021/storage/readonly_drive.py';files.append(ROOT/drive)
    if transaction:files += [ROOT/transaction['path'],ROOT/transaction['public_module_path']]
    value=dict(schema='doastra.can.windows.host_binding.v1',scope=SCOPE,owner_thread=OWNER,
        ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2',
        packet_sha256=PACKET_SHA,science_canonical_sha256=packet['science_canonical_sha256'],
        scientific_task_id='CAN_MIN_PATH_DIAG_R4',policy_mode=POLICY,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',
        accelerator='NONE',sdk_request=dict(variant='DEFAULT',accelerator='NONE',shape=0),canonical_project_root=str(ROOT),
        run_dir=str(Path(run_dir).resolve()),private_dir=str(Path(private_dir).resolve()),access_path=str(Path(access).resolve()),
        sdk_credential_path=str(Path(sdk_credential).resolve()),alias='can-win-'+Path(run_dir).name,
        drive_transport_path=packet['storage']['source_file'],original_drive_transport_sha256=packet['storage']['source_sha256'],
        drive_adapter=dict(path=drive,sha256=sha(ROOT/drive)),allocation_transaction=transaction,
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files if p.name!='AGENTS.md'},qualification_only=qualification_only)
    write(output,value);return dict(binding=str(output),sha256=sha(output),scope=SCOPE,actual_VM=0)
