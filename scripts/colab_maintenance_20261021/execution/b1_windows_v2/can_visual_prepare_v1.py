"""Prepare only; an independently authorized accurate native ticket is still required."""
import argparse,json
from pathlib import Path
from binding import ROOT,read,write,sha,POLICY
from prepare import closure
from can_visual_adapter_v1 import source_packet,validate,PACKET,PACKET_SHA,OWNER,SCOPE

FILES=('can_visual_adapter_v1.py','can_visual_audit_v1.py','can_visual_prepare_v1.py','can_visual_entry_v1.py','can_visual_launch_v1.py','can_compact_size_v2.py',
       'contents_readback_v6.py','kernel_timeout_v5.py','contents_readback_v4.py','oauth_evidence_v4.py',
       'diagnostic_live_v3.py','send_diagnostics_v3.py','kernel_entry_v3.py','runtime_diagnostics.py','error_evidence.py')

def bind(request_path):
    request=read(request_path);packet,c=source_packet();here=Path(__file__).resolve().parent
    if request['science_handoff_sha256']!=PACKET_SHA or request['candidate_sha256']!=packet['candidate']['sha256']:raise ValueError('Exact owner visual request required')
    parent=read(ROOT/'reports/branch3_can_r2_20261020/can_windows_kernel_v3_20261022/HOST_BINDING.json')
    files=closure()+[here/name for name in FILES]+[ROOT/PACKET,ROOT/packet['candidate']['path'],ROOT/packet['cold_template']['path'],ROOT/'extensions/can_r2/min_path_policy.py']
    files += [ROOT/name for name in packet['source_files']]+[ROOT/name for name in packet['reference_files']]
    files += [ROOT/item['path'] for item in c['auxiliary_files'].values()]
    value=dict(schema='doastra.can.visual.windows.host_binding.v1',scope=SCOPE,owner_thread=OWNER,
        packet_sha256=PACKET_SHA,scientific_task_id='CAN_VISUAL_ACTION_V1',ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2',
        policy_mode=POLICY,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',
        sdk_request=dict(variant='DEFAULT',accelerator='NONE',shape=0),accelerator='NONE',canonical_project_root=str(ROOT),
        alias='can-visual-'+Path(request['run_dir']).name,preparation_only=True,current_native_authorization=False,
        allocation_transaction=parent['allocation_transaction'],drive_adapter=parent['drive_adapter'],
        drive_transport_path=c['storage']['source_file'],original_drive_transport_sha256=c['storage']['source_sha256'],
        qualification_only=False,source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files if p.name!='AGENTS.md'})
    for key in ('run_dir','private_dir','access_path','sdk_credential_path'):
        path=Path(request[key]).resolve();path.relative_to(ROOT);value[key]=str(path)
    if Path(value['run_dir']).exists():raise FileExistsError('Fresh visual run required')
    write(request['binding_path'],value);validate(request['binding_path'],require_access=False)
    return dict(binding=request['binding_path'],sha256=sha(request['binding_path']),source_members=len(value['source_sha256']),actual_VM=0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);a=p.parse_args();print(json.dumps(bind(a.request)))
