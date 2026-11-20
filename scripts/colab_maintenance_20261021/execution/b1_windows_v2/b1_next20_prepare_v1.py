"""Freeze only real NEXT20 input/provider/source hashes after owner preparation."""
import argparse,json
from pathlib import Path
from binding import ROOT,read,write,sha
from b1_next20_plan_v1 import validate,TASK,OWNER
FILES=('b1_next20_plan_v1.py','b1_next20_exchange_v1.py','b1_next20_prepare_v1.py','b1_next20_entry_v1.py','b1_next20_launch_v1.py',
       'windows_active_slot_v1.py','b1_student_observation_v1.py','oauth_evidence_v4.py','diagnostic_live_v3.py','send_diagnostics_v3.py','error_evidence.py')

def bind(parent_host,inputs_path,output,run_dir,private_dir,access,sdk_credential):
    parent=read(parent_host);ip=Path(inputs_path).resolve();ip.relative_to(ROOT);inputs=read(ip)
    for name,digest in parent['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Parent lifecycle source drift')
    b=dict(parent,schema='b1.next20.host.v1',scope=TASK,scientific_task_id=TASK,owner_thread=OWNER,
        inputs_path=ip.relative_to(ROOT).as_posix(),inputs_sha256=sha(ip),alias='b1-next20-'+Path(run_dir).name,
        sdk_request=dict(variant='DEFAULT',accelerator='NONE',shape=0),accelerator='NONE',
        provider_lease_deadline_epoch=None,max_new_assignments=1,replacement_attempts=0,source_sha256=dict(parent['source_sha256']))
    for key,value in dict(run_dir=run_dir,private_dir=private_dir,access_path=access,sdk_credential_path=sdk_credential).items():
        p=Path(value).resolve();p.relative_to(ROOT);b[key]=str(p)
        if key in ('run_dir','private_dir') and p==Path(parent[key]).resolve():raise ValueError('New scope paths required')
    if Path(b['run_dir']).exists():raise FileExistsError('Existing run cannot be replayed')
    for key in ('sdk_snapshot_revision','sdk_snapshot_sha256','sdk_snapshot_expiry_epoch','counter_semantics'):b.pop(key,None)
    files=[Path(__file__).with_name(n) for n in FILES]+[ip,ROOT/inputs['scope_path'],ROOT/inputs['initial_ledger_path'],ROOT/inputs['source_contract_path']]
    files += [ROOT/item['path'] for item in list(inputs['bootstrap'].values())+list(inputs['t1_sources'].values())]
    for p in files:b['source_sha256'][p.relative_to(ROOT).as_posix()]=sha(p)
    write(output,b);validate(output,require_access=False)
    return dict(binding=str(output),sha256=sha(output),sources=len(b['source_sha256']),actual_VM=0)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('parent-host','inputs-path','output','run-dir','private-dir','access','sdk-credential'):p.add_argument('--'+name,required=True)
    a=p.parse_args();print(json.dumps(bind(a.parent_host,a.inputs_path,a.output,a.run_dir,a.private_dir,a.access,a.sdk_credential)))
