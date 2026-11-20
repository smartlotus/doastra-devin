"""Late bind real student input hashes; never invent pending checkpoint identities."""
import argparse,json
from pathlib import Path
from binding import ROOT,read,write,sha
from b1_student_adapter_v1 import TASK,OWNER,validate
FILES=('b1_student_adapter_v1.py','b1_student_observation_v1.py','b1_student_prepare_v1.py','b1_student_entry_v1.py','b1_student_launch_v1.py')

def bind(parent_host,inputs_path,output,run_dir,private_dir,access,sdk_credential):
    old=read(parent_host);inputs_path=Path(inputs_path).resolve();inputs_path.relative_to(ROOT);inputs=read(inputs_path)
    for name,digest in old['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Parent lifecycle dependency changed')
    b=dict(old,schema='b1.student.host.v1',scope=TASK,scientific_task_id=TASK,owner_thread=OWNER,
           inputs_path=inputs_path.relative_to(ROOT).as_posix(),inputs_sha256=sha(inputs_path),
           alias='b1-student-'+Path(run_dir).name,remote_prefix='/content/b1_student_one',
           sdk_request=dict(variant='GPU',accelerator='T4',shape=0),max_new_assignments=1,replacement_attempts=0,
           source_sha256=dict(old['source_sha256']))
    for key,value in dict(run_dir=run_dir,private_dir=private_dir,access_path=access,sdk_credential_path=sdk_credential).items():
        p=Path(value).resolve();p.relative_to(ROOT);b[key]=str(p)
        if key in ('run_dir','private_dir') and p==Path(old[key]).resolve():raise ValueError('Fresh student paths required')
    if Path(b['run_dir']).exists():raise FileExistsError('Student run cannot replay')
    for key in ('sdk_snapshot_revision','sdk_snapshot_sha256','sdk_snapshot_expiry_epoch','sdk_snapshot_host_only','counter_semantics'):
        b.pop(key,None)
    files=[Path(__file__).with_name(n) for n in FILES]+[inputs_path,ROOT/inputs['contract_path'],ROOT/inputs['source_bundle_path']]
    files += [ROOT/item['path'] for item in inputs['immutable_sources'].values()]
    for p in files:b['source_sha256'][p.relative_to(ROOT).as_posix()]=sha(p)
    write(output,b);validate(output,require_access=False)
    return dict(binding=str(output),sha256=sha(output),sources=len(b['source_sha256']),actual_VM=0)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('parent-host','inputs-path','output','run-dir','private-dir','access','sdk-credential'):p.add_argument('--'+name,required=True)
    a=p.parse_args();print(json.dumps(bind(a.parent_host,a.inputs_path,a.output,a.run_dir,a.private_dir,a.access,a.sdk_credential)))
