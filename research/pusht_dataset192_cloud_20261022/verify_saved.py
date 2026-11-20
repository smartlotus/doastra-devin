"""Read-only recovery of an already saved dataset after exact CPU release."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.pusht_dataset192_cloud_20261022.host import validate,accept
from binding import read,write,load_module
import transport

def verify(binding,access):
    b,inputs,_=validate(binding,require_access=False);run=Path(b['run_dir'])
    released=read(run/'RELEASE_BEFORE_FULL_READBACK.json');owned=read(run/'BINDING.json');final=read(run/'REMOTE_FINAL.json')
    if released['status']!='RELEASE_CONFIRMED' or any(final[k]!=owned[k] or released[k]!=owned[k] for k in ('endpoint','notebook_uuid')):
        raise ValueError('Original exact release and final identity required')
    receipt=accept(final,inputs)
    driver=load_module(ROOT/b['drive_adapter']['path'],'data192_recovery_readonly')
    api=driver.create(ROOT/b['drive_transport_path'],b['original_drive_transport_sha256'],access,session=transport.plain_session())
    ref=final['artifact'];count=api.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'])
    if count!=ref['bytes']:raise ValueError('Saved data full SHA/length readback differs')
    result=dict(status='DATA192_SAVED_OBJECT_READBACK_RECOVERED_NO_VM',artifact=ref,admission=receipt,original_run_preserved=True,VM_calls=0)
    path=run/('INDEPENDENT_RECOVERY_'+str(time.time_ns())+'.json');write(path,result);return dict(result,receipt=str(path))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--access',required=True);a=p.parse_args();print(json.dumps(verify(a.binding,a.access)))
