"""B1 host-only SDK snapshot and refresh evidence; no added network retries."""
import argparse,json,time
from pathlib import Path
from datetime import timezone
from binding import ROOT,read,write,sha
from b1_instrumented_v3 import Plan as Parent
from oauth_evidence_v4 import OAuthEvidenceLiveV4

FILES=('b1_sdk_snapshot_v5.py','b1_sdk_snapshot_entry_v5.py','b1_sdk_snapshot_launch_v5.py','oauth_evidence_v4.py')

class Plan(Parent):
    live_factory=OAuthEvidenceLiveV4
    def validate(self,path,ticket_path=None,root=ROOT,require_access=True):
        result=super().validate(path,ticket_path,root,require_access);b=result[0]
        if b.get('sdk_snapshot_revision')!='B1_HOST_ONLY_SDK_SNAPSHOT_V5':raise ValueError('Explicit host snapshot successor required')
        for name in FILES:
            p=Path(__file__).with_name(name)
            if b['source_sha256'].get(p.relative_to(ROOT).as_posix())!=sha(p):raise ValueError('Snapshot entry source closure incomplete')
        source=Path(b['sdk_credential_path'])
        if source==Path(b['access_path']) or source.relative_to(ROOT).as_posix() in b['source_sha256']:
            raise ValueError('Host SDK secret must be separate from Drive and source package')
        if sha(source)!=b['sdk_snapshot_sha256']:raise ValueError('Immutable SDK snapshot differs')
        if require_access:
            from google.oauth2.credentials import Credentials
            value=read(source)
            if not value.get('token') or not value.get('expiry'):raise ValueError('Actual cached SDK token and expiry required')
            credentials=Credentials.from_authorized_user_info(value)
            expiry=credentials.expiry.replace(tzinfo=timezone.utc).timestamp()
            if expiry!=b['sdk_snapshot_expiry_epoch'] or not credentials.valid or expiry<=time.time()+525:
                raise ValueError('Actual SDK expiry must cover225s refresh threshold plus300s guard reserve')
        return result

def bind(parent,output,run_dir,private_dir,access,receipt):
    Parent().validate(parent,require_access=False);old=read(parent);proof=read(receipt)
    if proof.get('purpose')!='COLAB_SDK_ACCOUNT_HOST_ONLY_NOT_DRIVE' or proof.get('snapshot_to_VM_or_Git') is not False:
        raise ValueError('S host-only SDK receipt required')
    sdk=(ROOT/proof['snapshot_path']).resolve();sdk.relative_to(ROOT)
    if sha(sdk)!=proof['snapshot_sha256']:raise ValueError('S snapshot bytes differ')
    paths={k:str(Path(v).resolve()) for k,v in dict(run_dir=run_dir,private_dir=private_dir,access_path=access).items()}
    for key,value in paths.items():
        Path(value).relative_to(ROOT)
        if key!='access_path' and Path(value)==Path(old[key]).resolve():raise ValueError('Fresh successor paths required')
    if Path(paths['run_dir']).exists():raise FileExistsError('Existing attempt must remain closed')
    b=dict(old,**paths,alias='b1-sdk-'+Path(run_dir).name,sdk_snapshot_revision='B1_HOST_ONLY_SDK_SNAPSHOT_V5',
           sdk_credential_path=str(sdk),sdk_snapshot_sha256=proof['snapshot_sha256'],sdk_snapshot_expiry_epoch=proof['actual_expiry_epoch'],
           sdk_snapshot_host_only=True,supersedes_host_binding_sha256=sha(parent),source_sha256=dict(old['source_sha256']))
    for name in FILES:
        p=Path(__file__).with_name(name);b['source_sha256'][p.relative_to(ROOT).as_posix()]=sha(p)
    write(output,b);Plan().validate(output,require_access=False)
    return dict(binding=str(output),sha256=sha(output),source_members=len(b['source_sha256']),actual_VM=0)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('parent','output','run-dir','private-dir','access','receipt'):p.add_argument('--'+name,required=True)
    a=p.parse_args();print(json.dumps(bind(a.parent,a.output,a.run_dir,a.private_dir,a.access,a.receipt)))
