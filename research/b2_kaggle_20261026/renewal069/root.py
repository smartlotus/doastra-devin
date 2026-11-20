"""Resume a proven pre-POST staging failure; preserve original v2 identity."""
import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from research.b2_kaggle_20261026.renewal037 import adapter as old

def clean_payload(stage,destination,module,digest):
    stage=Path(stage);destination=Path(destination)
    names={p.name for p in stage.iterdir()}
    if not {'access.json','dataset-metadata.json'}<=names:raise ValueError('MISSING_ORIGINAL_PAYLOAD')
    for p in stage.iterdir():
        if p.name in ('access.json','dataset-metadata.json'):continue
        if not p.is_file() or not re.fullmatch(r'acl_[a-f0-9]{32}[.]txt',p.name) or p.stat().st_size>65536:
            raise ValueError('UNEXPLAINED_STAGING_MEMBER')
    destination.mkdir(exist_ok=False)  # inherits protected parent; no new ACL dump
    for name in ('access.json','dataset-metadata.json'):
        module.write_bytes(destination/name,(stage/name).read_bytes())
    module.validate_upload(destination,'private',digest)
    return destination

def continue_prepost(api):
    old.no_save();old.predecessor();old.source_proof()
    op=old.STATE;intent=old.read(op/'INTENT.json')
    if any((op/x).exists() for x in ('ATTEMPT.json','RETURNED.json','UNKNOWN.json','PREPOST_RECOVERY069.json')):
        raise FileExistsError('POST_OR_RECOVERY_ALREADY_CLAIMED')
    if intent['ref']!=old.ACCESS or intent['version']!=2 or intent['predecessor_version']!=1 or intent['expires_at_epoch']<time.time()+3000:
        raise ValueError('ORIGINAL_LIVE_V2_INTENT_REQUIRED')
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    if metadata(api,old.ACCESS)!=dict(private=True,version=1):raise ValueError('PREDECESSOR_CHANGED')
    module=old.producer()
    if old.sha(op/'staging/access.json')!=intent['sha256']:raise ValueError('CREDENTIAL_CHANGED')
    stage=clean_payload(op/'staging',op/'payload069',module,intent['sha256'])
    old.write(op/'PREPOST_RECOVERY069.json',dict(reason='Original protected_new left ACL diagnostic in strict upload directory; original failure preceded ATTEMPT/POST',original_intent_sha256=old.sha(op/'INTENT.json'),original_adapter_sha256=old.sha(Path(old.__file__)),source_version=1,access_version=2,automatic_retry=False))
    retry,attempts,temporary=api.with_retry,api.MAX_UPLOAD_RESUME_ATTEMPTS,tempfile.tempdir
    def once(func,*args,**kwargs):
        kwargs['max_retries']=1;return retry(func,*args,**kwargs)
    try:
        api.with_retry=once;api.MAX_UPLOAD_RESUME_ATTEMPTS=1;tempfile.tempdir=str(op/'temporary')
        old.write(op/'ATTEMPT.json',dict(ref=old.ACCESS,expected_version=2,automatic_replay=False,prepost_recovery='069'))
        with module.quiet():
            response=api.dataset_create_version(str(stage),version_notes='B2 pre-Save access renewal; unchanged eight-attempt science',quiet=True,convert_to_csv=False,delete_old_versions=False,dir_mode='skip')
        if response is None or getattr(response,'error',None):raise ValueError('VERSION_RESPONSE_NOT_CONFIRMED')
        old.write(op/'RETURNED.json',dict(status='VERSION_RETURNED_REQUIRES_FULL_READBACK'))
        return dict(status='VERSION_RETURNED_REQUIRES_FULL_READBACK',ref=old.ACCESS+'/2')
    except BaseException as e:
        old.write(op/'UNKNOWN.json',dict(status='UNKNOWN_NO_REPLAY',error_type=type(e).__name__));raise
    finally:
        api.with_retry=retry;api.MAX_UPLOAD_RESUME_ATTEMPTS=attempts;tempfile.tempdir=temporary

if __name__=='__main__':
    from research.kaggle_adapter_20261024.account import authenticated_api
    print(json.dumps(continue_prepost(authenticated_api())))
