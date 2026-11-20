"""S-maintained writer client and immutable credential publication for one CPU."""
from pathlib import Path
import json
import time
from .runtime.m2_common import read,write,sha,require,verify_message,short_credential


def serve(request,allocation,contract,local,sdk):
    from scripts.colab_maintenance_20261021.storage.mainline_access_v2 import export_mainline
    local=Path(local);verify_message(request,contract['contract_id'],allocation['endpoint'])
    require(request['kind'] in ('qualify','root','salvage','final'),'Unsupported access request')
    require(request['force_refresh']==(request['kind']=='qualify'),'Only T1 qualification forces refresh')
    if request['kind']=='root':require(request['root'] in [x['root'] for x in contract['collection_units']],'Unregistered root request')
    require(request['unit_seconds'] in (1,2400) and request['sync_seconds']==180 and len(request['pending'])<=1,'Access request bounds differ')
    request_id=request['request_id']
    require(request_id.replace('_','').isalnum() and len(request_id)<80,'Unsafe request ID')
    folder=local/'private/t1'/request_id;folder.mkdir(parents=True,exist_ok=False)
    result=dict(request_id=request_id,endpoint=allocation['endpoint'],refresh_forced=False,refresh_completed=False,selected=None)
    try:
        for attempt in range(3):
            audit=export_mainline(folder/('S_EXPORT_'+str(attempt)+'.json'),minimum=3500 if not request['pending'] else 300,
                                  force_refresh=request['force_refresh'])
            if audit['status']=='MAINLINE_ACCESS_V2_READY':break
            if audit.get('error_type')!='BlockingIOError' or audit['OAuth_refresh_POSTs']!=0 or attempt==2:
                raise RuntimeError('Existing S credential writer did not admit this event')
            time.sleep(5)  # Only retry a proven zero-POST lock rejection.
        require(not request['force_refresh'] or audit['OAuth_refresh_POSTs']==1,'Forced refresh was not actually performed')
        result.update(refresh_forced=request['force_refresh'],refresh_completed=(audit['OAuth_refresh_POSTs']==1))
        source=Path(audit['access_path']);data=source.read_bytes()
        import hashlib
        checksum=hashlib.sha256(data).hexdigest()
        require(checksum==audit['access_sha256'],'Canonical access changed before immutable snapshot')
        candidate=folder/'access.json';candidate.write_bytes(data)
        value=short_credential(candidate,checksum,time.time()+(2700 if not request['pending'] else 210))
        remote='/content/m2_access_'+checksum+'.json'
        known=local/'private/published_slots'/(checksum+'.json')
        if known.exists():
            previous=read(known);require(previous['endpoint']==allocation['endpoint'],'Credential slot belongs to another endpoint')
        else:
            sdk('upload',candidate,remote)
        readback=folder/'readback.json';sdk('download',remote,readback)
        require(sha(readback)==checksum,'Actual immutable VM slot readback differs')
        selected=dict(path=remote,sha256=checksum,expires_at_epoch=value['expires_at_epoch'])
        if not known.exists():write(known,dict(endpoint=allocation['endpoint'],**selected))
        result.update(status='T1_DECISION',refresh_forced=request['force_refresh'],
            refresh_completed=(audit['OAuth_refresh_POSTs']==1),selected=selected,
            decision=dict(start_new_work=not bool(request['pending']),sync_allowed=True),
            private_readback_sha256=checksum,S_audit_sha256=sha(folder/('S_EXPORT_'+str(attempt)+'.json')))
    except Exception as exc:
        result.update(status='T1_NOT_ADMITTED',error_type=type(exc).__name__,
                      decision=dict(start_new_work=False,sync_allowed=False))
    result['completed_epoch']=time.time();write(folder/'RESULT.json',result)
    return result
