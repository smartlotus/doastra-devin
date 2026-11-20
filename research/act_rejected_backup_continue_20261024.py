"""One explicit continuation of a rejected failure-backup session, same ID.

Not applicable to the original training checkpoint's transport-unknown write.
Original journals and failed receipts are immutable. A new ambiguous POST stops.
"""
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]
STORAGE=ROOT/'scripts/colab_maintenance_20261021/storage'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(STORAGE))


def validate_rejection(journal, failure, request):
    if (failure.get('provider_http_error')!='PROVIDER_HTTP_403'
            or failure.get('case_id')!='ACT-FAILED2750-EVIDENCE-PRESERVATION-20261024'
            or journal.get('status')!='SESSION_REQUESTED'
            or journal.get('offset')!=0 or journal.get('upload_url')
            or journal.get('file_id')!='1oZZAEkhI1DJ8lHFUOMdTzRO7mmcdpcK2'):
        raise ValueError('Only this explicit rejected failure-backup initialization is eligible')
    expected=dict(line=request['line'],generation=request['generation'],
                  bytes=request['asset']['bytes'],sha256=request['asset']['sha256'])
    if any(journal.get(k)!=v for k,v in expected.items()):raise ValueError('Original asset differs')
    if failure.get('generation')!=journal['generation']:raise ValueError('Rejection generation differs')


def open_once(api, tr, state, private, save):
    response=api.request('GET',tr.API+'files/'+state['file_id'],expected=(200,404),params={'fields':tr.FIELDS})
    code=response.status_code;response.close()
    if code!=404:raise ValueError('Original ID now exists; GET-only reconciliation required')
    # Exclusive durable intent precedes the single additional session request.
    intent=Path(private)/'REJECTED_SESSION_CONTINUATION_INTENT.json'
    with intent.open('x',encoding='utf8') as stream:
        json.dump(dict(file_id=state['file_id'],generation=state['generation'],
                       reason='Explicit prior HTTP403; capacity restored; original ID GET404',
                       maximum_POSTs=1,epoch=time.time()),stream)
        stream.flush();__import__('os').fsync(stream.fileno())
    response=api.request('POST','https://www.googleapis.com/upload/drive/v3/files',expected=(200,201),
        params={'uploadType':'resumable','fields':tr.FIELDS},
        headers={'X-Upload-Content-Length':str(state['bytes']),'X-Upload-Content-Type':'application/octet-stream'},
        json={'id':state['file_id'],'name':state['generation']+'-'+state['sha256'],
              'parents':[state['parent']], 'appProperties':{'doastra_line':state['line'],'sha256':state['sha256']}})
    location=response.headers.get('Location');response.close()
    u=urlsplit(location or '')
    if (u.scheme!='https' or u.hostname!='www.googleapis.com' or u.username or u.password
            or u.fragment or not u.path.startswith('/upload/drive/')):
        raise ValueError('Session location unconfirmed; no second POST')
    revised=dict(state,upload_url=location,status='SESSION_OPEN')
    target=Path(private)/'uploads'/(state['line']+'-'+state['generation']+'.json')
    target.parent.mkdir(exist_ok=True)
    save(target,revised)


def main():
    from publish_assets import prepare,load_json,sha
    from publish_assets_windows_v2 import native_lock,native_save
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    from windows_tls_route_v1 import make_session
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    report=ROOT/'reports/pusht_vm_loss_recovery_20261024'
    request_path=report/'FAILED2750_BACKUP_REQUEST_001.json'
    failure_path=report/'FAILED2750_BACKUP_PROVIDER_001.json'
    request=load_json(request_path);failure=load_json(failure_path)
    old=ROOT/'reports/colab_maintenance_20261021/storage/.private/act_failed2750_evidence001/uploads'/('mainline-'+request['generation']+'.json')
    original=old.read_bytes();state=json.loads(original)
    if (sha(old)!='c4e3ee5d456b5800b3275fc27cad52e3f2429f2ea7b260b502a57051dbdd2375'
            or sha(failure_path)!='544dd3cb3f17b3fe426dd3c77a85459f4b1de5474f7866646cd8bdf8d2bc946a'):
        raise ValueError('Exact rejected attempt evidence changed')
    traces=[p for p in old.parent.parent.glob('publication_error_*.txt') if sha(p)==failure['private_error_sha256']]
    if len(traces)!=1 or 'line 292, in put' not in traces[0].read_text():
        raise ValueError('Exact rejected initialization POST evidence missing')
    validate_rejection(state,failure,request)
    if failure['request_sha256']!=sha(request_path):raise ValueError('Failed request identity differs')
    tr,namespace,source=prepare(request)
    if state['parent']!=namespace['parent_id']:raise ValueError('Original namespace differs')
    private=ROOT/'reports/colab_maintenance_20261021/storage/.private/act_failed2750_rejected_continuation001'
    private.mkdir(exist_ok=False);protect(private)
    tr.lock=native_lock;tr.save=native_save
    session=make_session(route_mode='DIRECT',read_seconds=30)
    result=dict(status='NOT_CONFIRMED',original_file_id=state['file_id'],new_file_ids=0,
                original_journal_sha256=sha(old),request_sha256=sha(request_path),
                original_training_publication_unchanged=True,scientific_completion=False)
    try:
        creds=Credentials.from_authorized_user_info(load_json(ROOT/'.runtime/drive_transport_20261021/private/token.json'))
        if not creds.valid:creds.refresh(Request(session=session))
        class Auth:
            def bearer(self):
                if not creds.valid:raise RuntimeError('Actual token expired; no mid-write refresh')
                return creds.token,None
        api=tr.DriveAPI(Auth(),session=session)
        r=api.request('GET',tr.API+'about',params={'fields':'storageQuota'})
        quota=r.json()['storageQuota'];r.close()
        if int(quota['limit'])-int(quota['usage'])<state['bytes']:raise ValueError('Capacity still insufficient')
        store=tr.Store(api,private=private);store.bind_namespace(namespace,request['line'])
        # Lock the old generation; Store locks its distinct continuation journal.
        with native_lock(old.with_suffix('.lock')):
            if old.read_bytes()!=original:raise ValueError('Original journal changed')
            open_once(api,tr,state,private,native_save)
            receipt=store.put(source,request['line'],request['generation'],state['sha256'],state['bytes'])
        if receipt['file_id']!=state['file_id']:raise ValueError('Original stable ID changed')
        assert old.read_bytes()==original
        result.update(status='ORIGINAL_FAILURE_BACKUP_ID_FULL_SHA_COMMITTED',provider_receipt=receipt)
    except Exception as exc:
        result.update(error_type=type(exc).__name__,action='GET_ONLY_ORIGINAL_ID_NO_AUTOMATIC_REPLAY')
        sys.path.insert(0,str(ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'))
        from scripts.colab_maintenance_20261021.execution.b1_windows_v2.send_diagnostics_v3 import protected_error
        protected_error(private,'REJECTED_SESSION_CONTINUATION',exc)
    finally:
        session.close()
        native_save(report/'FAILED2750_REJECTED_CONTINUATION_001.json',result)
    print(json.dumps(result))
    return 0 if result['status']=='ORIGINAL_FAILURE_BACKUP_ID_FULL_SHA_COMMITTED' else 1


if __name__=='__main__':raise SystemExit(main())
