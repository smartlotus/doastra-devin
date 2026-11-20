"""S snapshot-only preparation; original owner alone performs SDK account GET."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
import traceback

ROOT=Path(__file__).resolve().parents[3]
REPORT=ROOT/'reports/colab_maintenance_20261021/storage'


def sha(raw):return hashlib.sha256(raw).hexdigest()


def prepare(private, receipt):
    private=Path(private).resolve();private.relative_to((REPORT/'.private').resolve())
    receipt=Path(receipt).resolve();receipt.relative_to(REPORT)
    target=private/'authorized_user.json'
    if not private.is_dir() or receipt.exists() or target.exists():
        raise FileExistsError('New protected private directory and event receipt required')
    tls=ROOT/'scripts/colab_maintenance_20261021/storage/windows_tls_route_v1.py'
    factory=ROOT/'reports/smolvla_base250_20261023_lock_wait/transport_v3.py'
    if sha(tls.read_bytes())!='02fc8489f6ec540deef4f9974d144593eacd8c6c4114fa95aab0b176c6aa23d3':raise ValueError('Pinned TLS helper differs')
    if sha(factory.read_bytes())!='d4d763ba507c90f2ff078bd96b874a186955de07881e1d353b3512a5604b52e9':raise ValueError('Actual owner SDK factory differs')
    source=ROOT/'.runtime/colab_cli_20261020/private/token.json'
    original=source.read_bytes()
    if sha(original)!='b3f09a5e6fba9c933bb9eca0af98e6735165d43a43e118f8fc3004e1423bdedf':raise ValueError('Original SDK source identity differs')
    info=json.loads(original)
    cache_receipt=json.loads((REPORT/'B1_BATCH04_SDK_SNAPSHOT_141.json').read_bytes())
    cache=ROOT/cache_receipt['snapshot_path'];cached=cache.read_bytes()
    if sha(cached)!=cache_receipt['snapshot_sha256']:raise ValueError('Existing SDK cache identity differs')
    cached_info=json.loads(cached)
    keys=('client_id','client_secret','refresh_token','scopes','token_uri')
    if any(cached_info.get(k)!=info.get(k) for k in keys):raise ValueError('SDK grant identity differs')
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    creds=Credentials.from_authorized_user_info(cached_info)
    expiry=creds.expiry.replace(tzinfo=timezone.utc) if creds.expiry.tzinfo is None else creds.expiry
    minimum=2700
    result=dict(schema='doastra.storage.sdk_snapshot_only.v1',observed_epoch=time.time(),status='NOT_CONFIRMED',
        source_sha256=sha(original),source_file_written=False,SDK_refresh_POSTs=0,SDK_account_GETs=0,
        owner_factory_GET_pending=True,VM_calls=0,login_attempts=0,Drive_credentials_used=False,
        minimum_validity_seconds=minimum,cached_expiry_epoch=expiry.timestamp(),
        actual_factory_sha256=sha(factory.read_bytes()),producer_sha256=sha(Path(__file__).read_bytes()),
        host_only_never_VM_Git=True,TLS_or_proxy_settings_changed=False)
    session=None
    try:
        if not creds.valid or expiry.timestamp()-time.time()<minimum:
            result['stage']='NECESSARY_SDK_REFRESH_ONCE'
            creds=Credentials.from_authorized_user_info(info)
            spec=importlib.util.spec_from_file_location('s_snapshot_only_tls',tls)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            session=module.make_session(route_mode='AUTO_EXISTING')
            result.update(network_route=session.doastra_route,transport_timeouts=list(session.doastra_timeouts))
            request=Request(session=session)
            def once(*args,**kwargs):
                url=kwargs.get('url',args[0] if args else '')
                method=kwargs.get('method',args[1] if len(args)>1 else '')
                if url!='https://oauth2.googleapis.com/token' or method.upper()!='POST':raise ValueError('Exact SDK refresh endpoint only')
                if result['SDK_refresh_POSTs']:raise RuntimeError('Second SDK refresh POST refused')
                result['SDK_refresh_POSTs']+=1
                response=request(*args,**kwargs);result['SDK_refresh_HTTP_status']=response.status
                return response
            creds.refresh(once)
        snapshot=json.loads(creds.to_json())
        if any(snapshot.get(k)!=info.get(k) for k in keys):raise ValueError('Original SDK identity/refresh material changed')
        parsed=Credentials.from_authorized_user_info(snapshot)
        expiry=parsed.expiry.replace(tzinfo=timezone.utc) if parsed.expiry.tzinfo is None else parsed.expiry
        if not parsed.valid or expiry.timestamp()-time.time()<minimum:raise ValueError('Actual SDK validity insufficient')
        raw=(json.dumps(snapshot,indent=2)+'\n').encode()
        with target.open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        if target.read_bytes()!=raw or source.read_bytes()!=original:raise ValueError('Snapshot readback/original SDK identity differs')
        result.update(status='SDK_SNAPSHOT_PREPARED_OWNER_FACTORY_GET_PENDING',stage='COMPLETE',
            snapshot_path=target.relative_to(ROOT).as_posix(),snapshot_bytes=len(raw),snapshot_sha256=sha(raw),
            actual_expiry_UTC_Z=snapshot['expiry'],actual_expiry_epoch=expiry.timestamp(),
            full_readback=True,original_sdk_unchanged=True)
    except Exception as error:
        raw=traceback.format_exc().encode()
        with (private/'snapshot_error.txt').open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        result.update(error_type=type(error).__name__,private_error_sha256=sha(raw))
    finally:
        if session is not None:session.close()
    with receipt.open('x',encoding='utf8') as stream:json.dump(result,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    return result
