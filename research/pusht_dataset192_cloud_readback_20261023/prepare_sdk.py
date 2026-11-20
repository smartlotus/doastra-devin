"""One explicit host-only SDK snapshot; original grant remains read-only."""
from pathlib import Path
from datetime import timezone
import hashlib
import json
import os
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]


def prepare(private, receipt):
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    from research.pusht_dataset192_cloud_readback_20261023 import host
    from research.pusht_dataset192_mainline_recovery_v7_20261023.route import FrozenRoute
    private, receipt = Path(private).resolve(), Path(receipt).resolve()
    private.relative_to(ROOT/'reports/pusht_dataset192_cloud_readback_20261023/.private')
    receipt.relative_to(ROOT/'reports/pusht_dataset192_cloud_readback_20261023')
    private.mkdir(parents=True, exist_ok=False); protect(private)
    source = ROOT/'.runtime/colab_cli_20261020/private/token.json'
    original = source.read_bytes(); info = json.loads(original)
    if info.get('token_uri') != 'https://oauth2.googleapis.com/token': raise ValueError('Original SDK provider required')
    keys = ('client_id', 'client_secret', 'refresh_token', 'scopes', 'token_uri')
    route = FrozenRoute(host.base.transport, lambda *args, **kwargs: None)
    result = dict(status='NOT_CONFIRMED', source_sha256=hashlib.sha256(original).hexdigest(),
        SDK_refresh_POSTs=0, SDK_account_GETs=0, cold_refresh_attempts=0, VM_calls=0,
        source_written=False, host_only=True, login_attempts=0, scopes_changed=False, route=route.receipt())
    session = None
    try:
        credentials = Credentials.from_authorized_user_info(info)
        expiry = credentials.expiry.replace(tzinfo=timezone.utc) if credentials.expiry.tzinfo is None else credentials.expiry
        if not credentials.valid or expiry.timestamp() <= time.time()+2700:
            session = route.session(); request = Request(session=session)
            def once(*args, **kwargs):
                route.check()
                url = kwargs.get('url', args[0] if args else '')
                method = kwargs.get('method', args[1] if len(args)>1 else '')
                if url != 'https://oauth2.googleapis.com/token' or method.upper() != 'POST' or result['SDK_refresh_POSTs']:
                    raise ValueError('Only one explicit SDK refresh request allowed')
                result['SDK_refresh_POSTs'] += 1
                response = request(*args, **kwargs); result['SDK_refresh_HTTP_status'] = response.status
                return response
            credentials.refresh(once)
        snapshot = json.loads(credentials.to_json())
        if any(snapshot.get(k) != info.get(k) for k in keys): raise ValueError('Original SDK identity/scopes changed')
        parsed = Credentials.from_authorized_user_info(snapshot)
        expiry = parsed.expiry.replace(tzinfo=timezone.utc) if parsed.expiry.tzinfo is None else parsed.expiry
        if not parsed.valid or expiry.timestamp() <= time.time()+2700: raise ValueError('SDK validity insufficient')
        target = private/'authorized_user.json'
        raw = (json.dumps(snapshot, indent=2)+'\n').encode()
        with target.open('xb') as stream: stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        protect(private, verify=True)
        if target.read_bytes() != raw or source.read_bytes() != original: raise ValueError('SDK source/snapshot readback differs')
        client = host.base.transport.account(target, allow_post=False)
        auth = client.session.session; previous = auth._auth_request
        class RefuseRefresh:
            session = previous.session
            def __call__(self, *args, **kwargs):
                result['cold_refresh_attempts'] += 1
                raise RuntimeError('No implicit refresh during account verification')
        auth._auth_request = RefuseRefresh()
        inventory = client.list_assignments(); result['SDK_account_GETs'] += 1
        if result['cold_refresh_attempts']: raise ValueError('Unexpected SDK cold refresh')
        result.update(status='HOST_ONLY_SDK_CURRENT_FACTORY_GET_PASS', snapshot_path=str(target),
            snapshot_bytes=len(raw), snapshot_sha256=hashlib.sha256(raw).hexdigest(),
            actual_expiry_epoch=expiry.timestamp(), actual_expiry_UTC_Z=snapshot['expiry'],
            assignment_count=len(inventory), original_source_unchanged=True)
    except Exception as exc:
        trace = traceback.format_exc().encode()
        with (private/'failure.txt').open('xb') as stream: stream.write(trace)
        result.update(error_type=type(exc).__name__, private_error_sha256=hashlib.sha256(trace).hexdigest())
    finally:
        if session is not None: session.close()
    result['completed_epoch'] = time.time()
    with receipt.open('x', encoding='utf8') as stream: json.dump(result, stream, indent=2); stream.write('\n')
    return result
