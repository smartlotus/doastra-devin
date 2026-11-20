"""S-owned, one-host-only SDK credential snapshot from an existing grant.

Not Drive ShortAuth. Existing SDK source stays unchanged. No login, VM, source
scope/TLS/proxy change. Full authorized-user snapshot is private HOST ONLY and
must never enter a VM, Git, source bundle or public receipt.
"""
import argparse
import importlib.util
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[3]
REPORT=ROOT/'reports/colab_maintenance_20261021/storage'
E=ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'


def sha(data):return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--private',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True)
    a=p.parse_args();source=a.source.resolve();private=a.private.resolve()
    allowed={ROOT/'.runtime/colab_cli_20261020/private/token.json',
             ROOT/'.runtime/b1_min_train_observe_v3_20261022/compute_private/token.json'}
    if source not in {x.resolve() for x in allowed}:raise ValueError('Exact existing authorized SDK source required, never Drive master')
    private.relative_to((REPORT/'.private').resolve())
    if not private.is_dir() or a.receipt.exists() or (private/'authorized_user.json').exists():
        raise ValueError('New verified private snapshot directory and receipt required')
    factory=ROOT/'reports/smolvla_base250_20261023_observe_fix/transport_v3.py'
    if sha(factory.read_bytes())!='d4d763ba507c90f2ff078bd96b874a186955de07881e1d353b3512a5604b52e9':raise ValueError('Pinned Smol observe-fix DIRECT factory differs')
    tls=ROOT/'scripts/colab_maintenance_20261021/storage/windows_tls_route_v1.py'
    if sha(tls.read_bytes())!='02fc8489f6ec540deef4f9974d144593eacd8c6c4114fa95aab0b176c6aa23d3':raise ValueError('Pinned TLS transport differs')
    original=source.read_bytes();info=json.loads(original)
    if info.get('token_uri')!='https://oauth2.googleapis.com/token':raise ValueError('Existing SDK provider identity differs')
    result=dict(schema='doastra.colab.sdk_host_snapshot_receipt.v1',
        observed_at_utc=datetime.now(timezone.utc).isoformat(),status='NOT_CONFIRMED',
        source_path=source.relative_to(ROOT).as_posix(),source_sha256=sha(original),
        purpose='COLAB_SDK_ACCOUNT_HOST_ONLY_NOT_DRIVE',minimum_validity_seconds=2700,login_attempts=0,VM_calls=0,
        source_file_written=False,refresh_POST_attempts=0,SDK_scopes_changed=False,
        TLS_proxy_settings_changed=False,snapshot_to_VM_or_Git=False)
    client=None;probe=None
    try:
        # Same frozen E factory; resolve Windows dependencies before SDK imports.
        import requests,pydantic,filelock
        from google.oauth2.credentials import Credentials
        from google.auth.transport.requests import AuthorizedSession,Request
        sys.path.insert(0,str(ROOT));sys.path.insert(0,str(E))
        spec=importlib.util.spec_from_file_location('s_smol_observe_fix_factory',factory)
        direct=importlib.util.module_from_spec(spec);spec.loader.exec_module(direct)
        account=direct.account
        from send_diagnostics_v3 import install_send
        client=account(source,allow_post=False)
        auth=client.session.session
        from scripts.colab_maintenance_20261021.storage.windows_tls_route_v1 import make_session
        request=Request(session=make_session(route_mode='DIRECT'))
        result['DIRECT_factory_sha256']=sha(factory.read_bytes())
        result['TLS_helper_sha256']=sha(tls.read_bytes())
        result['network_route']='DIRECT_WHEN_NO_SYSTEM_PROXY'
        result['OAuth_transport_timeouts']=[10,20]
        install_send(request.session,private/'oauth_refresh_send_diagnostics')
        install_send(auth,private/'account_send_diagnostics')
        class ObservedRefresh:
            session=request.session
            def __call__(self,*args,**kwargs):
                url=kwargs.get('url',args[0] if args else '')
                method=kwargs.get('method',args[1] if len(args)>1 else 'GET')
                if url!='https://oauth2.googleapis.com/token' or method.upper()!='POST':raise ValueError('Only original SDK refresh endpoint permitted')
                if result['refresh_POST_attempts']>=1:
                    raise RuntimeError('SECOND_SDK_REFRESH_POST_REFUSED')
                result['refresh_POST_attempts']+=1
                response=request(*args,**kwargs)
                result['refresh_HTTP_status']=response.status
                try:
                    data=json.loads(response.data)
                    if data.get('error') in {'invalid_grant','invalid_client','invalid_scope','access_denied','temporarily_unavailable'}:
                        result['OAuth_error_enum']=data['error']
                except (TypeError,ValueError):pass
                return response
        auth._auth_request=ObservedRefresh()
        result['stage']='EXISTING_FACTORY_READONLY_ACCOUNT_GET'
        inventory=client.list_assignments();usage=client.get_consumption_user_info()
        creds=auth.credentials
        snapshot=json.loads(creds.to_json())
        if not snapshot.get('token') or not snapshot.get('expiry'):
            raise ValueError('Nonempty actual SDK access and original UTC-Z expiry required')
        if any(snapshot.get(k)!=info.get(k) for k in ('client_id','client_secret','scopes','token_uri')):
            raise ValueError('Original SDK authorization identity/scope differs')
        # No silent loss/propagation of rotated refresh material in this task.
        if snapshot.get('refresh_token')!=info.get('refresh_token'):
            raise ValueError('SDK_REFRESH_MATERIAL_ROTATED_ORIGINAL_OWNER_REVIEW_REQUIRED')
        parsed=Credentials.from_authorized_user_info(snapshot)
        expiry=parsed.expiry
        if expiry.tzinfo is None:expiry=expiry.replace(tzinfo=timezone.utc)
        now=datetime.now(timezone.utc)
        if not parsed.valid or expiry.timestamp()-now.timestamp()<=2700:
            raise ValueError('Actual SDK margin insufficient; no fake extension')
        target=private/'authorized_user.json'
        with target.open('x',encoding='utf8') as stream:
            json.dump(snapshot,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        if json.loads(target.read_bytes())!=snapshot:raise ValueError('SDK host snapshot full readback differs')
        result.update(stage='CURRENT_FACTORY_SNAPSHOT_INITIAL_REQUEST_PROOF',
            snapshot_path=target.relative_to(ROOT).as_posix(),snapshot_bytes=target.stat().st_size,
            snapshot_sha256=sha(target.read_bytes()),actual_expiry_UTC_Z=snapshot['expiry'],
            actual_expiry_epoch=expiry.timestamp(),margin_seconds=expiry.timestamp()-now.timestamp(),
            host_only_authorized_user_shape=True,contains_refresh_and_client_fields_host_only=True)
        probe=account(target,allow_post=False);probe_auth=probe.session.session;probe_request=probe_auth._auth_request
        install_send(probe_request.session,private/'snapshot_oauth_refresh_send_diagnostics')
        install_send(probe_auth,private/'snapshot_account_send_diagnostics')
        result['snapshot_cold_refresh_attempts']=0
        class NoColdRefresh:
            session=probe_request.session
            def __call__(self,*args,**kwargs):
                result['snapshot_cold_refresh_attempts']+=1
                raise RuntimeError('SNAPSHOT_UNEXPECTED_COLD_REFRESH_NO_EXTRA_OAUTH')
        probe_auth._auth_request=NoColdRefresh()
        def denied(*args,**kwargs):raise RuntimeError('Offline before_request unexpectedly refreshed')
        headers={};probe_auth.credentials.before_request(denied,'GET','https://colab.research.google.com/tun/m/assignments',headers)
        if 'authorization' not in {k.lower() for k in headers}:raise ValueError('SDK before_request produced no auth header')
        probe.list_assignments()
        if result['snapshot_cold_refresh_attempts']!=0:raise ValueError('Cold refresh not avoided')
        if source.read_bytes()!=original:raise ValueError('Original SDK source changed during preparation; no attribution assumed')
        result.update(status='ACTUAL_SDK_HOST_SNAPSHOT_READY_INITIAL_COLD_REFRESH_ZERO',stage='COMPLETE',
            producer_inventory_count=len(inventory),producer_paid_balance=float(usage.paid_compute_units_balance),
            actual_producer_account_GETs=2,actual_snapshot_account_GETs=1,
            offline_before_request_no_refresh=True,source_file_unchanged=True,
            completed_at_utc=datetime.now(timezone.utc).isoformat(),
            not_claimed='No network root-cause fix, no Contents/WSS/future-expiry guarantee and no new B1 scope launch')
    except Exception as error:
        raw=traceback.format_exc().encode()
        with (private/'snapshot_error.txt').open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        result.update(error_type=type(error).__name__,private_error_sha256=sha(raw),private_error_bytes=len(raw))
    finally:
        for value in (client,probe):
            if value is not None:
                try:value.session.close()
                except Exception:pass
    with a.receipt.open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    print(json.dumps(result))
    return 0 if result['status']=='ACTUAL_SDK_HOST_SNAPSHOT_READY_INITIAL_COLD_REFRESH_ZERO' else 1


if __name__=='__main__':raise SystemExit(main())
