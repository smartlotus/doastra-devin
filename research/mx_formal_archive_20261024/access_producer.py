"""Versioned S MX01-only access writer; no service, login, VM or publication.

Explicit force_refresh guarantees one refresh request even with valid cache.
Existing canonical master/target and exclusive auth.lock are unchanged. A caller
must already own an authorized local MX01 scope; this API grants no run.
"""
from contextlib import contextmanager
import ctypes
from datetime import datetime,timezone
import hashlib
import importlib.util
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import time
import traceback
from urllib.parse import urlsplit
import uuid

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/colab_maintenance_20261021/storage'
SCOPES={'https://www.googleapis.com/auth/drive.readonly','https://www.googleapis.com/auth/drive.file'}
MASTER_REL='.runtime/drive_transport_20261021/private/token.json'
TARGET_REL='.runtime/drive_transport_20261021/private/short/access-mx01.json'
OAUTH='https://oauth2.googleapis.com/token'
ENV_ID='1iR13YCRiZvHKdyEZzdFmTC0pwkWOGKHI'
OWNER_THREAD='01a1697a-601b-7c50-bc59-0cda4d940adf'
NAMESPACE_REL='webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/qualification/model_namespaces_v2/namespace-mx01.json'
NAMESPACE_SHA='3de1de9909cca643edeca465fa02e1981ee270b43da488d0cbac7ec50fec9c53'


def digest(data):return hashlib.sha256(data).hexdigest()

TRANSPORT_REL='scripts/colab_maintenance_20261021/storage/windows_tls_route_v1.py'
TRANSPORT_SHA='02fc8489f6ec540deef4f9974d144593eacd8c6c4114fa95aab0b176c6aa23d3'
READER_REL='webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/drive_transport_models_v2.py'
READER_SHA='442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1'

def transport_preflight():
    if digest((ROOT/TRANSPORT_REL).read_bytes())!=TRANSPORT_SHA:
        raise ValueError('Exact TLS route helper differs; no grant read')

def reader_preflight():
    path=ROOT/READER_REL
    if not path.is_file() or digest(path.read_bytes())!=READER_SHA:
        raise ValueError('Exact Drive reader unavailable; no grant read')
    return path

def production_session(route_mode):
    spec=importlib.util.spec_from_file_location('s_mx_pinned_tls',ROOT/TRANSPORT_REL)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.make_session(route_mode=route_mode)



def save(path,value):
    path=Path(path);tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.pending')
    with tmp.open('x',encoding='utf8') as f:
        json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def save_audit(path,value):
    """Publish a complete immutable audit without replacing an earlier event."""
    path=Path(path);tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.pending')
    try:
        with tmp.open('x',encoding='utf8') as f:
            json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
    finally:tmp.unlink(missing_ok=True)


@contextmanager
def master_lock(path):
    k=ctypes.WinDLL('kernel32',use_last_error=True);create=k.CreateFileW
    create.argtypes=[ctypes.c_wchar_p,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_void_p,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_void_p]
    create.restype=ctypes.c_void_p
    h=create(str(path),0x80000000|0x40000000,0,None,3,0x80,None)
    if h==ctypes.c_void_p(-1).value:raise BlockingIOError('EXISTING_SHARED_AUTH_LOCK_BUSY_NO_POST')
    try:yield
    finally:k.CloseHandle.argtypes=[ctypes.c_void_p];k.CloseHandle(h)


def validate_registration(registration,*,require_bound=True):
    """Check the frozen caller declaration, not scientific data admissibility.

    UNBOUND declarations can be prepared offline. The exporter refuses them
    before reading any grant. No registry file or background writer is created.
    """
    transport_preflight()
    r=registration
    if not isinstance(r,dict):raise ValueError('Explicit MX registration required')
    if not (ROOT/NAMESPACE_REL).is_file() or digest((ROOT/NAMESPACE_REL).read_bytes())!=NAMESPACE_SHA:
        raise ValueError('Frozen MX namespace source bytes changed')
    expected=dict(line='mx01',owner_thread=OWNER_THREAD,namespace_parent_id=ENV_ID,
                  namespace_manifest_sha256=NAMESPACE_SHA,
                  producer_sha256=digest(Path(__file__).read_bytes()))
    if any(r.get(k)!=v for k,v in expected.items()):raise ValueError('MX producer/namespace/owner identity differs')
    scope=r.get('scope_id')
    if not isinstance(scope,str) or not re.fullmatch('[A-Za-z0-9_-]{1,128}',scope):
        raise ValueError('Frozen MX scope ID required')
    active=r.get('owner_private_active_path')
    if not isinstance(active,str) or '\\' in active or ':' in active:
        raise ValueError('Project-relative owner-private active path required')
    parts=Path(active).parts
    if (len(parts)<4 or parts[0]!='.runtime' or not parts[1].lower().startswith('mx')
            or '..' in parts or not any(x.startswith('private') for x in parts)
            or active==TARGET_REL):
        raise ValueError('MX owner active path cannot be the shared canonical')
    state=r.get('binding_state')
    if state not in {'UNBOUND','BOUND'}:raise ValueError('Explicit binding state required')
    missing=[]
    for key in ('execution_contract_sha256','data_manifest_sha256','model_manifest_sha256'):
        value=r.get(key)
        if not isinstance(value,str) or not re.fullmatch('[a-f0-9]{64}',value):missing.append(key)
    ready=state=='BOUND' and not missing
    if require_bound and not ready:raise ValueError('MX_FORMAL_INPUTS_UNBOUND_NO_GRANT_READ')
    return dict(ready=ready,binding_state=state,missing=missing,scope_id=scope,
                producer_sha256=expected['producer_sha256'],namespace_parent_id=ENV_ID,
                scientific_admissibility_checked=False)


def export_mx01(audit_path,*,registration,boundary,request_id,event_kind,minimum,
                 force_refresh=False,cached_only=False,
                    route_mode='AUTO_EXISTING',_fixture_root=None,_fixture_session=None):
    """Return safe receipt and canonical access path, never credential contents.

    The MX01 owner registers request_id, event_kind and this immutable audit path
    in its frozen scope before invocation. This producer grants no run.
    Private test seams require a new S-private fake-credential fixture root and
    cannot be used with the real master. No external refresh in those tests.
    """
    if os.name!='nt':raise ValueError('Existing native Windows runtime required')
    declaration=validate_registration(registration)
    source=reader_preflight()
    if (not isinstance(boundary,dict) or boundary.get('unit_open') is not False
            or type(boundary.get('pending_objects')) is not int or boundary['pending_objects']!=0
            or boundary.get('scientific_write_inflight') is not False):
        raise ValueError('MX_CLOSED_BOUNDARY_REQUIRED_NO_GRANT_READ')
    if (not isinstance(boundary.get('unit_id'),str) or not boundary['unit_id']
            or not isinstance(boundary.get('previous_slot_sha256'),str)
            or not re.fullmatch('[a-f0-9]{64}',boundary['previous_slot_sha256'])):
        raise ValueError('Exact closed unit and previous active SHA required')
    if type(force_refresh) is not bool or type(cached_only) is not bool:
        raise ValueError('Explicit boolean refresh/cache modes required')
    if not isinstance(request_id,str) or not re.fullmatch('[A-Za-z0-9_-]{1,64}',request_id):
        raise ValueError('Registered MX01 request ID required')
    if event_kind not in {'initial','qualify','checkpoint','episode','save'}:
        raise ValueError('Explicit MX01 event kind required')
    if force_refresh and event_kind!='qualify':
        raise ValueError('Forced refresh reserved for registered MX01 qualification events')
    if force_refresh and cached_only:raise ValueError('FORCE_AND_CACHE_ONLY_CONFLICT')
    if type(minimum) not in (int,float) or not math.isfinite(minimum):
        raise ValueError('Finite actual validity required')
    if not 120<=minimum<=3500:raise ValueError('Explicit actual validity120..3500 required')
    fixture=_fixture_root is not None
    root=ROOT if not fixture else Path(_fixture_root).resolve()
    if fixture:
        root.relative_to((REPORT/'.private').resolve())
        if not root.name.startswith('mx01_v2_http_fixture_') or _fixture_session is None:
            raise ValueError('Exact private fake HTTP fixture required')
    elif _fixture_session is not None:raise ValueError('No injected session with real credentials')
    audit_path=Path(audit_path).resolve();audit_path.relative_to(root.resolve())
    master=root/MASTER_REL;target=root/TARGET_REL;lock=master.with_name('auth.lock')
    if not master.is_file() or not target.parent.is_dir():raise ValueError('Existing verified private master/target required')
    intent=audit_path.with_name(audit_path.name+'.intent')
    if audit_path.exists() or intent.exists():
        raise FileExistsError('Existing audit/intent event; reconcile instead of repeating force')
    audit=dict(schema='doastra.storage.mx01_access_v1.v1',observed_at_utc=datetime.now(timezone.utc).isoformat(),
        producer_revision='mx01_access_v2_namespace_direct_tls10',target=TARGET_REL,force_refresh_requested=force_refresh,cached_only=cached_only,
        request_id=request_id,event_kind=event_kind,minimum_validity_seconds=minimum,
        scope_id=declaration['scope_id'],registration_sha256=digest(json.dumps(registration,sort_keys=True).encode()),
        boundary_sha256=digest(json.dumps(boundary,sort_keys=True).encode()),
        fixture_HTTP_boundary=fixture,OAuth_refresh_POSTs=0,login_attempts=0,VM_calls=0,
        master_written=False,local_access_full_readback=False,
        VM_slot_readback=False,worker_selected_slot=False,VM_provider_probe=False,controller_CONFIRM=False,
        global_settings_changed=False,stage='READ_EXISTING_MASTER',status='NOT_CONFIRMED')
    session=None
    try:
        with master_lock(lock):
            # Crash/timeout after a force POST cannot silently repeat the same event.
            with intent.open('x',encoding='utf8') as f:
                json.dump(dict(request_id=request_id,event_kind=event_kind,force_refresh=force_refresh,
                               target=TARGET_REL,started_epoch=time.time()),f)
                f.flush();os.fsync(f.fileno())
            before=master.read_bytes();info=json.loads(before)
            if set(info.get('scopes',[]))!=SCOPES or info.get('token_uri')!=OAUTH:
                raise ValueError('Original master scope/provider mismatch')
            if fixture and any(info.get(k)!=v for k,v in dict(client_id='fixture-client',
                    client_secret='fixture-secret',refresh_token='fixture-refresh',token='fixture-access').items()):
                raise ValueError('Fake-only fixture identity required; no real secrets in HTTP stub')
            import requests
            from google.oauth2.credentials import Credentials
            from google.auth.transport.requests import Request
            creds=Credentials.from_authorized_user_info(info)
            audit['master_before']=dict(bytes=len(before),sha256=digest(before))
            if fixture:session=_fixture_session
            else:
                session=production_session(route_mode)
                audit['network_route']=session.doastra_route
                audit['transport_timeouts']=list(session.doastra_timeouts)
            request=Request(session=session)
            def once(*args,**kwargs):
                url=kwargs.get('url',args[0] if args else '')
                method=kwargs.get('method',args[1] if len(args)>1 else 'GET')
                if url!=OAUTH or method.upper()!='POST':raise ValueError('Only existing OAuth endpoint refresh allowed')
                if audit['OAuth_refresh_POSTs']!=0:raise RuntimeError('SECOND_OAUTH_POST_REFUSED_NO_AUTOMATIC_REPLAY')
                audit['OAuth_refresh_POSTs']+=1
                response=request(*args,**kwargs)
                audit['OAuth_refresh_HTTP_status']=response.status
                provider=None
                try:
                    provider=json.loads(response.data)
                    if provider.get('error') in {'invalid_grant','invalid_client','invalid_scope','access_denied','temporarily_unavailable'}:
                        audit['OAuth_error_enum']=provider['error']
                except (ValueError,TypeError):pass
                if response.status==200 and isinstance(provider,dict) and 'scope' in provider:
                    if set(provider['scope'].split())!=SCOPES:
                        raise ValueError('Refreshed provider scopes differ from existing grant')
                return response
            expiry=creds.expiry
            if expiry is not None and expiry.tzinfo is None:expiry=expiry.replace(tzinfo=timezone.utc)
            needed=force_refresh or not (creds.valid and expiry is not None and expiry.timestamp()>time.time()+minimum)
            if needed:
                if cached_only:raise ValueError('CACHED_GRANT_INSUFFICIENT_NO_POST')
                audit['stage']='EXPLICIT_FORCE_REFRESH' if force_refresh else 'NEEDED_REFRESH'
                creds.refresh(once)
            if force_refresh and audit['OAuth_refresh_POSTs']!=1:
                raise ValueError('Explicit force not actually executed')
            expiry=creds.expiry
            if expiry.tzinfo is None:expiry=expiry.replace(tzinfo=timezone.utc)
            actual=expiry.timestamp()
            if not math.isfinite(actual) or not isinstance(creds.token,str) or not creds.token:
                raise ValueError('Provider token/expiry invalid')
            audit['expires_at_epoch']=actual
            audit['provider_expiry_epoch']=actual
            if audit['OAuth_refresh_POSTs']:
                audit['stage']='SAVE_SAME_REFRESHED_MASTER'
                save(master,json.loads(creds.to_json()));audit['master_written']=True
            if actual<=time.time()+minimum:raise ValueError('Actual provider lifetime insufficient')
            audit['stage']='ATOMIC_MX01_CANONICAL_ACCESS'
            value=dict(access_token=creds.token,expires_at_epoch=actual,scopes=sorted(SCOPES));save(target,value)
            if json.loads(target.read_bytes())!=value:raise ValueError('Canonical access full readback differs')
            audit.update(expires_at_epoch=actual,access_path=str(target),access_bytes=target.stat().st_size,
                access_sha256=digest(target.read_bytes()),master_written=bool(audit['OAuth_refresh_POSTs']),
                local_access_full_readback=True)
            # Reader was checked before grant access.
            if digest(source.read_bytes())!='442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1':raise ValueError('Frozen Drive reader identity differs')
            spec=importlib.util.spec_from_file_location('mx01_s_read',source)
            tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
            audit['stage']='METADATA_GET_ONLY_NOT_VM_PUBLICATION'
            meta=tr.DriveAPI(tr.ShortAuth(target),session=session).metadata(ENV_ID)
            if (meta.get('id')!=ENV_ID or meta.get('mimeType')!='application/vnd.google-apps.folder'
                    or meta.get('appProperties',{}).get('doastra_line')!='mx01'):
                raise ValueError('Existing MX01 namespace metadata differs')
            audit.update(status='MX01_ACCESS_V1_READY',stage='COMPLETE',expires_at_epoch=actual,
                access_path=str(target),access_bytes=target.stat().st_size,access_sha256=digest(target.read_bytes()),
                master_written=bool(audit['OAuth_refresh_POSTs']),provider_metadata_GET=True,
                VM_slot_readback=False,worker_selected_slot=False,VM_provider_probe=False,controller_CONFIRM=False)
            session.close()
    except FileExistsError:
        # Another invocation may have completed or crashed after claiming this
        # event. Preserve its existing audit/intent and never issue another POST.
        raise
    except Exception as error:
        directory=root/'private_errors' if fixture else REPORT/'.private'
        directory.mkdir(parents=True,exist_ok=True);raw=traceback.format_exc().encode()
        private_error=directory/('mx01_v2_error_'+uuid.uuid4().hex+'.txt')
        with private_error.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        audit.update(error_type=type(error).__name__,private_error_bytes=len(raw),private_error_sha256=digest(raw))
        for arg in getattr(error,'args',()):
            if isinstance(arg,dict) and arg.get('error') in {'invalid_grant','invalid_client','invalid_scope','access_denied','temporarily_unavailable'}:
                audit['OAuth_error_enum']=arg['error']
    finally:
        if session is not None:
            try:session.close()
            except Exception:pass
    save_audit(audit_path,audit)
    return audit
