"""Windows compatibility for the original immutable Store source publication.

Same request ABI, Store.put and stable journal. Only local lock/save functions
are explicitly bound to native Windows implementations. Authentication reads the
existing local cached Drive master; no token is exported to a VM or caller.
"""
import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import uuid

from publish_assets import prepare,load_json,sha

ROOT=Path(__file__).resolve().parents[3]
REPORT=ROOT/'reports/colab_maintenance_20261021/storage'


@contextmanager
def native_lock(path):
    if os.name!='nt':raise RuntimeError('Native Windows publication only')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    create=k.CreateFileW
    create.argtypes=[ctypes.c_wchar_p,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_void_p,
                     ctypes.c_ulong,ctypes.c_ulong,ctypes.c_void_p]
    create.restype=ctypes.c_void_p
    handle=create(str(path.resolve()),0x80000000|0x40000000,0,None,4,0x80,None)
    if handle==ctypes.c_void_p(-1).value:
        raise BlockingIOError('Native publication lock unavailable; no delete/retry')
    try:yield
    finally:
        k.CloseHandle.argtypes=[ctypes.c_void_p];k.CloseHandle(handle)


def native_save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.pending')
    with temporary.open('x',encoding='utf8') as stream:
        json.dump(value,stream,indent=2);stream.write('\n')
        stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request',type=Path,required=True)
    p.add_argument('--private',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--reconcile-get-only',action='store_true')
    a=p.parse_args()
    private=a.private.resolve();private.relative_to((REPORT/'.private').resolve())
    if not private.is_dir() or a.receipt.exists():raise ValueError('Verified private directory/new receipt required')
    request=load_json(a.request)
    for path in (request['transport_path'],request['namespace_path'],request['asset']['path']):
        Path(path).resolve().relative_to(ROOT.resolve())
    tr,namespace,source=prepare(request)
    result=dict(schema='doastra.storage.native_store_publication.v1',
        observed_at_utc=datetime.now(timezone.utc).isoformat(),case_id=request['case_id'],
        request_sha256=sha(a.request),transport_sha256=request['transport_sha256'],
        native_adapter_sha256=sha(Path(__file__)),line=request['line'],generation=request['generation'],
        journal_directory=private.relative_to(ROOT).as_posix(),
        compatibility='Original Store.put unchanged; module-local native lock + fsync atomic save bindings',
        auth='Existing cached master read locally only; no refresh or access export',
        initial_cloud_access_exports=0,OAuth_refresh_POSTs=0,login_attempts=0,VM_calls=0,
        reconcile_GET_only=a.reconcile_get_only)
    # Source file stays frozen; these two process-local compatibility bindings are
    # identified separately, not presented as qualification of the Linux worker.
    tr.lock=native_lock;tr.save=native_save
    class CachedAuth:
        def bearer(self,force=False):
            if force:raise RuntimeError('No refresh in source publication')
            info=load_json(ROOT/'.runtime/drive_transport_20261021/private/token.json')
            expiry=datetime.fromisoformat(info['expiry'].replace('Z','+00:00')).timestamp()
            if set(info.get('scopes',[]))!=set(tr.SCOPES) or expiry<=time.time()+60:
                raise RuntimeError('Cached local credential insufficient; no implicit login/refresh')
            return info['token'],None
    import requests
    proxy=requests.utils.get_environ_proxies('https://www.googleapis.com/').get('https')
    if not proxy:raise RuntimeError('Existing Windows user route unavailable')
    class Bounded(requests.Session):
        def request(self,method,url,**kwargs):
            kwargs['timeout']=(5,30)
            try:return super().request(method,url,**kwargs)
            except Exception as error:
                data=traceback.format_exc().encode()
                path=private/('transport_error_'+uuid.uuid4().hex+'.txt')
                with path.open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
                result['original_transport_error_type']=type(error).__name__
                result['private_transport_error_sha256']=hashlib.sha256(data).hexdigest()
                raise
    session=Bounded();session.trust_env=False;session.proxies={'http':proxy,'https':proxy}
    session.verify=os.environ.get('REQUESTS_CA_BUNDLE') or os.environ.get('CURL_CA_BUNDLE') or True
    api=tr.DriveAPI(CachedAuth(),session=session)
    class ExistingNamespaceStore(tr.Store):
        def namespace(self,line):
            value=load_json(self.private/'namespaces.json').get(line)
            if line!=request['line'] or not value or value.get('id')!=namespace['parent_id']:
                raise RuntimeError('Only explicitly bound existing namespace; no folder creation')
            return super().namespace(line)
    try:
        store=ExistingNamespaceStore(api,private=private)
        journal=private/'uploads'/(request['line']+'-'+request['generation']+'.json')
        if a.reconcile_get_only:
            result['provider_writes']=0
            with native_lock(journal.with_suffix('.lock')):
                state=load_json(journal);asset=request['asset']
                if any(state[k]!=v for k,v in dict(line=request['line'],generation=request['generation'],
                    parent=namespace['parent_id'],sha256=asset['sha256'],bytes=asset['bytes']).items()):
                    raise ValueError('Stable original journal identity differs')
                meta=api.metadata(state['file_id'])
                if int(meta.get('size',-1))!=state['bytes'] or meta.get('md5Checksum')!=state['md5'] or state['parent'] not in meta.get('parents',[]):
                    raise ValueError('Stable provider metadata not complete/matching')
                count=api.verify_bytes(state['file_id'],state['sha256'],state['bytes'])
                if count!=state['bytes']:raise ValueError('Provider length differs')
                receipt=dict(file_id=state['file_id'],parent_id=state['parent'],line=state['line'],
                    generation=state['generation'],bytes=count,sha256=state['sha256'],
                    tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',committed_at_utc=datetime.now(timezone.utc).isoformat())
                state.update(status='COMMITTED',receipt=receipt);native_save(journal,state)
        else:
            intent=private/'LOCAL_PUBLICATION_INTENT.json'
            with intent.open('x',encoding='utf8') as stream:
                json.dump(dict(request_sha256=sha(a.request),case_id=request['case_id'],
                    generation=request['generation'],started_epoch=time.time()),stream)
                stream.flush();os.fsync(stream.fileno())
            store.bind_namespace(namespace,request['line'])
            asset=request['asset']
            receipt=store.put(source,request['line'],request['generation'],asset['sha256'],asset['bytes'])
        result.update(status='SOURCE_ASSET_PROVIDER_FULL_SHA_COMMITTED',provider_receipt=receipt,
                      completed_at_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        raw=traceback.format_exc().encode()
        with (private/('publication_error_'+uuid.uuid4().hex+'.txt')).open('xb') as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        result.update(status='NOT_CONFIRMED_RECONCILE_STABLE_JOURNAL_NO_WRITE_REPLAY',
                      error_type=type(error).__name__,private_error_sha256=hashlib.sha256(raw).hexdigest())
        if isinstance(error,tr.TransportError) and str(error).startswith('PROVIDER_HTTP_'):
            result['provider_http_error']=str(error)
    finally:session.close()
    with a.receipt.open('x',encoding='utf8') as stream:
        json.dump(result,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    print(json.dumps(result))
    return 0 if result.get('status')=='SOURCE_ASSET_PROVIDER_FULL_SHA_COMMITTED' else 1


if __name__=='__main__':raise SystemExit(main())
