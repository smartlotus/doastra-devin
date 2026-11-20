"""One bounded read-only exact-version persisted-log observation. No import IO."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time

MAX_BODY = 4 * 1024 * 1024
PHASE = 'IMPORT'


def safe_error(error):
    value=dict(error_type=type(error).__name__,phase=PHASE,state='UNKNOWN',automatic_retry=False)
    match=re.search(r'Native read transport exit ([0-9]{1,3})(?![0-9])',str(error))
    if match:value['native_transport_exit']=int(match.group(1))
    status=getattr(getattr(error,'response',None),'status_code',None)
    if type(status) is int and 100<=status<=599:value['http_status']=status
    return value


def sdk_snapshot(api, submission):
    """Original SDK reads with requests TLS; no Windows transport replacement."""
    global PHASE
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiGetKernelSessionStatusRequest
    owner,slug=submission['ref'].split('/')
    source=ApiGetKernelRequest();source.user_name=owner;source.kernel_slug=slug
    status=ApiGetKernelSessionStatusRequest();status.user_name=owner;status.kernel_slug=slug
    status.version_label=api._kernel_version_label(str(submission['version']))
    def call(method,request):
        with api.build_kaggle_client() as client:
            http=client.http_client();http._init_session()
            original=http._session.send
            def bounded_send(prepared,**kwargs):
                kwargs.update(timeout=(15,30),verify=True,allow_redirects=False)
                return original(prepared,**kwargs)
            http._session.send=bounded_send
            # Requests' default adapter performs no retries; make it explicit.
            from requests.adapters import HTTPAdapter
            http._session.mount('https://',HTTPAdapter(max_retries=0))
            return getattr(client.kernels.kernels_api_client,method)(request).to_dict()
    outer=PHASE
    PHASE=outer+'/SOURCE_BEFORE';before=call('get_kernel',source)
    PHASE=outer+'/STATUS';state=call('get_kernel_session_status',status)
    PHASE=outer+'/SOURCE_AFTER';after=call('get_kernel',source)
    PHASE=outer
    return dict(before=before,status=state,after=after)


def save(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2); f.flush(); os.fsync(f.fileno())


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sdk_source_hashes():
    # kaggle.__init__ assigns kaggle.api to an authenticated KaggleApi instance.
    # Dotted ``import ... as`` can traverse that instance instead of the module.
    from importlib import import_module
    modules = [import_module(name) for name in (
        'kaggle.api.kaggle_api_extended',
        'kagglesdk.kernels.services.kernels_api_service')]
    return {Path(module.__file__).name:hash_file(Path(module.__file__)) for module in modules}


def exact(snapshot, submission, notebook):
    from .reference_outputs import normalize_ref
    from research.b1_exposure_screen_20261025.provider_readback import code_identity
    expected = code_identity(json.loads(notebook.read_text(encoding='utf-8-sig')))
    if snapshot['status']['status'] != 'COMPLETE': raise ValueError('Not COMPLETE')
    for side in ('before','after'):
        item=snapshot[side]; meta=item['metadata']
        if ((meta['id'],meta['currentVersionNumber']) != (submission['kernel_id'],submission['version'])
            or normalize_ref(meta['ref']) != submission['ref']
            or code_identity(json.loads(item['blob']['source'])) != expected):
            raise ValueError('Exact source/version mismatch')


def observe(api, snapshot, submission, notebook, dest, sdk_sources):
    """Caller supplies the 60s process boundary; no retries in this function."""
    from .batch_parallel_closeout import audit_persisted_log
    global PHASE
    started=time.monotonic(); PHASE='BEFORE_SNAPSHOT';before=snapshot(submission['ref'])
    save(dest/'BEFORE.private.json',before); exact(before,submission,notebook)
    ref=submission['ref']; owner,slug=ref.split('/')
    version=api._kernel_version_label(str(submission['version']))
    request_path='/v1/kernels/logs/stream/'+owner+'/'+slug
    request=dict(request_method='GET',request_path=request_path,version_label=version,
                 ref=ref,version=submission['version'],notebook_sha256=hash_file(notebook),
                 tool_sha256=hash_file(Path(__file__)),sdk_source_sha256=sdk_sources,
                 observed_utc=datetime.now(timezone.utc).isoformat(),timeout=[15,30],max_body_bytes=MAX_BODY)
    save(dest/'REQUEST.json',request)
    PHASE='LOG_GET'
    with api.build_kaggle_client() as client:
        http=client._http_client; http._init_session()
        from requests.adapters import HTTPAdapter
        http._session.mount('https://',HTTPAdapter(max_retries=0))
        base=http._endpoint
        if base.rstrip('/') != 'https://api.kaggle.com': raise ValueError('Production HTTPS endpoint required')
        headers=dict(http._session.headers); headers['Accept']='text/event-stream, */*'
        headers['Accept-Encoding']='identity'; headers.pop('Content-Type',None)
        with http._session.get(base.rstrip('/')+request_path,stream=True,headers=headers,
                auth=http._session.auth,params={'versionLabel':version},timeout=(15,30),
                verify=True,allow_redirects=False) as response:
            media=response.headers.get('Content-Type','')
            save(dest/'HTTP.json',dict(http_status=response.status_code,content_type=media))
            if response.status_code!=200 or media.split(';',1)[0].strip().lower()!='application/json':
                raise ValueError('Persisted JSON response required; live SSE rejected')
            PHASE='LOG_BODY';size=0; h=hashlib.sha256()
            with (dest/'RESPONSE.private.json').open('xb') as f:
                for chunk in response.iter_content(chunk_size=65536):
                    if time.monotonic()-started>=60:raise TimeoutError('Probe deadline')
                    if size+len(chunk)>MAX_BODY:raise ValueError('Response exceeds bound')
                    f.write(chunk);h.update(chunk);size+=len(chunk)
                f.flush();os.fsync(f.fileno())
            log_receipt=dict(request, http_status=200,content_type=media,response_bytes=size,
                             response_sha256=h.hexdigest(),observed_utc=datetime.now(timezone.utc).isoformat())
    PHASE='LOG_VALIDATE';facts=audit_persisted_log(log_receipt,(dest/'RESPONSE.private.json').read_bytes(),submission)
    save(dest/'LOG_TRANSPORT.json',log_receipt)
    PHASE='AFTER_SNAPSHOT';after=snapshot(ref);save(dest/'AFTER.private.json',after);exact(after,submission,notebook)
    if time.monotonic()-started>=60:raise TimeoutError('Probe deadline')
    result=dict(facts,ref=ref,version=submission['version'],kernel_id=submission['kernel_id'],
                http_status=200,content_type=media,request_method='GET',request_path=request_path,
                version_label=version,
                source_bracket_verified=True,notebook_sha256=hash_file(notebook),
                before_sha256=hash_file(dest/'BEFORE.private.json'),after_sha256=hash_file(dest/'AFTER.private.json'),
                request_sha256=hash_file(dest/'REQUEST.json'),tool_sha256=hash_file(Path(__file__)),
                sdk_source_sha256=sdk_sources,elapsed_seconds=time.monotonic()-started)
    save(dest/'RESULT.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('ref','version','notebook','submission','dest'):p.add_argument('--'+name,required=True)
    p.add_argument('--transport',choices=('sdk','native'),default='sdk')
    p.add_argument('--child',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
    root=Path(__file__).resolve().parents[2];dest=Path(a.dest).resolve()
    dest.relative_to(root/'.runtime')
    notebook=Path(a.notebook).resolve();notebook.relative_to(root)
    subpath=Path(a.submission).resolve();subpath.relative_to(root)
    sub=json.loads(subpath.read_text(encoding='utf-8-sig'))
    from .reference_outputs import normalize_ref
    sub['ref']=normalize_ref(sub['ref'])
    if sub['ref']!=a.ref or sub['version']!=int(a.version):raise ValueError('Submission differs')
    if not a.child:
        dest.mkdir(parents=True,exist_ok=False)
        save(dest/'INTENT.json',dict(ref=a.ref,version=sub['version'],submission_sha256=hash_file(subpath),
             notebook_sha256=hash_file(notebook),wall_seconds=60,automatic_retry=False,transport=a.transport))
        command=[sys.executable,'-B','-m',__spec__.name,*sys.argv[1:],'--child']
        with (dest/'STDOUT.private').open('xb') as stdout,(dest/'STDERR.private').open('xb') as stderr:
            try: result=subprocess.run(command,stdout=stdout,stderr=stderr,timeout=60,cwd=root)
            except subprocess.TimeoutExpired:
                save(dest/'ERROR.json',dict(error_type='TimeoutExpired',state='UNKNOWN',automatic_retry=False))
                raise SystemExit(1)
        if result.returncode:raise SystemExit(result.returncode)
        print(json.dumps(json.loads((dest/'RESULT.json').read_text())));return
    try:
        from unittest.mock import patch
        from research.kaggle_adapter_20261024.account import authenticated_api
        from . import provider_snapshot
        api=authenticated_api()
        sdk_sources=sdk_source_hashes()
        # Preserve original snapshot semantics but disable its transport retry loop.
        with patch.object(provider_snapshot,'read_retry',side_effect=lambda action,**kw:action()):
            snapshot=(lambda ref:sdk_snapshot(api,sub)) if a.transport=='sdk' else provider_snapshot.snapshot
            observe(api,snapshot,sub,notebook,dest,sdk_sources)
    except Exception as error:
        save(dest/'ERROR.json',safe_error(error))
        raise SystemExit(1)


if __name__=='__main__':main()
