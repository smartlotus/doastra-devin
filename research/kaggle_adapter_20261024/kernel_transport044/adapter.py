"""Exact ACT039 output response bridge to043; no provider/auth on import."""
import contextlib
import io
import json
from pathlib import Path
import re
import shutil
import time

from research.kaggle_adapter_20261024.transport043 import read_chunk as ranges
from research.act_continuation_20261027.execution036.observe import verify_source

ROOT=ranges.ROOT
BASE=ROOT/'.runtime/act_feedback039'
PRIVATE=ROOT/'.runtime/kaggle_adapter_20261024/private/kernel_transport044'
REF='lotus30/act-feedback-six-windows039'
VERSION=1
KERNEL_ID=141336217
MEMBER='act_feedback039/MEASUREMENT.tar'
NAME='MEASUREMENT.tar'
ROW=dict(bytes=34764800,sha256='1bce857b5b39586ea2885a51310af52d069f2ee4fdcfc8f8a599a616682bb14e')
NOTEBOOK_SHA='9b055717440992a693891bf383d332b8b80d31bbadb75b407dc0b93d7f89061a'
SPEC=dict(ref='kernel:'+REF+'/v1',name=NAME,row=ROW,staging_sha256=NOTEBOOK_SHA)


def local_binding():
    submission=json.loads((BASE/'submission/ACTUAL_SAVE_RESPONSE.json').read_bytes())
    intent=json.loads((BASE/'submission/INTENT.json').read_bytes())
    path=BASE/'rendered/act019_cloud026.ipynb'
    if ((submission['kernelId'],submission['versionNumber'],submission['ref'].removeprefix('/code/'))
            !=(KERNEL_ID,VERSION,REF) or intent['notebook_sha256']!=NOTEBOOK_SHA
            or ranges.sha(path)!=NOTEBOOK_SHA or intent['ref']!=REF):
        raise ValueError('Original ACT039 source binding differs')
    return submission,json.loads(path.read_bytes())


def exact_response(api,*,binding=None,get=None):
    """Call only in a bounded Root worker. Caller owns closing returned response.

    ListKernelSessionOutput(v1) is the installed kernels_output path. List's
    exact member binds the file; signed URL basename is deliberately irrelevant.
    """
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest,ApiListKernelSessionOutputRequest
    submission,notebook=binding or local_binding()
    if (submission['kernelId'],submission['versionNumber'],submission['ref'].removeprefix('/code/'))!=(KERNEL_ID,1,REF):
        raise ValueError('Exact original submission required')
    owner,slug=REF.split('/')
    source_request=ApiGetKernelRequest();source_request.user_name=owner;source_request.kernel_slug=slug
    source_request.version_label='v1'
    listing_request=ApiListKernelSessionOutputRequest();listing_request.user_name=owner;listing_request.kernel_slug=slug
    listing_request.version_label='v1';listing_request.page_size=100
    with api.build_kaggle_client() as client:
        service=client.kernels.kernels_api_client
        source=service.get_kernel(source_request).to_dict()
        proof=verify_source(source,submission,notebook)
        listing=service.list_kernel_session_output(listing_request)
    if listing.next_page_token:raise ValueError('Incomplete exact output index; no implicit pagination')
    matches=[item for item in listing.files or [] if item.file_name==MEMBER]
    if len(matches)!=1:raise ValueError('Unique exact output member required')
    from urllib.parse import urlsplit
    url=matches[0].url;parsed=urlsplit(url)
    if parsed.scheme!='https' or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('HTTPS output URL required')
    if get is None:
        import requests
        get=requests.get
    # Like kernels_output, use an unauthenticated requests GET to the signed
    # output URL, never api session credentials. Requests strips cross-host auth.
    response=get(url,stream=True,timeout=(15,20),verify=True)
    try:
        ranges.previous.curl_config(response,1,ROW['bytes'])
        if response.headers.get('Content-Length')!=str(ROW['bytes']):
            raise ValueError('Exact archive length required; no dataset ZIP wrapping')
    except BaseException:
        response.close();raise
    return response,dict(source=proof,member=MEMBER,expected=ROW,notebook_sha256=NOTEBOOK_SHA)


def entity(response):
    """Kernel output names come from exact v1 list, not signed URL path."""
    ranges.previous.curl_config(response,1,ROW['bytes'])
    tag=response.headers.get('ETag','')
    if not re.fullmatch(r'"[\x21\x23-\x7e]+"',tag):raise ranges.ResumeRejected('STRONG_ETAG_REQUIRED')
    if response.headers.get('Content-Length')!=str(ROW['bytes']):raise ValueError('Original archive size differs')
    return dict(etag=tag,total=ROW['bytes'],zipped=False,filename=NAME)


def one_chunk(api,destination,*,deadline,prior=None,chunk_bytes=4*1024**2,finalize=False):
    """Root supplies a fresh protected destination and external hard deadline."""
    destination=Path(destination).resolve();destination.relative_to(PRIVATE.resolve())
    if not destination.is_dir() or any(destination.iterdir()):raise ValueError('Fresh protected destination required')
    if not 65536<=chunk_bytes<=4*1024**2:raise ValueError('64KiB..4MiB required')
    reserve=ROW['bytes'] if finalize else chunk_bytes
    if shutil.disk_usage(destination).free<ranges.FLOOR+reserve:raise OSError('3GiB floor required')
    state=None;offset=0
    if prior:
        path=Path(prior).resolve();path.relative_to(PRIVATE.resolve())
        if path.name!='ACCEPTED.json':raise ValueError('Exact044 accepted state required')
        state=json.loads(path.read_bytes());offset=ranges.validate_state(state,SPEC,PRIVATE)
    if finalize:
        if state is None:raise ValueError('Prior required for offline finalization')
        result=ranges.complete(state,SPEC,destination,PRIVATE)
        return dict(status='SHA_VERIFIED' if result['original_sha_verified'] else 'SHA_MISMATCH',**result)
    if offset==ROW['bytes']:raise ValueError('Use offline finalize')
    response,proof=exact_response(api)
    try:
        current=entity(response)
        if state and current!=state['entity']:raise ranges.ResumeRejected('ENTITY_CHANGED')
        end=min(current['total']-1,offset+chunk_bytes-1)
        remaining=int(deadline-5-time.monotonic())
        if remaining<=0:raise TimeoutError('Read-only collection budget exhausted')
        cfg=ranges.previous.curl_config(response,remaining,end-offset+1)
        cfg+='header = '+ranges.previous.quote(f'Range: bytes={offset}-{end}')+'\n'
        cfg+='header = '+ranges.previous.quote('If-Range: '+current['etag'])+'\n'
    finally:response.close()
    raw=destination/'chunk.bin';headers=destination/'response.headers'
    code=ranges.curl_transfer(cfg,raw,headers,remaining)
    chunk=ranges.accept_chunk(raw,headers,code,offset,end,current)
    state=state or dict(SPEC,entity=current,chunks=[])
    state['chunks'].append(chunk);ranges.write(destination/'ACCEPTED.json',state)
    total=offset+chunk['bytes']
    return dict(status='READY_TO_VERIFY' if total==ROW['bytes'] else 'PARTIAL_VERIFIED_FOR_RESUME',
                total_accepted_bytes=total,remaining_bytes=ROW['bytes']-total,
                curl_exit_code=code,http_status=206,source_binding=proof,
                accepted_state=str(destination/'ACCEPTED.json'))


def bounded_worker(pipe,operation,payload):
    """Target for existing readback039.bounded(..., seconds=115).

    Root creates the protected destination first and records collection budget.
    Only this explicitly executed worker authenticates; import/tests never do.
    """
    try:
        if operation not in ('chunk','finalize'):raise ValueError('Readonly operation required')
        import requests
        original=requests.sessions.Session.send
        def limited(session,request,**kwargs):
            kwargs['timeout']=(15,20);kwargs['verify']=True
            return original(session,request,**kwargs)
        requests.sessions.Session.send=limited
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            api=None
            if operation=='chunk':
                from research.kaggle_adapter_20261024.account import authenticated_api
                api=authenticated_api()
            result=one_chunk(api,payload['destination'],deadline=time.monotonic()+110,
                prior=payload.get('prior'),chunk_bytes=payload.get('chunk_bytes',4*1024**2),finalize=operation=='finalize')
        pipe.send(dict(ok=True,result=result))
    except BaseException as exc:pipe.send(dict(ok=False,error_type=type(exc).__name__))
    finally:pipe.close()
