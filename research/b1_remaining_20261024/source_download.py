"""Small cold bootstrap: fetch the already published packet with bounded GETs.

No imports from the unmaterialized packet, no upload, allocation or computation.
The host must bind this script and the exact provider reference before dispatch.
"""
import hashlib
import json
import os
from pathlib import Path
import time


def download(base, reference, session, *, chunk_bytes=4*1024**2, diagnostic=None):
    base=Path(base)
    diagnostic={} if diagnostic is None else diagnostic
    diagnostic['phase']='validate_reference'
    if (reference.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or reference.get('line')!='b1'
            or reference.get('parent_id')!='1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh'
            or type(reference.get('bytes')) is not int
            or not 0<reference['bytes']<=32*1024**2):
        raise ValueError('Bound published B1 source required')
    import re
    if not re.fullmatch('[A-Za-z0-9_-]{1,160}',reference.get('file_id','')):
        raise ValueError('Invalid provider file identity')
    if not re.fullmatch('[0-9a-f]{64}',reference.get('sha256','')):
        raise ValueError('Invalid source hash')
    if type(chunk_bytes) is not int or not 0<chunk_bytes<=4*1024**2:
        raise ValueError('Bounded range required')
    target=base/'SOURCE_PACKET.tar'
    if target.exists():raise FileExistsError('Source already installed')
    pending=base/'SOURCE_PACKET.tar.partial'
    h=hashlib.sha256()
    diagnostic['phase']='create_partial'
    with pending.open('xb') as out:
        for start in range(0,reference['bytes'],chunk_bytes):
            for key in ('http_status','range_end'):diagnostic.pop(key,None)
            diagnostic.update(phase='read_access',range_start=start)
            if (base/'STOP').exists():raise RuntimeError('STOP before source range')
            access=json.loads((base/'private/access.json').read_bytes())
            if access['expires_at_epoch']<=time.time()+120:
                raise ValueError('Insufficient source-download credential reserve')
            end=min(reference['bytes'],start+chunk_bytes)-1
            diagnostic.update(phase='range_get',range_end=end)
            response=session.get('https://www.googleapis.com/drive/v3/files/'+reference['file_id'],
                params={'alt':'media'},headers={'Authorization':'Bearer '+access['access_token'],
                'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},timeout=(5,20),stream=True)
            try:
                diagnostic.update(phase='validate_range',http_status=response.status_code)
                if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{reference["bytes"]}':
                    raise ValueError('Exact provider byte range required')
                count=0
                diagnostic['phase']='read_range'
                for block in response.iter_content(1024**2):
                    count+=len(block)
                    if count>end-start+1:raise ValueError('Range overflow')
                    out.write(block);h.update(block)
                if count!=end-start+1:raise ValueError('Truncated source range')
            finally:response.close()
        out.flush();os.fsync(out.fileno())
    diagnostic['phase']='verify_whole_sha'
    if h.hexdigest()!=reference['sha256']:raise ValueError('Source whole SHA differs')
    diagnostic['phase']='install_verified_archive'
    os.link(pending,target)
    receipt=dict(status='EXACT_PUBLISHED_SOURCE_RESTORED',file_id=reference['file_id'],
        bytes=reference['bytes'],sha256=h.hexdigest(),model_calls=0)
    with (base/'SOURCE_RESTORED.json').open('x') as out:json.dump(receipt,out)
    return receipt


def download_child(base):
    """Persist only fixed diagnostic fields; never exception text or HTTP URLs."""
    diagnostic=dict(phase='import_requests')
    try:
        import requests
        diagnostic['phase']='read_reference'
        reference=json.loads((base/'SOURCE_PROVIDER.json').read_bytes())
        with requests.Session() as session:
            download(base,reference,session,diagnostic=diagnostic)
        return 0
    except Exception as error:
        diagnostic.update(status='SOURCE_DOWNLOAD_FAILED',error_type=type(error).__name__)
        with (base/'SOURCE_DOWNLOAD_FAILURE.json').open('x') as out:
            json.dump(diagnostic,out);out.flush();os.fsync(out.fileno())
        return 1


def supervise(base, *, runner=None):
    """A retained child gets a wall-clock bound; terminal receipt follows exit."""
    import subprocess,sys
    base=Path(base).resolve();runner=runner or subprocess.run
    with (base/'SOURCE_RESTORE.claim').open('x') as f:f.write('one source restore')
    result=dict(status='SOURCE_RESTORE_FAILED',compute_calls=0,child_closed=False)
    try:
        with (base/'SOURCE_DOWNLOAD.log').open('xb') as log:
            # subprocess.run kills and waits for its own child on timeout.
            child=runner([sys.executable,'-B',str(base/'source_download.py'),str(base),'--download'],
                cwd=base,stdout=log,stderr=subprocess.STDOUT,timeout=240,check=True)
        result['child_closed']=True
        receipt=json.loads((base/'SOURCE_RESTORED.json').read_bytes())
        ref=json.loads((base/'SOURCE_PROVIDER.json').read_bytes())
        if any(receipt[k]!=ref[k] for k in ('file_id','bytes','sha256')):
            raise ValueError('Original source download receipt differs')
        from restore_support import unpack
        unpack(base/'SOURCE_PACKET.tar',base/'source',32*1024**2)
        result.update(status='SOURCE_READY',sha256=receipt['sha256'],bytes=receipt['bytes'])
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
        result.update(child_closed=True,error_type=type(error).__name__)
    except Exception as error:result['error_type']=type(error).__name__
    failure=base/'SOURCE_DOWNLOAD_FAILURE.json'
    if result['child_closed'] and failure.exists():
        # Inline safe evidence so the existing host collects it before release.
        try:
            value=json.loads(failure.read_bytes())
            keys=('status','phase','error_type','range_start','range_end','http_status')
            result['download_failure']={k:value[k] for k in keys if k in value}
        except Exception as error:result['diagnostic_error_type']=type(error).__name__
    with (base/'SOURCE_RESTORE_EXIT.json').open('x') as f:
        json.dump(result,f);f.flush();os.fsync(f.fileno())
    return result


if __name__=='__main__':
    import sys
    base=Path(sys.argv[1]).resolve()
    if '--download' in sys.argv:
        raise SystemExit(download_child(base))
    else:supervise(base)
