"""Prospective immutable-ID restoration in bounded ranges; no allocation or writes to Drive.

Uses the existing readback_existing.range_readback response checks and original
B1 boundary/API. Unlike a whole-object120s operation, each4MiB range closes
before T1 may renew. The original failed run is not a resume target.
"""
from pathlib import Path
import hashlib,os,re
from research.pusht_formal_act_20261024.portable_unit.access_boundary import complete_unit

RANGE_BYTES=4*1024**2

def restore(reference,target,objects,boundary,bounded,*,range_bytes=RANGE_BYTES):
    if type(range_bytes) is not int or not 0<range_bytes<=RANGE_BYTES:raise ValueError('Bounded range required')
    if (not re.fullmatch('[A-Za-z0-9_-]{1,160}',reference['file_id'])
            or type(reference['bytes']) is not int or reference['bytes']<=0
            or not re.fullmatch('[0-9a-f]{64}',reference['sha256'])):
        raise ValueError('Exact immutable input required')
    target=Path(target);pending=target.with_name(target.name+'.pending')
    if target.exists() or pending.exists():raise FileExistsError('Preserve original attempt; no implicit restart')
    target.parent.mkdir(parents=True,exist_ok=True);checksum=hashlib.sha256();ranges=0
    with pending.open('xb') as output:
        for start in range(0,reference['bytes'],range_bytes):
            end=min(start+range_bytes,reference['bytes'])-1
            with complete_unit(boundary):
                with bounded(120):
                    response=objects.api.request('GET',objects.module.API+'files/'+objects.module.identifier(reference['file_id']),
                        expected=(206,),params={'alt':'media'},headers={'Range':f'bytes={start}-{end}',
                        'Cache-Control':'no-cache','Accept-Encoding':'identity'},stream=True)
                    data=bytearray()
                    try:
                        if (response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{reference["bytes"]}'
                                or response.headers.get('Content-Encoding','identity')!='identity'):
                            raise ValueError('Provider range differs')
                        for block in response.iter_content(512*1024):
                            data.extend(block)
                            if len(data)>end-start+1:raise ValueError('Range exceeds request')
                    finally:response.close()
                    if len(data)!=end-start+1:raise ValueError('Truncated provider range')
                    output.write(data);output.flush();os.fsync(output.fileno());checksum.update(data);ranges+=1
    if pending.stat().st_size!=reference['bytes'] or checksum.hexdigest()!=reference['sha256']:
        raise ValueError('Full concatenated provider SHA differs')
    # STOP after the last closed GET still prevents a successful restore handoff.
    boundary.ensure()
    if target.exists():raise FileExistsError('Destination appeared during restore')
    # Same-filesystem hard link commits without clobbering a concurrent target.
    os.link(pending,target)
    pending.unlink()
    return dict(status='ORIGINAL_ID_RANGE_FULL_SHA_RESTORED',file_id=reference['file_id'],bytes=reference['bytes'],
                sha256=reference['sha256'],ranges=ranges,range_bytes=range_bytes,attempts_per_range=1,provider_writes=0)
