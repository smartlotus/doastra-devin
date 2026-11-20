"""DATA192 transport-only parts; reassembly preserves every portable TAR byte."""
from pathlib import Path
import hashlib
import json
import os
try:
    from .download import sha, save
except ImportError:
    from download import sha, save

SCHEMA='doastra.ordered-tar-shards.v1'
PART_BYTES=64*1024*1024


def publish(archive, directory, store, boundary, generation, *, part_bytes=PART_BYTES):
    if not 1<=part_bytes<=PART_BYTES:raise ValueError('Bounded part bytes required')
    archive=Path(archive);directory=Path(directory);directory.mkdir(exist_ok=False)
    identity=dict(format='tar',bytes=archive.stat().st_size,sha256=sha(archive));parts=[]
    # Parts are genuine immutable provider objects, not unfinished multipart IO.
    with archive.open('rb') as stream:
        index=0
        while True:
            block=stream.read(part_bytes)
            if not block:break
            index+=1;path=directory/('part_'+str(index).zfill(4)+'.bin')
            with path.open('xb') as f:f.write(block);f.flush();os.fsync(f.fileno())
            boundary.ensure()
            boundary.inflight=True
            try:ref=store.put(path,'mainline',generation+'-part-'+str(index).zfill(4),sha(path),len(block))
            finally:boundary.inflight=False
            if ref['tier']!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or ref['bytes']!=len(block) or ref['sha256']!=sha(path):
                raise ValueError('Full committed part required')
            parts.append(dict(index=index,offset=sum(v['bytes'] for v in parts),**ref))
            save(directory/'COMMITTED_PARTS.json',dict(archive=identity,parts=parts,complete=False))
            # Keep exact committed refs. Local part is reproducible from retained TAR.
            path.unlink()
    if sha(archive)!=identity['sha256']:raise ValueError('Archive changed during publication')
    descriptor=dict(transport_schema=SCHEMA,artifact=identity,parts=parts,part_bytes=part_bytes,
                    archive_layout='Unchanged portable TAR; concatenate parts in index order')
    path=directory/'DESCRIPTOR.json';save(path,descriptor);boundary.ensure()
    boundary.inflight=True
    try:ref=store.put(path,'mainline',generation+'-descriptor',sha(path),path.stat().st_size)
    finally:boundary.inflight=False
    return dict(transport_schema=SCHEMA,artifact=identity,descriptor=ref,parts=parts)


def validate(descriptor):
    if descriptor.get('transport_schema')!=SCHEMA:raise ValueError('Explicit parts transport required')
    if any(k in descriptor for k in ('file_id','bytes','sha256')):raise ValueError('Descriptor must not masquerade as TAR')
    if descriptor.get('artifact',{}).get('format')!='tar':raise ValueError('Explicit TAR artifact required')
    offset=0
    for index,part in enumerate(descriptor['parts'],1):
        if (part['index']!=index or part['offset']!=offset or not 0<part['bytes']<=PART_BYTES or
                part.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'):
            raise ValueError('Part order/size/commit differs')
        offset+=part['bytes']
    if not offset or offset!=descriptor['artifact']['bytes']:raise ValueError('Complete archive size differs')


def read_archive(descriptor, api_factory, boundary, *, output=None):
    """Stream full independent provider bytes; output=None uses bounded RAM only."""
    validate(descriptor);checksum=hashlib.sha256();count=0
    class Sink:
        def write(self,block):
            nonlocal count
            checksum.update(block);count+=len(block)
            if output is not None:output.write(block)
    for part in descriptor['parts']:
        boundary.ensure()
        boundary.inflight=True
        try:n=api_factory().verify_bytes(part['file_id'],part['sha256'],part['bytes'],Sink())
        finally:boundary.inflight=False
        if n!=part['bytes']:raise ValueError('Independent part length differs')
    if count!=descriptor['artifact']['bytes'] or checksum.hexdigest()!=descriptor['artifact']['sha256']:
        raise ValueError('Reassembled original TAR SHA differs')
    return dict(status='INDEPENDENT_ALL_PARTS_AND_ARCHIVE_FULL_SHA256_PASS',bytes=count,
                sha256=checksum.hexdigest(),parts=len(descriptor['parts']),local_large_cache=False)


def restore(descriptor, api_factory, boundary, target):
    target=Path(target)
    if target.exists():raise FileExistsError('Fresh consumer-owned archive required')
    pending=target.with_name(target.name+'.pending')
    with pending.open('xb') as f:
        receipt=read_archive(descriptor,api_factory,boundary,output=f)
        f.flush();os.fsync(f.fileno())
    os.replace(pending,target)
    return receipt
