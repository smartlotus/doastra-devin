"""Ordered MX final-archive parts; descriptor identity is separate from tar identity."""
import hashlib
import io
import json
from pathlib import Path
from .data_transport import backend,reference,SCHEMA

PARENT='1iR13YCRiZvHKdyEZzdFmTC0pwkWOGKHI'


def validate(provider):
    reference(provider)
    for ref in [provider['descriptor'],*provider['parts']]:
        if ref.get('line')!='mx01' or ref.get('parent_id')!=PARENT:
            raise ValueError('Final archive object is outside the MX namespace')
    return provider


def publish(archive,directory,store,boundary,generation,*,part_bytes=64*1024**2):
    # Reuse the qualified byte-splitting algorithm. Only its destination label is
    # adapted; every returned reference must identify the actual MX publication.
    class MXStore:
        def put(self,path,line,label,digest,size):
            if line!='mainline':raise ValueError('Pinned publisher destination interface changed')
            ref=store.put(path,'mx01',label,digest,size)
            if ref.get('line')!='mx01' or ref.get('parent_id')!=PARENT:
                raise ValueError('Original MX Store returned a foreign namespace')
            return ref
    result=backend().publish(archive,directory,MXStore(),boundary,generation,part_bytes=part_bytes)
    validate(result)
    return result


def read_final(provider,api_factory,boundary,sink):
    """Independent full provider read, into a bounded evidence sink if desired."""
    validate(provider);ref=provider['descriptor'];raw=io.BytesIO()
    boundary.ensure();boundary.inflight=True
    try:n=api_factory().verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],raw)
    finally:boundary.inflight=False
    data=raw.getvalue()
    if n!=ref['bytes'] or len(data)!=n or hashlib.sha256(data).hexdigest()!=ref['sha256']:
        raise ValueError('Actual final descriptor bytes differ')
    descriptor=json.loads(data)
    if descriptor.get('transport_schema')!=SCHEMA or any(descriptor.get(k)!=provider[k] for k in ('artifact','parts')):
        raise ValueError('Provider final descriptor and original refs differ')
    result=backend().read_archive(descriptor,api_factory,boundary,output=sink)
    return dict(result,descriptor=ref,transport_schema=SCHEMA,namespace_parent_id=PARENT)
