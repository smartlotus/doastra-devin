"""Consume the producer's verified ordered-shard implementation without a single-file fallback."""
import io
import json
from .formal_contract import file_sha


def implementation():
    from research.pusht_dataset192_export_fix_20261023 import sharded
    if file_sha(sharded.__file__)!='33c7f754e0bbd3719c97741f5e210b5cd77e6b0df50f24a12f3084c52c3ed990':
        raise ValueError('Producer shard implementation differs')
    return sharded


def verified_descriptor(provider_ref,api_factory,boundary):
    module=implementation()
    if provider_ref.get('transport_schema')!=module.SCHEMA:raise ValueError('Explicit ordered transport required')
    if any(k in provider_ref for k in ('file_id','bytes','sha256')):raise ValueError('Descriptor cannot stand in for TAR bytes')
    ref=provider_ref['descriptor'];boundary.ensure();boundary.inflight=True
    data=io.BytesIO()
    try:count=api_factory().verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],data)
    finally:boundary.inflight=False
    if count!=ref['bytes']:raise ValueError('Actual descriptor byte count differs')
    import hashlib
    if hashlib.sha256(data.getvalue()).hexdigest()!=ref['sha256']:raise ValueError('Actual descriptor SHA differs')
    descriptor=json.loads(data.getvalue());module.validate(descriptor)
    if descriptor['artifact']!=provider_ref['artifact'] or descriptor['parts']!=provider_ref['parts']:
        raise ValueError('Actual descriptor and provider reference differ')
    return descriptor


def restore(provider_ref,api_factory,boundary,target):
    descriptor=verified_descriptor(provider_ref,api_factory,boundary)
    # The unchanged producer implementation verifies each part and the assembled TAR.
    return implementation().restore(descriptor,api_factory,boundary,target)
