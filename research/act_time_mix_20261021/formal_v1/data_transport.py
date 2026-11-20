"""MX consumer of verified DATA192 descriptors and original ordered tar bytes."""
import hashlib
import importlib
import io
import json
from pathlib import Path
import re
import shutil
import time
from research.pusht_act_pool_20261021.portable_unit.manifest import atomic,sha

SCHEMA='doastra.ordered-tar-shards.v1'
PINS={'sharded.py':'33c7f754e0bbd3719c97741f5e210b5cd77e6b0df50f24a12f3084c52c3ed990',
      'download.py':'200dd1cf45355f3dead125a48232a33f55240f8910ba88cb01d700fb1c15a67a'}


def backend():
    root=Path(__file__).resolve().parents[3]
    folder=root/'research/pusht_dataset192_export_fix_20261023'
    for name,digest in PINS.items():
        if sha(folder/name)!=digest:raise ValueError('Frozen upstream data transport changed: '+name)
    module=importlib.import_module('research.pusht_dataset192_export_fix_20261023.sharded')
    if Path(module.__file__).resolve()!=folder/'sharded.py':raise ValueError('Unexpected imported shard transport')
    return module


def reference(provider):
    if provider.get('transport_schema')!=SCHEMA or any(k in provider for k in ('file_id','bytes','sha256')):
        raise ValueError('Explicit shard transport; no descriptor-as-tar fallback')
    ref=provider['descriptor']
    if (type(ref.get('bytes')) is not int or not 0<ref['bytes']<=1024**2
            or not re.fullmatch('[0-9a-f]{64}',ref.get('sha256',''))
            or not re.fullmatch('[A-Za-z0-9_-]{1,160}',ref.get('file_id',''))
            or ref.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'):
        raise ValueError('Exact committed descriptor identity required')
    backend().validate(provider)
    for index,p in enumerate(provider['parts'],1):
        if (type(p['index']) is not int or type(p['offset']) is not int or type(p['bytes']) is not int
                or not re.fullmatch('[0-9a-f]{64}',p.get('sha256',''))
                or not re.fullmatch('[A-Za-z0-9_-]{1,160}',p.get('file_id',''))):
            raise ValueError('Invalid original part identity')
    if not re.fullmatch('[0-9a-f]{64}',provider['artifact'].get('sha256','')):
        raise ValueError('Whole tar SHA required separately from descriptor')
    return ref


def restore(provider,api_factory,boundary,target,evidence,*,min_free_bytes=1024**3):
    """Only this entry fetches the genuine descriptor before any part is read."""
    ref=reference(provider);target=Path(target);evidence=Path(evidence)
    if type(min_free_bytes) is not int or min_free_bytes<0:
        raise ValueError('Explicit nonnegative filesystem reserve required')
    parent=target.parent
    existing=parent if parent.exists() else next(p for p in parent.resolve().parents if p.exists())
    if shutil.disk_usage(existing).free<provider['artifact']['bytes']+min_free_bytes:
        raise ValueError('Insufficient space for complete tar plus filesystem reserve')
    if target.exists() or target.with_name(target.name+'.pending').exists():
        raise FileExistsError('Preserve previous target/pending; no automatic replay')
    evidence.mkdir(parents=True,exist_ok=False)
    atomic(evidence/'INTENT.json',dict(transport_schema=SCHEMA,descriptor=ref,artifact=provider['artifact'],started_epoch=time.time()))
    if getattr(boundary,'inflight',False):raise ValueError('Descriptor fetch requires a closed object boundary')
    stream=io.BytesIO()
    try:
        boundary.ensure();boundary.inflight=True
        try:n=api_factory().verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],stream)
        finally:boundary.inflight=False
        raw=stream.getvalue()
        if n!=ref['bytes'] or len(raw)!=n or hashlib.sha256(raw).hexdigest()!=ref['sha256']:
            raise ValueError('Actual provider descriptor readback differs')
        with (evidence/'provider_descriptor.json').open('xb') as out:
            out.write(raw);out.flush();__import__('os').fsync(out.fileno())
        descriptor=json.loads(raw);backend().validate(descriptor)
        if descriptor['artifact']!=provider['artifact'] or descriptor['parts']!=provider['parts']:
            raise ValueError('Actual descriptor artifact/order differs from provider ref')
        target.parent.mkdir(parents=True,exist_ok=True)
        archive=backend().restore(descriptor,api_factory,boundary,target)
        if sha(target)!=provider['artifact']['sha256'] or target.stat().st_size!=provider['artifact']['bytes']:
            raise ValueError('Restored original tar changed')
        result=dict(status='MX_ORDERED_TAR_PROVIDER_DESCRIPTOR_AND_ARCHIVE_VERIFIED',transport_schema=SCHEMA,
                    descriptor=ref,artifact=provider['artifact'],parts=provider['parts'],archive_readback=archive,
                    descriptor_full_provider_bytes_sha256=True,upstream_source_sha256=PINS,
                    adapter_sha256=sha(Path(__file__)),completed_epoch=time.time())
        atomic(evidence/'RESTORE_RECEIPT.json',result);return result
    except BaseException as exc:
        atomic(evidence/'FAILURE.json',dict(error_type=type(exc).__name__,replay=False,target_committed=target.exists()))
        raise


def verified_proof(provider,proof):
    """A descriptor JSON copy or a lone legacy tier is insufficient for admission."""
    reference(provider)
    if not isinstance(proof,dict) or proof.get('status')!='MX_ORDERED_TAR_PROVIDER_DESCRIPTOR_AND_ARCHIVE_VERIFIED':
        raise ValueError('Actual descriptor/part/whole-tar restore receipt required')
    if (proof.get('descriptor_full_provider_bytes_sha256') is not True or proof.get('upstream_source_sha256')!=PINS
            or proof.get('adapter_sha256')!=sha(Path(__file__))
            or any(proof.get(k)!=provider[k] for k in ('transport_schema','descriptor','artifact','parts'))):
        raise ValueError('Sharded restore proof does not bind this provider identity')
    result=proof['archive_readback']
    if (result.get('status')!='INDEPENDENT_ALL_PARTS_AND_ARCHIVE_FULL_SHA256_PASS'
            or any(result.get(k)!=provider['artifact'][k] for k in ('bytes','sha256'))
            or result.get('parts')!=len(provider['parts'])):
        raise ValueError('Incomplete original-tar byte/SHA proof')
