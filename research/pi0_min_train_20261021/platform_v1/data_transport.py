"""Read the original descriptor before restoring the original ordered TAR."""
import os
from pathlib import Path
import re

from research.pi0_min_train_20261021.core import read, sha, write
from research.pusht_act_pool_20261021.portable_unit.manifest import digest
from research.pusht_dataset192_export_fix_20261023 import sharded

SCHEMA = sharded.SCHEMA


def validate_reference(reference):
    if reference.get('transport_schema') != SCHEMA:
        raise ValueError('UNSUPPORTED_DATA_TRANSPORT_SCHEMA: explicit ordered shards required')
    sharded.validate(reference)
    for item in [reference['artifact'], reference['descriptor'], *reference['parts']]:
        if (type(item['bytes']) is not int or item['bytes'] <= 0 or
                not re.fullmatch('[0-9a-f]{64}', item['sha256'])):
            raise ValueError('Invalid immutable transport identity')
    for item in [reference['descriptor'], *reference['parts']]:
        if (not re.fullmatch('[A-Za-z0-9_-]{1,160}', item['file_id']) or
                item.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'):
            raise ValueError('Exact committed descriptor/part required')
    return reference['artifact']['bytes']


class Boundary:
    """Reuse the caller's credential/STOP boundary only between complete objects."""
    def __init__(self, ensure):
        self.callback = ensure
        self.inflight = False

    def ensure(self):
        if self.inflight:
            raise ValueError('No renewal during descriptor or part GET')
        self.callback()


def restore_dataset(reference, api_factory, boundary, target, descriptor_path, receipt_path):
    validate_reference(reference)
    target, descriptor_path, receipt_path = map(Path, (target, descriptor_path, receipt_path))
    if target.exists() or descriptor_path.exists() or receipt_path.exists():
        raise FileExistsError('Fresh consumer-owned transport paths required')
    descriptor_ref = reference['descriptor']
    pending = descriptor_path.with_name(descriptor_path.name+'.pending')
    boundary.ensure()
    boundary.inflight = True
    try:
        with pending.open('xb') as stream:
            count = api_factory().verify_bytes(descriptor_ref['file_id'], descriptor_ref['sha256'],
                                               descriptor_ref['bytes'], stream)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        boundary.inflight = False
    if (count != descriptor_ref['bytes'] or pending.stat().st_size != count or
            sha(pending) != descriptor_ref['sha256']):
        raise ValueError('Original provider descriptor bytes differ')
    descriptor = read(pending)
    sharded.validate(descriptor)
    if any(descriptor[k] != reference[k] for k in ('transport_schema', 'artifact', 'parts')):
        raise ValueError('Original provider descriptor does not bind the delivered artifact/parts')
    os.link(pending, descriptor_path)
    pending.unlink()
    result = sharded.restore(descriptor, api_factory, boundary, target)
    if sha(target) != reference['artifact']['sha256']:
        raise ValueError('Restored original TAR differs')
    receipt = dict(status='ORIGINAL_DESCRIPTOR_ORDERED_PARTS_AND_TAR_VERIFIED',
                   provider_ref_sha256=digest(reference), transport_schema=SCHEMA,
                   descriptor_path=str(descriptor_path.resolve()),
                   descriptor_sha256=sha(descriptor_path), archive_path=str(target.resolve()),
                   artifact=reference['artifact'], reassembly=result)
    write(receipt_path, receipt)
    return receipt


def verify_local_receipt(reference, receipt_path):
    """Require actual descriptor/TAR bytes before local scientific finalization."""
    validate_reference(reference)
    receipt = read(receipt_path)
    if (receipt['status'] != 'ORIGINAL_DESCRIPTOR_ORDERED_PARTS_AND_TAR_VERIFIED' or
            receipt['transport_schema'] != SCHEMA or receipt['provider_ref_sha256'] != digest(reference) or
            receipt['artifact'] != reference['artifact']):
        raise ValueError('Exact original transport verification receipt required')
    descriptor_path, archive_path = Path(receipt['descriptor_path']), Path(receipt['archive_path'])
    if (descriptor_path.stat().st_size != reference['descriptor']['bytes'] or
            sha(descriptor_path) != reference['descriptor']['sha256'] or
            receipt['descriptor_sha256'] != reference['descriptor']['sha256']):
        raise ValueError('Actual descriptor bytes required; JSON copy is insufficient')
    descriptor = read(descriptor_path)
    sharded.validate(descriptor)
    if any(descriptor[k] != reference[k] for k in ('transport_schema', 'artifact', 'parts')):
        raise ValueError('Local descriptor binding differs')
    if archive_path.stat().st_size != reference['artifact']['bytes'] or sha(archive_path) != reference['artifact']['sha256']:
        raise ValueError('Actual reassembled whole TAR required')
    return receipt
