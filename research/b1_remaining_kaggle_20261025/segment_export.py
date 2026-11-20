"""Map an accepted Kaggle segment to a local COMMITTED receipt.

The exporter is deliberately local and non-mutating with respect to providers:
it never uploads, renews, or infers scientific completion from a URL.
"""
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, digest, read

PARENT = '1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh'


def _hash(value):
    return digest(value)


def export_committed(destination, *, receipt, source_acceptance_sha256):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Existing COMMITTED receipt is immutable')
    if (not isinstance(receipt, dict)
            or receipt.get('status') != 'KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION'
            or receipt.get('tier') != 'KAGGLE_VERSIONED_OUTPUT_FULL_BYTE_HOST_READBACK'
            or receipt.get('provider_artifact_verified') is not True
            or receipt.get('successor_admitted') is not False):
        raise ValueError('Only source-bound accepted provider receipts may be exported')
    if (not isinstance(source_acceptance_sha256, str) or len(source_acceptance_sha256) != 64
            or any(c not in '0123456789abcdef' for c in source_acceptance_sha256)):
        raise ValueError('Explicit source acceptance hash required')
    unit = receipt.get('unit')
    if not isinstance(unit, dict) or not isinstance(unit.get('id'), str):
        raise ValueError('Exact accepted unit required')
    binding = dict(runtime_revision_sha256=receipt['runtime_revision_sha256'],
                   source_acceptance_sha256=source_acceptance_sha256,
                   model_id=unit['model']['id'], step=unit['end_step'],
                   capsule_sha256=receipt['capsule_sha256'],
                   capsule_bytes=receipt['capsule_bytes'])
    result = dict(status='HOST_BYTES_PROVIDER_VERIFIED_NOT_SCIENTIFIC_ACCEPTANCE',
                  tier='KAGGLE_VERSIONED_OUTPUT_FULL_BYTE_HOST_READBACK',
                  parent_id=PARENT, generation='b1segment-' + _hash(binding),
                  binding=binding, unit=unit,
                  provider=receipt.get('provider'),
                  archive_sha256=receipt['archive_sha256'],
                  archive_bytes=receipt.get('archive_bytes'),
                  capsule_sha256=receipt['capsule_sha256'],
                  capsule_bytes=receipt['capsule_bytes'],
                  successor_admitted=False, formal_result=False)
    atomic(destination, result)
    return result


def read_committed(path):
    result = read(path)
    if (result.get('status') != 'HOST_BYTES_PROVIDER_VERIFIED_NOT_SCIENTIFIC_ACCEPTANCE'
            or result.get('parent_id') != PARENT
            or result.get('successor_admitted') is not False
            or result.get('formal_result') is not False):
        raise ValueError('Unexpected or scientific-result COMMITTED receipt')
    binding = result.get('binding')
    if result.get('generation') != 'b1segment-' + _hash(binding):
        raise ValueError('Committed generation differs from binding')
    return result
