"""Verify the host-accepted predecessor before a segment constructs a model."""
from pathlib import Path

from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha, digest
from research.b1_exposure_screen_20261025.staging import CONTRACT_ID

ACCEPTED = 'KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION'


def bind(receipt_path, capsule_path, unit, revision):
    if unit['fresh_initialization']:
        raise ValueError('Fresh model forbids predecessor input')
    receipt_path, capsule_path = Path(receipt_path), Path(capsule_path)
    receipt = read(receipt_path)
    prior = receipt.get('unit', {})
    expected_identity = digest(dict(contract_id=CONTRACT_ID, model=unit['model'],
                                    runtime_revision_sha256=revision))
    if (receipt.get('status') != ACCEPTED
            or receipt.get('tier') != 'KAGGLE_VERSIONED_OUTPUT_FULL_BYTE_HOST_READBACK'
            or receipt.get('provider_artifact_verified') is not True
            or receipt.get('successor_admitted') is not False
            or prior.get('id') != unit['restore_from']
            or prior.get('model') != unit['model']
            or prior.get('end_step') != unit['start_step']
            or receipt.get('cumulative_model_step') != unit['start_step']
            or receipt.get('runtime_revision_sha256') != revision
            or receipt.get('identity') != expected_identity):
        raise ValueError('Accepted same-model predecessor identity required')
    provider = receipt.get('provider', {})
    if (type(provider.get('kernel_id')) is not int or provider['kernel_id'] <= 0
            or type(provider.get('version')) is not int or provider['version'] <= 0
            or not isinstance(provider.get('ref'), str)
            or not provider['ref'].startswith('lotus30/')):
        raise ValueError('Exact accepted provider/version required')
    for value in (provider.get('notebook_sha256'), receipt.get('archive_sha256')):
        if (not isinstance(value,str) or len(value)!=64
                or any(c not in '0123456789abcdef' for c in value)):
            raise ValueError('Accepted notebook/archive evidence hashes required')
    if type(receipt.get('archive_bytes')) is not int or receipt['archive_bytes']<=0:
        raise ValueError('Accepted archive byte count required')
    if (capsule_path.stat().st_size != receipt.get('capsule_bytes')
            or sha(capsule_path) != receipt.get('capsule_sha256')):
        raise ValueError('Predecessor capsule bytes differ')
    return dict(unit_id=unit['restore_from'], capsule=str(capsule_path),
                capsule_sha256=receipt['capsule_sha256'],
                source_acceptance_sha256=sha(receipt_path))


def resolve(input_root, unit, revision, pinned):
    """Locate only exact pinned bytes; no latest-path or self-declared hash fallback."""
    if unit['fresh_initialization']:
        if pinned is not None:
            raise ValueError('Fresh model forbids predecessor pin')
        return None
    if not isinstance(pinned, dict):
        raise ValueError('Predecessor must be pinned before notebook preparation')
    root = Path(input_root)
    def exact(name, key, size=None):
        candidates = [p for p in root.rglob(name) if p.is_file()
                      and (size is None or p.stat().st_size == size)
                      and sha(p) == pinned[key]]
        if len(candidates) != 1:
            raise ValueError('Missing or ambiguous pinned predecessor ' + name)
        return candidates[0]
    receipt = exact('B1_PREDECESSOR_ACCEPTANCE.json', 'receipt_sha256')
    capsule = exact('state.pt', 'capsule_sha256', pinned['capsule_bytes'])
    result = bind(receipt, capsule, unit, revision)
    if read(receipt)['provider'] != pinned['provider']:
        raise ValueError('Predecessor provider/version differs from frozen pin')
    return result
