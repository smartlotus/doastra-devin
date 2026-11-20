"""Validate actual source receipts against an explicit, hashed pool admission.

This checks evidence binding, not the scientific truth of an admission decision.
The approved source/equivalence decision must be supplied by the research owner.
"""
from pathlib import Path
from .manifest import inside, read, sha


def checksum(value):
    return (isinstance(value,str) and len(value)==64
            and all(c in '0123456789abcdef' for c in value))


def validate_pool_sources(root, manifest):
    inventory = {}
    for value in manifest['assets']:
        key = value['relative_path']
        if key in inventory:
            raise ValueError('Duplicate source evidence asset')
        inventory[key] = value

    def evidence(relative):
        if relative not in inventory:
            raise ValueError('Evidence absent from asset whitelist: '+relative)
        asset = inventory[relative]
        if root is None:
            path = Path(asset['source_locator'])
            if not path.is_absolute() or path.is_symlink():
                raise ValueError('Explicit regular absolute source locator required')
        else:
            path = inside(root, relative)
        if (not checksum(asset['sha256']) or not path.is_file()
                or path.stat().st_size != asset['size_bytes'] or sha(path) != asset['sha256']):
            raise ValueError('Changed source evidence: '+relative)
        return read(path)

    pool = evidence(manifest['data']['pool_admission_asset'])
    if (pool['schema'] != 'pusht.explicit-source-pool.v1' or pool['status'] != 'ACCEPTED'
            or pool['pool_contract_id'] != manifest['data']['pool_contract_id']
            or not checksum(pool['semantic_contract_sha256'])):
        raise ValueError('Explicit approved pool identity required')
    sources = {}
    for source in pool['sources']:
        key = source['source_contract']
        if not checksum(key) or key in sources:
            raise ValueError('Duplicate or malformed source contract')
        if (source['semantic_contract_sha256'] != pool['semantic_contract_sha256']
                or any(not checksum(source[field]) for field in
                       ('environment_sha256','production_assets_sha256','observation_contract_sha256'))):
            raise ValueError('Source semantics/environment/observation binding missing')
        qualification = evidence(source['qualification_asset'])
        if (qualification.get('status') != 'PASS' or qualification.get('source_contract') != key
                or qualification.get('binding') != {field:source[field] for field in
                    ('semantic_contract_sha256','environment_sha256','production_assets_sha256',
                     'observation_contract_sha256')}):
            raise ValueError('Actual source qualification binding differs')
        for reference in qualification.get('evidence_assets', []):
            evidence(reference)
        if not qualification.get('evidence_assets'):
            raise ValueError('Source qualification needs its original evidence assets')
        sources[key] = source
    if not sources:
        raise ValueError('Empty source pool')
    used = {row['source_contract'] for row in manifest['episodes']}
    if not used <= set(sources):
        raise ValueError('Episode source outside explicit pool')
    for row in manifest['episodes']:
        receipt = evidence(row['provenance_asset'])
        original, audit = receipt['row'], receipt['raw_audit']
        if receipt['pool_contract'] != pool['pool_contract_id']:
            raise ValueError('Episode receipt belongs to another pool')
        for field in ('root','condition','source_contract','initial_fingerprint','steps'):
            if original[field] != row[field]:
                raise ValueError('Original episode identity differs: '+field)
        if (original['status'] != 'QUALIFIED' or original['label_qualified'] is not True
                or audit['status'] != 'QUALIFIED_RAW_ADMISSION_PASS'
                or audit['root'] != row['root'] or audit['source_contract'] != row['source_contract']
                or audit['initial_fingerprint'] != row['initial_fingerprint']
                or audit['label_qualified'] is not True or audit['raw_hashes_verified'] is not True
                or not checksum(receipt['original_archive']['sha256'])):
            raise ValueError('Raw source admission/identity differs')
    return dict(source_contracts=sorted(used), pool_contract_id=pool['pool_contract_id'])
