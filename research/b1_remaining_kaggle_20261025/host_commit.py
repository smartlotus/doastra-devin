"""Prospective host-side byte commit; not scientific checkpoint acceptance."""
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import (
    atomic, read, sha, digest,
)

PARENT = '1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh'
TIER = 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
MODELS = {f'dose{dose}_seed{seed}' for seed in (886102, 886103) for dose in (30, 120)}


def expected(object_path, binding):
    required = {'runtime_revision_sha256', 'source_acceptance_sha256',
                'model_id', 'step', 'capsule_sha256', 'capsule_bytes'}
    if set(binding) != required or binding['model_id'] not in MODELS:
        raise ValueError('Explicit remaining-model binding required')
    if type(binding['step']) is not int or binding['step'] not in range(1000, 10001, 1000):
        raise ValueError('Exact original checkpoint boundary required')
    for key in ('runtime_revision_sha256', 'source_acceptance_sha256', 'capsule_sha256'):
        v = binding[key]
        if not isinstance(v, str) or len(v) != 64 or any(c not in '0123456789abcdef' for c in v):
            raise ValueError('Explicit hash binding required')
    p = Path(object_path)
    if (type(binding['capsule_bytes']) is not int or binding['capsule_bytes'] <= 0
            or p.stat().st_size != binding['capsule_bytes'] or sha(p) != binding['capsule_sha256']):
        raise ValueError('Capsule bytes differ')
    return dict(line='b1', parent_id=PARENT, generation='b1segment-'+digest(binding),
                tier=TIER, sha256=binding['capsule_sha256'], bytes=binding['capsule_bytes'])


def commit(store, namespace, object_path, binding, journal):
    """One durable host attempt. Existing attempts require reconciliation, not replay.

    Caller must separately verify source acceptance and scientific capsule fields.
    Store is the original bound Drive Store with its own stable-ID upload journal.
    """
    wanted = expected(object_path, binding)
    if namespace.get('line') != 'b1' or namespace.get('parent_id') != PARENT:
        raise ValueError('Original B1 namespace required')
    # One permanent exclusive claim per generation, shared across host journals.
    # A crash retains this claim; recovery is read-only, never an implicit retry.
    claims=Path(store.private)/'b1_segment_claims'
    claims.mkdir(parents=True,exist_ok=True)
    (claims/wanted['generation']).mkdir(exist_ok=False)
    provider_journal = Path(store.private)/'uploads'/('b1-'+wanted['generation']+'.json')
    if provider_journal.exists():
        raise ValueError('Existing stable provider attempt; reconcile without upload replay')
    journal = Path(journal)
    journal.mkdir(parents=True, exist_ok=False)
    atomic(journal/'INTENT.json', dict(binding=binding, expected=wanted))
    # Never renew/replay an ambiguous upload under a new generation.
    store.bind_namespace(namespace, 'b1')
    receipt = store.put(object_path, 'b1', wanted['generation'], wanted['sha256'], wanted['bytes'])
    if any(receipt.get(k) != v for k,v in wanted.items()) or not receipt.get('file_id'):
        raise ValueError('Original Store receipt differs; retain attempt')
    if expected(object_path, binding) != wanted:
        raise ValueError('Local capsule changed during publication')
    result = dict(status='HOST_BYTES_PROVIDER_VERIFIED_NOT_SCIENTIFIC_ACCEPTANCE',
                  binding=binding, provider=receipt, successor_admitted=False)
    atomic(journal/'COMMITTED.json', result)
    return result


def revalidate(store, object_path, binding, journal):
    """Read-only provider verification; never starts or repeats an upload."""
    wanted = expected(object_path, binding)
    intent = read(Path(journal)/'INTENT.json')
    saved = read(Path(journal)/'COMMITTED.json')
    if intent != dict(binding=binding, expected=wanted) or saved.get('binding') != binding:
        raise ValueError('Committed attempt binding differs')
    receipt = saved['provider']
    if any(receipt.get(k) != v for k,v in wanted.items()) or not receipt.get('file_id'):
        raise ValueError('Saved provider identity differs')
    meta = store.api.metadata(receipt['file_id'])
    if (wanted['parent_id'] not in meta.get('parents', [])
            or meta.get('appProperties', {}).get('sha256') != wanted['sha256']
            or meta.get('appProperties', {}).get('doastra_line') != 'b1'
            or int(meta.get('size', -1)) != wanted['bytes']):
        raise ValueError('Current provider namespace or object metadata differs')
    if store.api.verify_bytes(receipt['file_id'], wanted['sha256'], wanted['bytes']) != wanted['bytes']:
        raise ValueError('Provider readback differs')
    return saved
