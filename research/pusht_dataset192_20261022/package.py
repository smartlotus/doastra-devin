"""Finalize a real exported data directory using the existing portable readers.

This never creates arrays, source-qualification claims, or provider receipts.
The caller supplies independently audited arrays and original source evidence.
"""
import copy
from pathlib import Path

from research.pusht_act_pool_20261021.portable_unit.manifest import (
    atomic, digest, read, sha, verify,
)
from research.pusht_act_pool_20261021.portable_unit.dataset_adapter import (
    validate_selection, check_stats,
)
from research.pusht_act_pool_20261021.portable_unit.pool_provenance import validate_pool_sources
from .admission import selection

SUCCESS = 'PASS_FULL192_AUDIT_PORTABLE96_BASE24_STATS'
SELECTION_ASSET = 'data/SELECTION_24_96.json'


def finalize(root, experiment, collection_contract_id):
    root = Path(root)
    data = root / 'data'
    exported = read(data / 'DATASET_DIGEST.json')
    attempts = read(data / 'ATTEMPT_MANIFEST.json')
    chosen = read(root / SELECTION_ASSET)
    pool = read(data / 'POOL_ADMISSION.json')
    inputs = read(data / 'ADMISSION_INPUTS.json')
    if (inputs['collection_contract_id'] != collection_contract_id
            or inputs['records'] != attempts['units']
            or selection(inputs['records'], inputs['audits'], inputs['admission_context']) != chosen):
        raise ValueError('Full192 audit and actual selection binding differs')
    if (exported['schema'] != 'pusht-amended192-audited-arrays-v1'
            or attempts['registered'] != 192 or len(attempts['units']) != 192
            or not chosen.get('complete_new32_verified')
            or pool['pool_contract_id'] != exported['contract_id']):
        raise ValueError('Completed192 export and explicit source pool required')
    # Check the exporter's original inventory before adding the portable prefix.
    for asset in exported['assets']:
        path = data / asset['relative_path']
        if path.stat().st_size != asset['size_bytes'] or sha(path) != asset['sha256']:
            raise ValueError('Exported array/evidence changed: '+asset['relative_path'])
    episodes = copy.deepcopy(read(data / 'EPISODES.json'))
    for episode in episodes:
        for key, value in episode['arrays'].items():
            episode['arrays'][key] = 'data/' + value
        for key in ('provenance_asset', 'timestamps'):
            episode[key] = 'data/' + episode[key]
    stats_file = read(data / 'BASE24_STATS.json')
    if stats_file['fit_roots'] != chosen['small_roots']:
        raise ValueError('Statistics fitting roots differ from base24')
    assets = []
    for path in sorted(data.rglob('*')):
        if path.is_symlink():
            raise ValueError('Symlink in exported data')
        if path.is_file():
            assets.append(dict(relative_path=path.relative_to(root).as_posix(),
                               size_bytes=path.stat().st_size, sha256=sha(path)))
    manifest = dict(schema='doastra.round2.portable.v1', line_id='mainline_pusht',
        experiment=copy.deepcopy(experiment), episodes=episodes, stats=stats_file['stats'],
        assets=assets, data=dict(pool_admission_asset='data/POOL_ADMISSION.json',
            pool_contract_id=pool['pool_contract_id'],
            small_episode_ids=[str(x) for x in chosen['small_roots']],
            large_episode_ids=[str(x) for x in chosen['large_roots']],
            normalization_fit_ids=[str(x) for x in chosen['small_roots']],
            normalization_sha256=digest(stats_file['stats']),
            selection_asset=SELECTION_ASSET))
    manifest['contract_id'] = digest(manifest)
    # Real readers run before any successful admission receipt is published.
    verify(root, manifest)
    validate_selection(manifest, root)
    check_stats(root, manifest)
    validate_pool_sources(root, manifest)
    atomic(root / 'manifest.json', manifest)
    receipt = dict(status=SUCCESS, registered=192, new_attempted=32,
        new_raw_audited=32, old_raw_audited=112, selected=96, base=24,
        selection_asset=SELECTION_ASSET, selection_sha256=sha(root / SELECTION_ASSET),
        pool_contract_id=pool['pool_contract_id'], collection_contract_id=collection_contract_id,
        manifest_sha256=sha(root / 'manifest.json'),
        normalization_sha256=manifest['data']['normalization_sha256'],
        formal_training_started=False, provider_delivery_verified=False)
    atomic(root / 'ADMISSION_RECEIPT.json', receipt)
    return receipt
