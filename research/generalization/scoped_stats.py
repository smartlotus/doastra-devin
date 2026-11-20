"""Stage 02 package R2: statistics fitted on the exact declared training IDs.

The audit proved the frozen V1 bundle estimated ``observation.state`` and ``action`` from **all 40**
train IDs while every job declared **24**. `02_CURRENT_ASSIGNMENT_AFTER_AUDIT.md` keeps the 24-demo
regime, so this module builds a separate, digest-bound bundle whose statistics can only have come
from those 24 IDs.

It never modifies or replaces the historical 40-ID bundle.  The per-episode ``.npy`` caches are read
through their existing paths and their recorded hashes are re-verified before use, so an immutable
cache is reused rather than duplicated.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCOPED_SCHEMA = 'student-data-v3-scoped'
# Declared, not estimated: prepare_bundle writes these literally, so they are a fixed preprocessing
# convention and must not be reported as statistics fitted on 24 demonstrations.
FIXED_IMAGE_STATS = {'mean': [[[.485]], [[.456]], [[.406]]],
                     'std': [[[.229]], [[.224]], [[.225]]]}
IMAGE_KEYS = ('observation.images.cam_top', 'observation.images.cam_side')
FITTED_FEATURES = (('observation.state', 'joint_state'), ('action', 'action_xy'))
STD_FLOOR = 1e-6


def _read_json(path):
    import json
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def require_numeric_statistics(stats):
    """Refuse a statistics payload the learner cannot turn into tensors.

    `make_student` converts every entry of every feature's statistics into a float tensor, so a
    provenance note parked beside `mean`/`std` reaches `torch.tensor('some string')` and the job
    dies at its first execution rather than at freeze time.
    """
    def walk(payload, where):
        if isinstance(payload, (list, tuple)):
            for index, item in enumerate(payload):
                walk(item, f'{where}[{index}]')
        elif isinstance(payload, bool) or not isinstance(payload, (int, float)):
            raise ValueError(f'{where}: non-numeric statistic of type {type(payload).__name__}')

    for feature, values in stats.items():
        if not isinstance(values, dict):
            raise ValueError(f'{feature}: statistics must be a mapping of named values')
        for name, payload in values.items():
            walk(payload, f'{feature}.{name}')


def load_verified_cache(row, key):
    """Re-verify one immutable cache file, then read it."""
    import numpy as np
    from spatial.core import file_hash
    folder = Path(row['cache'])
    meta_path = folder / 'cache.json'
    if file_hash(meta_path) != row['cache_hash']:
        raise ValueError(f'cache metadata drift for {row["id"]}')
    meta = _read_json(meta_path)
    if meta['source'] != row['source_sha256']:
        raise ValueError(f'cache source identity for {row["id"]}')
    path = folder / (key + '.npy')
    if sha256(path) != meta['files'][key + '.npy']:
        raise ValueError(f'cache file corruption {row["id"]}/{key}')
    return np.load(path, mmap_mode='r')


def fit_statistics(rows, key):
    import numpy as np
    arrays = [np.asarray(load_verified_cache(row, key))[:row['frames']] for row in rows]
    stacked = np.concatenate(arrays).astype(np.float64)
    if stacked.shape[0] == 0:
        raise ValueError('empty fitting scope')
    return {'mean': stacked.mean(0).tolist(),
            'std': np.maximum(stacked.std(0), STD_FLOOR).tolist(),
            'min': stacked.min(0).tolist(),
            'max': stacked.max(0).tolist(),
            'observations': int(stacked.shape[0])}


def build_scoped_bundle(source_bundle, ids, out_path, overwrite=False):
    """Write a bundle whose fitted statistics come from exactly `ids`.

    Raises on any attempt to smuggle a validation or held-out ID into the fitting scope, and refuses
    to overwrite an existing bundle unless `overwrite` is set explicitly.
    """
    import json
    from spatial.core import digest
    source = Path(source_bundle)
    base = _read_json(source)
    ids = sorted(set(str(i) for i in ids))
    if not ids:
        raise ValueError('a fitting scope is required')
    unknown = [i for i in ids if i not in base['catalog']]
    if unknown:
        raise ValueError(f'IDs absent from the source catalog: {unknown[:3]}')
    held_out = [i for i in ids if base['catalog'][i]['split'] != 'train']
    if held_out:
        raise ValueError(f'refusing a non-train ID in the fitting scope: {held_out[:3]}')

    train_rows = [base['catalog'][i] for i in ids]
    validation_ids = sorted(base['validation_ids'])
    overlap = set(ids) & set(validation_ids)
    if overlap:
        raise ValueError(f'fitting scope intersects the held-out set: {sorted(overlap)[:3]}')
    seeds_train = {base['catalog'][i]['seed'] for i in ids}
    seeds_validation = {base['catalog'][i]['seed'] for i in validation_ids}
    if seeds_train & seeds_validation:
        raise ValueError('episode-seed leakage between the fitting scope and validation')

    stats = {}
    observations = {}
    estimation = {}
    for feature, key in FITTED_FEATURES:
        fitted = fit_statistics(train_rows, key)
        observations[feature] = fitted.pop('observations')
        estimation[feature] = 'fitted on the bound scope only'
        stats[feature] = fitted
    for key in IMAGE_KEYS:
        stats[key] = {'mean': FIXED_IMAGE_STATS['mean'], 'std': FIXED_IMAGE_STATS['std']}
        estimation[key] = 'fixed declared constants, not fitted'
    require_numeric_statistics(stats)

    catalog = {}
    for identity in ids + validation_ids:
        row = base['catalog'][identity]
        catalog[identity] = dict(row)

    bundle = {'schema': SCOPED_SCHEMA,
              'source': {'bundle': str(source), 'bundle_sha256': sha256(source),
                         'dataset': base.get('dataset'), 'dataset_hash': base.get('dataset_hash'),
                         'source_train_ids': len(base['train_ids']),
                         'excluded_train_ids': sorted(set(base['train_ids']) - set(ids))},
              'fitting_ids': ids, 'validation_ids': validation_ids, 'catalog': catalog,
              'train_ids': ids, 'stats': stats,
              'observations_per_feature': observations,
              'stats_estimation': estimation,
              'image_constants': {'fixed': True, 'values': FIXED_IMAGE_STATS},
              'calibration': (f'state and action statistics fitted on exactly these '
                              f'{len(ids)} declared training IDs; visual mean/std are declared '
                              'constants; no validation or excluded episode contributes'),
              'contract': digest({'schema': SCOPED_SCHEMA, 'ids': ids, 'stats': stats,
                                  'source_bundle_sha256': sha256(source)})}
    path = Path(out_path)
    if path.exists() and not overwrite:
        existing = _read_json(path)
        if existing != bundle:
            raise ValueError(f'a different scoped bundle already exists at {path}')
        return path, bundle
    if path.exists() and overwrite:
        raise ValueError(f'refusing silent overwrite of {path}; delete it deliberately first')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle, indent=2) + '\n', encoding='utf-8')
    return path, bundle


def verify_scoped_bundle(path):
    """Re-fit from the bound IDs and compare to what the bundle claims."""
    bundle = _read_json(path)
    if bundle['schema'] != SCOPED_SCHEMA:
        raise ValueError('not a scoped v3 bundle')
    if sha256(bundle['source']['bundle']) != bundle['source']['bundle_sha256']:
        raise ValueError('source bundle hash drift')
    if sorted(bundle['train_ids']) != bundle['fitting_ids']:
        raise ValueError('the declared fitting scope does not equal train_ids')
    rows = [bundle['catalog'][i] for i in bundle['fitting_ids']]
    report = {}
    for feature, key in FITTED_FEATURES:
        refit = fit_statistics(rows, key)
        claimed = bundle['stats'][feature]
        same = all(refit[stat] == claimed[stat] for stat in ('mean', 'std', 'min', 'max'))
        report[feature] = {'refit_matches_claim': same,
                           'observations': refit['observations'],
                           'claimed_observations': bundle['observations_per_feature'].get(feature)}
        if not same:
            raise ValueError(f'statistics for {feature} do not reproduce from the bound IDs')
    for key in IMAGE_KEYS:
        if bundle['stats'][key]['mean'] != FIXED_IMAGE_STATS['mean']:
            raise ValueError(f'{key} image constants drifted')
        report[key] = {'fixed_constants': True,
                       'estimation': bundle.get('stats_estimation', {}).get(
                           key, bundle['stats'][key].get('estimation', 'unstated'))}
    overlap = set(bundle['fitting_ids']) & set(bundle['validation_ids'])
    if overlap:
        raise ValueError('bound scope overlaps held-out IDs')
    return {'verdict': 'PASS', 'fitting_ids': len(bundle['fitting_ids']),
            'validation_ids': len(bundle['validation_ids']),
            'excluded_from_scope': len(bundle['source']['excluded_train_ids']),
            'features': report, 'bundle_contract': bundle['contract']}
