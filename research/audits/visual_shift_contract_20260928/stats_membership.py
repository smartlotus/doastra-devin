"""Stage01 (L1-A00-P) statistics-membership resolver.

Answers task step 8 without assuming the answer: it separates

  * which IDs the frozen bundle fitted its state/action statistics on,
  * which IDs each of the six training jobs actually consumed,
  * whether any of those IDs appear in a held-out validation role,
  * and how large the numerical difference is between the 24-ID and 40-ID statistic.

Images are handled separately because their "statistics" are fixed constants, not estimates.
Read-only over every input; writes only STATS_MEMBERSHIP.csv into the report directory.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve()
RUN = ROOT / 'runs/l1_visual_shift_bba838ac665e'
BUNDLE_PATH = ROOT / 'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json'

import numpy as np  # noqa: E402


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


bundle = read_json(BUNDLE_PATH)
config_v1 = read_json(ROOT / 'configs/generalization/l1_visual_shift_v1.json')
jobs = read_json(RUN / 'manifests/TRAINING_JOBS.json')
n9_audit_path = ROOT / 'runs/n9_spatial_response_5703c375964a/TRAINING_SUPPORT_AUDIT.json'
n9_audit = read_json(n9_audit_path) if n9_audit_path.is_file() else None

train_ids = list(bundle['train_ids'])
validation_ids = list(bundle['validation_ids'])
catalog = bundle['catalog']
declared = list(config_v1['data']['training_ids'])

# --- recompute the fitted statistics for both candidate scopes --------------------------------------
def fit(ids, key):
    arrays = [np.load(Path(catalog[i]['cache']) / f'{key}.npy', mmap_mode='r') for i in ids]
    stacked = np.concatenate(arrays).astype(np.float64)
    return {'mean': stacked.mean(0).tolist(), 'std': np.maximum(stacked.std(0), 1e-6).tolist(),
            'min': stacked.min(0).tolist(), 'max': stacked.max(0).tolist(),
            'rows': int(stacked.shape[0])}


scopes = {'bundle_train_40': sorted(train_ids), 'declared_job_ids_24': sorted(declared)}
recomputed = {}
for label, ids in scopes.items():
    recomputed[label] = {'ids': len(ids),
                         'observation.state': fit(ids, 'joint_state'),
                         'action': fit(ids, 'action_xy')}

recorded_state = np.asarray(bundle['stats']['observation.state']['mean'], dtype=np.float64)
recorded_action = np.asarray(bundle['stats']['action']['mean'], dtype=np.float64)
scope_delta = {}
for feature, recorded in (('observation.state', recorded_state), ('action', recorded_action)):
    for label in scopes:
        recomputed_mean = np.asarray(recomputed[label][feature]['mean'], dtype=np.float64)
        scope_delta[f'{feature}/{label}'] = {
            'recorded_in_bundle': recorded.tolist(),
            'recomputed_from_this_scope': recomputed_mean.tolist(),
            'max_abs_difference': float(np.abs(recomputed_mean - recorded).max()),
            'reproduces_the_recorded_statistic': bool(np.allclose(recomputed_mean, recorded, atol=1e-9)),
        }

# --- membership rows -------------------------------------------------------------------------------
extra_ids = sorted(set(train_ids) - set(declared))
rows = []


def cell_counts(ids):
    counts = {}
    for identity in ids:
        counts[catalog[identity]['cell']] = counts.get(catalog[identity]['cell'], 0) + 1
    return counts


rows.append({'scope': 'bundle.train_ids', 'role': 'statistics were fitted on this scope',
             'count': len(train_ids), 'cells': json.dumps(cell_counts(train_ids)),
             'split': 'train', 'in_declared_24': '',
             'note': 'prepare_bundle concatenates every train row before computing mean/std'})
rows.append({'scope': 'config.data.training_ids', 'role': 'declared per-job training pool',
             'count': len(declared), 'cells': json.dumps(cell_counts(declared)),
             'split': 'train', 'in_declared_24': 'yes',
             'note': 'each of the six manifests lists exactly these IDs in `ids`'})
rows.append({'scope': 'bundle.validation_ids', 'role': 'held-out validation inside the bundle',
             'count': len(validation_ids), 'cells': json.dumps(cell_counts(validation_ids)),
             'split': 'validation', 'in_declared_24': 'no' if not set(validation_ids) & set(declared) else 'YES',
             'note': 'validation_l1 uses only the home-cell subset selected by validation_cells'})
rows.append({'scope': 'train_minus_declared', 'role': 'extra training-pool information',
             'count': len(extra_ids), 'cells': json.dumps(cell_counts(extra_ids)),
             'split': 'train', 'in_declared_24': 'no',
             'note': 'contribute to the shared normalizer but were never sampled as examples by '
                    'these six jobs'})

# Leakage questions, answered as set operations rather than asserted.
rows.append({'scope': 'declared_and_validation_intersection', 'role': 'test-leakage check',
             'count': len(set(declared) & set(validation_ids)), 'cells': '', 'split': '',
             'in_declared_24': '', 'note': 'a declared training ID that is also a validation ID '
                                          'would be leakage; zero is the expected value'})
rows.append({'scope': 'extra_and_validation_intersection', 'role': 'test-leakage check',
             'count': len(set(extra_ids) & set(validation_ids)), 'cells': '', 'split': '',
             'in_declared_24': '', 'note': 'same test applied to the extra pool'})
rows.append({'scope': 'train_validation_seed_overlap', 'role': 'split-disjointness check',
             'count': len({catalog[i]['seed'] for i in train_ids}
                          & {catalog[i]['seed'] for i in validation_ids}),
             'cells': '', 'split': '', 'in_declared_24': '',
             'note': 'prepare_bundle raises on a nonzero overlap, so this is re-verified not trusted'})
rows.append({'scope': 'image_statistics', 'role': 'fixed constants, not fitted from any ID',
             'count': 0, 'cells': 'cam_top;cam_side', 'split': '', 'in_declared_24': '',
             'note': 'ImageNet mean/std written literally in student_data.prepare_bundle; therefore '
                     'assertion D cannot hold for the visual features in the form it is written'})

with (OUT / 'STATS_MEMBERSHIP.csv').open('w', newline='', encoding='utf-8-sig') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

per_job = []
for job in jobs:
    manifest = read_json(ROOT / job['run'] / 'manifest.json')
    per_job.append({'model_id': job['id'], 'arm': job['arm'],
                    'optimizer_seed': job['optimizer_seed'],
                    'manifest_ids_count': len(manifest['ids']),
                    'manifest_ids_equal_declared': sorted(manifest['ids']) == sorted(declared),
                    'manifest_validation_ids': len(manifest['validation_ids']),
                    'validation_id_cells': json.dumps(
                        sorted({catalog[i]['cell'] for i in manifest['validation_ids']})),
                    'ids_all_in_bundle_train_split': all(i in set(train_ids) for i in manifest['ids']),
                    'ids_intersect_validation': bool(set(manifest['ids']) & set(validation_ids))})

n9_summary = None
if n9_audit is not None:
    n9_summary = {'schema': n9_audit.get('schema'), 'keys': sorted(n9_audit)}
    for key in ('verdict', 'selected_ids', 'training_ids', 'counts', 'pool', 'cells'):
        if key in n9_audit:
            value = n9_audit[key]
            n9_summary[key] = value if not isinstance(value, list) else len(value)

payload = {
    'schema': 'l1-contract-audit-stats-membership-v1',
    'computed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
    'bundle_recorded_statistics': bundle['stats'],
    'recomputed_statistics_by_scope': recomputed,
    'scope_vs_recorded_mean': scope_delta,
    'declared_ids_equal_a_subset_of_bundle_train': set(declared) <= set(train_ids),
    'extra_pool_ids': extra_ids,
    'per_job_membership': per_job,
    'n9_training_support_audit': n9_summary,
    'bundle_calibration_note': bundle['calibration'],
}
(OUT / 'STATS_MEMBERSHIP_DETAIL.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')

print(json.dumps({
    'bundle_train': len(train_ids), 'declared': len(declared), 'extra_pool': len(extra_ids),
    'declared_is_subset_of_train': set(declared) <= set(train_ids),
    'declared_intersect_validation': len(set(declared) & set(validation_ids)),
    'extra_intersect_validation': len(set(extra_ids) & set(validation_ids)),
    'train_validation_seed_overlap': len({catalog[i]['seed'] for i in train_ids}
                                         & {catalog[i]['seed'] for i in validation_ids}),
    '40_scope_reproduces_recorded_action_mean':
        scope_delta['action/bundle_train_40']['reproduces_the_recorded_statistic'],
    '24_scope_reproduces_recorded_action_mean':
        scope_delta['action/declared_job_ids_24']['reproduces_the_recorded_statistic'],
    'action_mean_abs_delta_24_vs_40': scope_delta['action/declared_job_ids_24']['max_abs_difference'],
    'all_jobs_use_exactly_the_declared_ids': all(r['manifest_ids_equal_declared'] for r in per_job),
}, indent=2))
