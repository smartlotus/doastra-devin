"""N6 prepare: register the full expert pool and build the coverage bundles.

Why this exists: `src/spatial/student_data.py` pins `CELLS` to the five
registered calibration cells, so the 198 accepted expert episodes covering
object/joint/±10/±40 units have never entered any training set. This module
re-implements *only* the cell-selection rule; caching, statistics and bundle
schema are the verified originals (`student_data._cache`,
`student_data.prepare_bundle` semantics, schema `student-data-v1`).

Frozen selection rules (outcome-blind, fixed before any training):
  * COV13  : the 13 cells home, target_x/y_±20, object_x/y_±20, joint_x/y_±20,
             4 earliest train-split episodes per cell by sorted id  -> 52 episodes.
  * TGT5F  : the 5 registered cells, every train-split episode
             (home 24 + 4 cells x 6)                                -> 48 episodes.
  * TGT5S  : the 5 registered cells, 4 earliest per cell            -> 20 episodes.
COV13 vs TGT5F isolates cell coverage at near-matched volume; TGT5F vs TGT5S
isolates volume at fixed coverage.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from spatial.core import inside, read_json, write_json, file_hash, digest
from spatial.student_data import DATASET, _cache

CELLS5 = ("home", "target_x_m020", "target_x_p020", "target_y_m020", "target_y_p020")
CELLS13 = CELLS5 + ("object_x_m020", "object_x_p020", "object_y_m020", "object_y_p020",
                    "joint_x_m020", "joint_x_p020", "joint_y_m020", "joint_y_p020")

ARMS = {
    # arm -> (cells, per-cell cap or None for "all")
    'cov13': (CELLS13, 4),
    'tgt5f': (CELLS5, None),
    'tgt5s': (CELLS5, 4),
}


def arm_selection(obj, arm):
    """Deterministic, outcome-blind episode selection for one arm."""
    cells, cap = ARMS[arm]
    train, valid = [], []
    for cell in cells:
        rows = sorted((r for r in obj['episodes'] if r['split'] == 'train' and r['cell'] == cell),
                      key=lambda r: r['id'])
        if not rows:
            raise ValueError(f'No train episodes for cell {cell}')
        train.extend(rows if cap is None else rows[:cap])
        vrows = sorted((r for r in obj['episodes'] if r['split'] == 'validation' and r['cell'] == cell),
                       key=lambda r: r['id'])
        if vrows:
            valid.append(vrows[0])
    return train, valid


def build(out, arm, dataset=DATASET):
    out = inside(ROOT, out)
    out.mkdir(parents=True, exist_ok=True)
    dataset = inside(ROOT, dataset)
    obj = read_json(dataset)
    if obj['source'] != 'simulation_expert':
        raise ValueError('Wrong data source')
    terminal = read_json(dataset.parent / 'terminal.json')
    if terminal['dataset_sha256'] != file_hash(dataset):
        raise ValueError('Expert manifest drift')
    if read_json(dataset.parent / 'gate.json')['verdict'] != 'PASS':
        raise ValueError('Expert gate not PASS')
    train, valid = arm_selection(obj, arm)
    if {r['seed'] for r in train} & {r['seed'] for r in valid}:
        raise ValueError('split leakage')
    if any(r['cell'] not in CELLS13 for r in train + valid):
        raise ValueError('Arm selection produced an unregistered cell')
    catalog = {}
    for row in train + valid:
        path = _cache(row)
        catalog[row['id']] = {'id': row['id'], 'cell': row['cell'], 'split': row['split'],
                              'seed': row['seed'], 'frames': row['frames'], 'cache': str(path),
                              'cache_hash': file_hash(path / 'cache.json'),
                              'source_sha256': row['sha256']}
    stats = {}
    for feature, key in (('observation.state', 'joint_state'), ('action', 'action_xy')):
        arrays = [np.load(Path(catalog[r['id']]['cache']) / (key + '.npy'), mmap_mode='r') for r in train]
        x = np.concatenate(arrays).astype(np.float64)
        stats[feature] = {'mean': x.mean(0).tolist(), 'std': np.maximum(x.std(0), 1e-6).tolist(),
                          'min': x.min(0).tolist(), 'max': x.max(0).tolist()}
    # Shared ImageNet image preprocessing, not estimated from held-out visual frames.
    for key in ('cam_top', 'cam_side'):
        stats['observation.images.' + key] = {'mean': [[[.485]], [[.456]], [[.406]]],
                                              'std': [[[.229]], [[.224]], [[.225]]]}
    bundle = {'schema': 'student-data-v1', 'dataset': str(dataset),
              'dataset_hash': file_hash(dataset),
              'train_ids': [r['id'] for r in train], 'validation_ids': [r['id'] for r in valid],
              'catalog': catalog, 'stats': stats,
              'calibration': f'n6 arm {arm}: ' + ('13 coverage cells, 4 per cell' if arm == 'cov13'
                             else '5 registered cells, all' if arm == 'tgt5f'
                             else '5 registered cells, 4 per cell')}
    path = out / f'bundle_{arm}.json'
    if path.exists():
        if read_json(path) != bundle:
            raise ValueError(f'Frozen data bundle changed: {path}')
    else:
        write_json(path, bundle)
    summary = {'arm': arm, 'cells': len({r['cell'] for r in train}), 'train': len(train),
               'validation': len(valid), 'frames': sum(r['frames'] for r in train),
               'train_ids': [r['id'] for r in train], 'bundle': str(path),
               'bundle_sha256': file_hash(path)}
    write_json(out / f'arm_{arm}.json', summary, overwrite=(out / f'arm_{arm}.json').exists())
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT / 'runs/n6_prepare')
    ap.add_argument('--arm', choices=sorted(ARMS))
    a = ap.parse_args()
    arms = [a.arm] if a.arm else sorted(ARMS)
    for arm in arms:
        print(json_dump(build(a.out, arm)))


def json_dump(summary):
    import json
    slim = {k: v for k, v in summary.items() if k != 'train_ids'}
    slim['train_ids'] = f"{len(summary['train_ids'])} ids"
    return json.dumps(slim, indent=1)


if __name__ == '__main__':
    main()
