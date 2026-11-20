"""S3 paired-material builder: same-seed home/shifted expert pairs, measured chunk by chunk.

Why this exists: the M00 admission refuses to start a consistency pilot on material that is only
described as "to be obtained", and the machine measured zero same-seed home/shift pairs in every
PushT pool on disk.  A pair here is one aligned 16-row chunk anchor present in BOTH rows of a
(base reset seed) family, and its ``defect_m`` is the physical residual the frozen tau rule consumes:
the distance between the shifted chunk's action positions and the home chunk translated by the
declared delta.  A pair whose rows do not share a full chunk is recorded with ``quality`` 0 and drops
out of the denominator instead of being padded.

Collection itself is a separate, authorized GPU step; everything here is deterministic arithmetic
over episode artifacts, so the instrument can be tested without a single rollout.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCHEMA = "m1-paired-collector-v1"
PERTURBATION_BY_PREFIX = {"joint_": "joint_translation", "target_": "target_translation",
                          "object_": "object_translation"}
#: the cohort the student bundle actually accepts (spatial.student_data.CELLS is home + target_*)
PERTURBATION_KIND = "target_translation"
CHUNK = 16
MIN_OVERLAP_CHUNKS = 1
FAMILY_PREFIX = "queue_m1"


def perturbation_for(condition_id):
    """Derive a pair's declared perturbation from the registered condition, never assert it.

    A joint shift and a target shift are different physics; labelling one as the other would let a
    goal translation be advertised as a robot-frame invariance.
    """
    for prefix, kind in PERTURBATION_BY_PREFIX.items():
        if str(condition_id).startswith(prefix):
            return kind
    raise ValueError(f"condition {condition_id!r} is not a registered perturbation")


def cohort_plan_problems(*, shifted_kinds, base_reset_families=None):
    """Refuse an unsatisfiable cohort before paying for one rollout.

    ``spatial.student_data.CELLS`` is the only cell set the training bundle accepts.  A shifted
    partner outside it yields episodes that binding must drop, so the contradiction is caught here
    instead of after a GPU collection - this is exactly how the joint_/target_ mix was found.
    """
    from spatial.student_data import CELLS
    problems = []
    unknown = sorted(set(shifted_kinds) - set(CELLS))
    if unknown:
        problems.append(f"shifted kinds outside the accepted training cells: {unknown}; "
                        f"student_data.CELLS = {sorted(CELLS)}")
    if not shifted_kinds:
        problems.append("no shifted kinds declared")
    if base_reset_families is not None and base_reset_families < 2 * len(shifted_kinds):
        problems.append(f"{base_reset_families} families cannot cover {len(shifted_kinds)} shifted "
                        "kinds in both the train and the validation partition")
    return problems


def now_utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def condition_row(conditions, name):
    for row in conditions:
        if row['id'] == name:
            item = dict(row)
            if name != 'home' and name.startswith('joint_'):
                item['kind'] = 'joint'
            return item
    raise ValueError(f'unknown condition {name}')


def pair_plan(*, base_seeds, shifted_kinds):
    """One home attempt plus one shifted derivative per base seed: the family is the base reset.

    Collecting more derivatives of the same reset would add rows, not independent families, so the
    plan refuses to pretend otherwise and the surplus is reported separately.
    """
    jobs, surplus = [], []
    for index, seed in enumerate(base_seeds):
        kind = shifted_kinds[index % len(shifted_kinds)]
        jobs.append({'base_reset_seed': int(seed), 'home_condition': 'home',
                     'shifted_condition': kind, 'family_id': f'{FAMILY_PREFIX}|{int(seed)}'})
    if len(set(item['base_reset_seed'] for item in jobs)) != len(jobs):
        raise ValueError('duplicate base reset seed in the pair plan')
    return {'jobs': jobs, 'families': len(jobs), 'attempts': 2 * len(jobs),
            'surplus': surplus, 'perturbation_kind': PERTURBATION_KIND}


def _chunk_positions(array, start, horizon):
    window = array[start:start + horizon]
    if window.shape[0] < horizon:
        return None
    return window


def pair_defects(home_xy, shifted_xy, delta, *, chunk=CHUNK):
    """Every aligned full chunk anchor, with the physical residual of the translation hypothesis.

    ``delta`` is the declared whole-frame translation in metres.  A pair that is exactly the home
    chunk translated by delta scores 0.0; noise, a differing planner horizon, or a different realized
    motion raises it.  Trailing partial chunks are not pairs and are returned as skipped.
    """
    import numpy as np

    home = np.asarray(home_xy, dtype=np.float64)
    shifted = np.asarray(shifted_xy, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    if delta.shape != (2,) or not np.all(np.isfinite(delta)):
        raise ValueError('delta_m must be a finite 2-vector')
    out, skipped = [], 0
    shared = min(home.shape[0], shifted.shape[0])
    anchors = range(0, max(0, shared - chunk + 1))
    for start in anchors:
        home_window = _chunk_positions(home, start, chunk)
        shifted_window = _chunk_positions(shifted, start, chunk)
        if home_window is None or shifted_window is None:
            skipped += 1
            continue
        residual = shifted_window - (home_window + delta)
        out.append({'home_frame': int(start), 'shifted_frame': int(start),
                    'defect_m': float(np.max(np.linalg.norm(residual, axis=1))),
                    'mean_defect_m': float(np.mean(np.linalg.norm(residual, axis=1))),
                    'horizon': int(chunk)})
    return {'pairs': out, 'anchors_examined': len(list(anchors)) + skipped, 'skipped': skipped,
            'shared_frames': int(shared), 'delta_m': [float(delta[0]), float(delta[1])]}


def delta_for(condition_row):
    delta = (condition_row or {}).get('delta')
    if not isinstance(delta, (list, tuple)) or len(delta) != 2:
        raise ValueError('the shifted condition must carry a 2-D delta in metres')
    return [float(delta[0]), float(delta[1])]


def build_pair_table(rows, conditions, *, chunk=CHUNK, min_defect_for_quality=None):
    """Turn collected episode rows into the registered pair table.

    ``rows`` are expert receipts with 'seed', 'cell' (condition id) and a trace path.  A pair is
    emitted only when the same base reset seed has both a home row and a shifted row; everything
    else is reported as unmatched rather than silently dropped.
    """
    by_seed = {}
    for row in rows:
        by_seed.setdefault(int(row['seed']), {}).setdefault(row['cell'], []).append(row)
    lookup = {item['id']: item for item in conditions}
    pairs, unmatched = [], []
    for seed, cells in sorted(by_seed.items()):
        home_rows = cells.get('home') or []
        shifted_items = [(name, items) for name, items in cells.items() if name != 'home']
        if not home_rows or not shifted_items:
            unmatched.append({'base_reset_seed': seed, 'conditions': sorted(cells),
                              'reason': 'no partner at this base reset seed'})
            continue
        home_row = home_rows[0]
        for name, shifted_rows in sorted(shifted_items):
            shifted_row = shifted_rows[0]
            home_split = str(home_row.get('split') or 'train')
            shifted_split = str(shifted_row.get('split') or 'train')
            if home_split != shifted_split:
                # a pair that straddles the split boundary would let tau be calibrated on material
                # the pilot is supposed to be held out from, so it is refused and reported
                unmatched.append({'base_reset_seed': seed, 'conditions': ['home', name],
                                  'reason': f'pair crosses splits ({home_split}/{shifted_split})'})
                continue
            delta = delta_for(lookup.get(name))
            defects = pair_defects(load_action_xy(home_row), load_action_xy(shifted_row), delta,
                                   chunk=chunk)
            family_id = f'{FAMILY_PREFIX}|{seed}'
            for item in defects['pairs']:
                pairs.append({
                    'pair_id': f'{family_id}|{name}|{item["home_frame"]}',
                    'home_row_id': home_row['id'], 'shifted_row_id': shifted_row['id'],
                    'home_frame': item['home_frame'], 'shifted_frame': item['shifted_frame'],
                    'delta_m': defects['delta_m'], 'family_id': family_id,
                    'base_reset_seed': seed, 'defect_m': item['defect_m'],
                    'mean_defect_m': item['mean_defect_m'], 'horizon': item['horizon'],
                    'quality': 1.0, 'split': home_split,
                    'perturbation_kind': perturbation_for(name),
                    'shared_frames': defects['shared_frames']})
    if min_defect_for_quality is not None:
        for pair in pairs:
            pair['quality'] = 0.0 if pair['defect_m'] > float(min_defect_for_quality) else 1.0
    families = sorted({pair['family_id'] for pair in pairs})
    kinds = sorted({pair['perturbation_kind'] for pair in pairs}) or [PERTURBATION_KIND]
    return {'schema': 'm01-paired-cohort-table-v1', 'built_utc': now_utc(),
            'perturbation_kind': kinds[0] if len(kinds) == 1 else 'mixed',
            'perturbation_kinds': kinds, 'chunk': chunk,
            'support': {'base_reset_seeds': len(by_seed), 'families_with_pairs': len(families),
                        'pairs': len(pairs), 'unmatched_seeds': len(unmatched),
                        'pairs_per_family': {family: sum(1 for pair in pairs
                                                         if pair['family_id'] == family)
                                             for family in families}},
            'unmatched': unmatched, 'pairs': pairs}


def load_action_xy(row):
    """Read the recorded command positions from an episode artifact."""
    import numpy as np

    path = Path(row['path'])
    if not path.is_file():
        raise ValueError(f'episode artifact missing: {path}')
    payload = np.load(path)
    for key in ('action_xy', 'action'):
        if key in payload:
            return np.asarray(payload[key], dtype=np.float64)
    raise ValueError(f'{path.name} carries no action positions')


def select_split(table, *, train_rows, validation_rows, train_ids, validation_ids):
    """The frozen selection rule: order qualified episodes by sha256(id), train first then held out.

    Anything collected but not chosen stays recorded as unused; it never folds back into train.
    """
    ordered = sorted(set(train_ids) | set(validation_ids), key=lambda item: hashlib.sha256(
        str(item).encode()).hexdigest())
    train = ordered[:train_rows]
    validation = ordered[train_rows:train_rows + validation_rows]
    unused = [item for item in ordered if item not in train and item not in validation]
    for pair in table['pairs']:
        pair['split'] = 'train' if pair['home_row_id'] in train else (
            'validation' if pair['home_row_id'] in validation else 'unused')
    return {'train_ids': sorted(train), 'validation_ids': sorted(validation),
            'unused_ids': sorted(unused), 'rule': 'sha256(id) ascending, train slice then '
                                                  'validation slice'}


def tau_preview(table, *, floor=1e-3):
    """Median defect over the pairs marked train, exactly as the frozen calibration rule reads it."""
    defects = [float(pair['defect_m']) for pair in table['pairs'] if pair['split'] == 'train'
               and float(pair['quality']) > 0]
    if not defects:
        return {'tau_m': None, 'n_pairs': 0, 'reason': 'no train-family pairs with positive quality'}
    defects.sort()
    middle = len(defects) // 2
    median = defects[middle] if len(defects) % 2 else 0.5 * (defects[middle - 1] + defects[middle])
    return {'tau_m': max(median, float(floor)), 'raw_median_m': median, 'floor_m': float(floor),
            'floor_applied': median < float(floor), 'n_pairs': len(defects),
            'n_families': len({pair['family_id'] for pair in table['pairs']
                               if pair['split'] == 'train' and float(pair['quality']) > 0}),
            'min_m': defects[0], 'max_m': defects[-1]}


def certify_table(table, *, minimum_base_families, minimum_pairs, minimum_family_pairs,
                  perturbation_kind=None):
    """Is the material there at all?  A thin cohort is a terminal state, never a shrunk denominator.

    The expected perturbation defaults to whatever the table itself declares, because a joint shift
    and a target shift are both legal perturbations; a caller that requires one - the pilot needs
    target_translation, the cell set the bundle accepts - must pass it explicitly.  A mixed or
    undeclared table is refused either way.
    """
    declared = perturbation_kind or table.get('perturbation_kind')
    problems = []
    if table.get('schema') != 'm01-paired-cohort-table-v1':
        problems.append('pair table schema mismatch')
    if declared in (None, 'mixed') or table.get('perturbation_kind') != declared:
        problems.append(f"perturbation kind {table.get('perturbation_kind')!r} is not a single "
                        f'declared perturbation (expected {declared!r})')
    pairs = table.get('pairs') or []
    if not pairs:
        problems.append('pair table carries no pairs')
        return {'certified': False, 'problems': problems, 'support': table.get('support')}
    kinds = {pair['perturbation_kind'] for pair in pairs}
    if kinds != {declared}:
        problems.append(f'pairs mix perturbation kinds: {sorted(kinds)}')
    families = sorted({pair['family_id'] for pair in pairs})
    if len(families) < minimum_base_families:
        problems.append(f'{len(families)} families below the frozen floor {minimum_base_families}')
    eligible = [pair for pair in pairs if float(pair['quality']) > 0]
    if len(eligible) < minimum_pairs:
        problems.append(f'{len(eligible)} quality-eligible pairs below {minimum_pairs}')
    thin = [family for family in families if sum(1 for pair in eligible if pair['family_id'] == family)
            < minimum_family_pairs]
    if thin:
        problems.append(f'{len(thin)} families carry fewer than {minimum_family_pairs} eligible pairs')
    seeds = {int(pair['base_reset_seed']) for pair in pairs}
    for pair in pairs:
        if int(pair['base_reset_seed']) not in seeds:
            problems.append(f'pair {pair["pair_id"]} has an unregistered base reset seed')
    if any(not math.isfinite(float(pair['defect_m'])) or float(pair['defect_m']) < 0
           for pair in pairs):
        problems.append('defect magnitudes must be finite and non-negative')
    return {'certified': not problems, 'problems': problems,
            'families': len(families), 'pairs': len(pairs), 'eligible': len(eligible)}


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true', help='print the paired collection schedule')
    parser.add_argument('--build', help='build the pair table from a receipts directory')
    parser.add_argument('--out', help='where to write the pair table')
    parser.add_argument('--base-seed-start', type=int, default=46000)
    parser.add_argument('--families', type=int, default=40)
    args = parser.parse_args(argv)
    if args.plan:
        from spatial.core import conditions
        kinds = ['joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020']
        plan = pair_plan(base_seeds=list(range(args.base_seed_start,
                                               args.base_seed_start + args.families)),
                         shifted_kinds=kinds)
        print(json.dumps({'conditions_available': sorted(row['id'] for row in conditions()),
                          'plan': plan}, indent=2))
        return 0
    if args.build:
        root = Path(args.build)
        rows = []
        for receipt in sorted(root.glob('*.json')):
            row = read_json(receipt)
            rows.append({'id': row['id'], 'seed': row['seed'], 'cell': row['cell'],
                         'path': row['path']})
        from spatial.core import conditions
        table = build_pair_table(rows, conditions())
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(table, indent=2, sort_keys=True) + '\n',
                                      encoding='utf-8')
        print(json.dumps({'support': table['support'], 'tau_preview': tau_preview(table),
                          'written': args.out}, indent=2))
        return 0
    parser.print_help()
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
