"""Cohort separation, fixed data selection and design-only experiment plans."""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def read_json(path):
    path=Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('research inputs must stay inside doastraforgpt')
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_new(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('output must stay inside doastraforgpt')
    content = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        handle.write(content)


def positive_int(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(f'{label} must be a positive integer')


def seed_windows(design):
    windows = design['seed_windows']
    if set(windows) != {'collection', 'development', 'confirmation'}:
        raise ValueError('separate collection/development/confirmation windows are required')
    for role, window in windows.items():
        if len(window) != 2 or any(type(v) is not int or v < 0 for v in window) or window[1] < window[0]:
            raise ValueError(f'invalid {role} seed window')
    for a, first in windows.items():
        for b, second in windows.items():
            if a < b and max(first[0], second[0]) <= min(first[1], second[1]):
                raise ValueError(f'seed leakage between {a} and {b}')
    return windows


def validate_design(design, occupied=()):
    if design.get('schema') != 'generalization-design-v1' or design.get('status') != 'DESIGN_ONLY_NOT_LAUNCHABLE':
        raise ValueError('only a design-only protocol is supported')
    if design.get('execution_enabled') is not False:
        raise ValueError('this toolkit never enables execution')
    windows = seed_windows(design)
    for source in occupied:
        for role, window in windows.items():
            if max(window[0], source['start']) <= min(window[1], source['end']):
                raise ValueError(f'{role} overlaps {source["source"]}')
    for field in ('cohorts', 'optimizer_seeds', 'allocations'):
        values = design[field]
        if not values or len(values) != len(set(values)):
            raise ValueError(f'{field} must be nonempty and unique')
    if any(type(s) is not int or s < 0 for s in design['optimizer_seeds']):
        raise ValueError('optimizer seeds must be nonnegative integers')
    if type(design['selection_seed']) is not int or design['selection_seed'] < 0:
        raise ValueError('selection seed must be a nonnegative integer independent of optimizer seeds')
    if not set(design['allocations']) <= {'home_only', 'balanced', 'random'}:
        raise ValueError('unknown baseline allocation')
    pool = design['candidate_pool']
    if 'home' not in pool or len(pool) != 5:
        raise ValueError('this pilot requires home and four registered training cells')
    for count in pool.values():
        positive_int(count, 'candidate count')
    positive_int(design['demos_per_model'], 'demonstration count')
    if 'balanced' in design['allocations'] and design['demos_per_model'] % len(pool):
        raise ValueError('balanced count must divide over training cells')
    if pool['home'] < design['demos_per_model'] and 'home_only' in design['allocations']:
        raise ValueError('home candidates cannot satisfy the home-only budget')
    if any(count < design['demos_per_model']//len(pool) for count in pool.values()) and 'balanced' in design['allocations']:
        raise ValueError('a training cell cannot satisfy balanced allocation')
    conditions = design['evaluation_conditions']
    ids = [c['id'] for c in conditions]
    if len(ids) != len(set(ids)) or 'home' not in ids:
        raise ValueError('evaluation conditions must be unique and include home')
    for condition in conditions:
        if condition['role'] not in ('home', 'shifted'):
            raise ValueError('evaluation role must be home or shifted')
        delta=condition['delta']
        if len(delta)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in delta):
            raise ValueError('finite metre-valued planar offsets are required')
        if math.hypot(*delta)>.15:
            raise ValueError('offset exceeds the implementation envelope; feasibility is still unaudited')
        if condition['id']=='home' and (delta!=[0.,0.] or condition['role']!='home'):
            raise ValueError('home must have zero offset')
    analysis=design['analysis']
    primary=analysis['primary_conditions']
    contrast=analysis['primary_contrast']
    if (not primary or len(primary)!=len(set(primary)) or not set(primary)<=set(ids)-{'home'}
            or contrast['candidate']==contrast['baseline']
            or not {contrast['candidate'],contrast['baseline']}<=set(design['allocations'])):
        raise ValueError('primary estimand and contrast must be registered in the design')
    for key in ('updates', 'resets_per_condition'):
        positive_int(design[key], key)
    dev = windows['development']
    if design['resets_per_condition'] > dev[1]-dev[0]+1:
        raise ValueError('development evaluation count exceeds its registered window')
    if design['normalization_source']['split'] != 'train' or not design['normalization_source']['identity']:
        raise ValueError('normalization must have a named train-only source')
    return design


def audit_catalog(rows):
    """Metadata integrity only; source hashes are compared for reuse, not rehashed on disk."""
    ids, content = set(), set()
    seed_owners = defaultdict(set)
    counts = Counter()
    for row in rows:
        for key in ('id', 'sha256', 'cohort', 'cell', 'seed', 'split', 'source', 'accepted'):
            if key not in row:
                raise ValueError(f'catalog row missing {key}')
        if row['id'] in ids or row['sha256'] in content:
            raise ValueError('duplicate demonstration identity or source content')
        if (len(row['sha256']) != 64 or any(c not in '0123456789abcdef' for c in row['sha256'])):
            raise ValueError('invalid source SHA256')
        if type(row['seed']) is not int or row['seed'] < 0:
            raise ValueError('invalid demonstration reset seed')
        if row['source'] != 'simulation_expert' or type(row['accepted']) is not bool:
            raise ValueError('source and quality status must be explicit')
        if row['split'] not in ('train', 'validation', 'confirmation'):
            raise ValueError('unknown data split')
        ids.add(row['id']); content.add(row['sha256'])
        seed_owners[row['seed']].add((row['cohort'], row['split']))
        counts[row['cohort'], row['split'], row['cell']] += 1
    if any(len(owners) != 1 for owners in seed_owners.values()):
        raise ValueError('a reset seed crosses cohorts or train/held-out splits')
    return {'schema': 'generalization-catalog-audit-v1', 'research_track': 'L1',
            'verdict': 'METADATA_PASS', 'rows': len(rows), 'cohorts': sorted({r['cohort'] for r in rows}),
            'counts': [{'cohort': c, 'split': s, 'cell': k, 'count': n}
                       for (c,s,k),n in sorted(counts.items())],
            'limits': 'Metadata audit only; no trajectory rehash, quality replay or independent-collection proof.'}


def select_members(rows, design, cohort, allocation):
    audit_catalog(rows)
    pool = [r for r in rows if r['cohort'] == cohort and r['split'] == 'train' and r['accepted']]
    counts = Counter(r['cell'] for r in pool)
    if dict(counts) != design['candidate_pool']:
        raise ValueError(f'{cohort}: exact qualified candidate membership is incomplete or excessive')
    seed = int(digest([design['selection_seed'], cohort, allocation])[:16], 16)
    rng = random.Random(seed)
    if allocation == 'home_only':
        pool = [r for r in pool if r['cell'] == 'home']
    if allocation == 'balanced':
        selected = []
        for cell in sorted(design['candidate_pool']):
            part = sorted(r['id'] for r in pool if r['cell'] == cell)
            selected += rng.sample(part, design['demos_per_model']//len(design['candidate_pool']))
    elif allocation in ('home_only', 'random'):
        selected = rng.sample(sorted(r['id'] for r in pool), design['demos_per_model'])
    else:
        raise ValueError('unknown allocation')
    return sorted(selected)


def compile_plan(design, rows=None, occupied=()):
    validate_design(design, occupied)
    if rows is not None:
        audit_catalog(rows)
        actual = {r['cohort'] for r in rows}
        if actual != set(design['cohorts']):
            raise ValueError('catalog cohorts differ from the design')
        collection = design['seed_windows']['collection']
        for row in rows:
            if not collection[0] <= row['seed'] <= collection[1]:
                raise ValueError('demonstration seed is outside the collection window')
    identity = digest(design)
    source_hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sorted(Path(__file__).parent.glob('*.py'))}
    implementation = digest(source_hashes)
    by_id = {row['id']: row for row in rows} if rows is not None else {}
    jobs = []
    for cohort in design['cohorts']:
        for allocation in design['allocations']:
            selected = select_members(rows, design, cohort, allocation) if rows is not None else None
            membership = digest([by_id[key] for key in selected]) if selected is not None else None
            for seed in design['optimizer_seeds']:
                jobs.append({'id': digest([identity, implementation, cohort, allocation, seed, membership])[:20], 'cohort': cohort,
                             'allocation': allocation, 'optimizer_seed': seed,
                             'demonstration_ids': selected, 'membership_digest': membership,
                             'updates': design['updates'],
                             'evaluation_split': 'development', 'conditions': design['evaluation_conditions'],
                             'reset_start': design['seed_windows']['development'][0],
                             'reset_count': design['resets_per_condition']})
    return {'schema': 'generalization-compiled-design-v2', 'research_track': 'L1', 'status': 'DESIGN_ONLY_NOT_LAUNCHABLE',
            'design_digest': identity, 'execution_enabled': False, 'training_jobs': jobs,
            'implementation_digest': implementation, 'source_hashes': source_hashes,
            'catalog_digest': digest(sorted(rows,key=lambda row:row['id'])) if rows is not None else None,
            'data_membership_bound': rows is not None,
            'counts': {'training_runs': len(jobs), 'optimizer_updates': len(jobs)*design['updates'],
                       'evaluation_episodes': len(jobs)*len(design['evaluation_conditions'])*design['resets_per_condition'],
                       'required_accepted_candidates': len(design['cohorts'])*sum(design['candidate_pool'].values())},
            'limitations': ['No collection, training or rollout adapter is executed by this plan.',
                            'Seed windows are proposals until the project-wide source audit is complete.',
                            'Three independent cohorts define a pilot, not a powered confirmation.']}
