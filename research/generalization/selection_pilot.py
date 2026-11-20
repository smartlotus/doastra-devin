"""P2 selection-pilot protocol pieces: exact-size selection over one shared candidate pool.

Offline preparation only. This module freezes the equal-size selection contract of the first
demonstration-selection pilot (three arms, three independent cohorts) and checks pool provenance,
feasibility and quota equality. It compiles no training jobs and collects nothing: the end-to-end
coordinator is a later work package that follows the frozen statistical design.
"""
from __future__ import annotations

import random

from .contracts import digest

SCHEMA = 'post-n9-selection-pilot-v1'
ARMS = ('balanced', 'raw_failure', 'paired_risk')
SHIFTED_CONDITIONS = ('joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020')
TRAINING_SET_SIZE = 24
HOME_SLOTS = 8
SHIFTED_SLOTS = 16
MIN_PER_SHIFTED = 1
MAX_PER_SHIFTED = 8
CANDIDATES_PER_CONDITION = 8


def n9_window():
    return (91000, 91099)


def validate_selection_design(cfg, occupied=()):
    if cfg.get('schema') != SCHEMA or cfg.get('status') != 'DESIGN_ONLY_NOT_LAUNCHABLE':
        raise ValueError('only the nonlaunchable selection-pilot draft schema is supported')
    if cfg.get('execution_enabled') is not False:
        raise ValueError('the draft never enables execution')
    cohorts = cfg['cohorts']
    if len(cohorts) != 3 or len(set(cohorts)) != 3:
        raise ValueError('the pilot registers exactly three independent cohorts')
    if set(cfg['arms']) != set(ARMS):
        raise ValueError(f'arms must be exactly {sorted(ARMS)}')
    candidates = cfg['candidate_conditions']
    if sorted(candidates) != sorted(SHIFTED_CONDITIONS):
        raise ValueError('candidate conditions are home plus the four signed joint-20mm directions')
    if cfg['training']['set_size'] != TRAINING_SET_SIZE or cfg['training']['home_slots'] != HOME_SLOTS \
            or cfg['training']['shifted_slots'] != SHIFTED_SLOTS:
        raise ValueError('equal-size arms take 24 demonstrations: 8 home and 16 shifted')
    if cfg['training']['min_per_shifted'] != MIN_PER_SHIFTED or cfg['training']['max_per_shifted'] != MAX_PER_SHIFTED:
        raise ValueError('shifted capacity contract is one minimum and eight maximum per condition')
    generation = cfg['candidate_generation']
    if generation['attempts_per_condition'] != 16 or generation['total_attempts'] != 80:
        raise ValueError('the registered generation allowance is 16 attempts per condition, 80 per cohort')
    if generation['minimum_qualifying_per_condition'] != CANDIDATES_PER_CONDITION:
        raise ValueError('a cohort is infeasible below eight qualifying demonstrations per condition')
    teachers = cfg['teachers']
    if len(teachers) != 2 or len({t['checkpoint_id'] for t in teachers}) != 2 \
            or any(not t.get('policy') == 'act' for t in teachers):
        raise ValueError('score teachers are exactly the two fixed N9 ACT checkpoints, aggregated equally')
    if cfg['teachers_aggregation'] != 'conservative_mean':
        raise ValueError('teacher aggregation is conservative until a variant is separately frozen')
    seeds = cfg['optimizer_seeds']
    if len(seeds) != 2 or len(set(seeds)) != 2:
        raise ValueError('each arm trains on both optimizer seeds within every cohort')
    windows = cfg['seed_windows']
    if set(windows) != {'collection', 'validation', 'evaluation'}:
        raise ValueError('collection, validation and evaluation windows must all be registered')
    for name, window in windows.items():
        if len(window) != 2 or any(type(v) is not int for v in window) or window[1] < window[0]:
            raise ValueError(f'invalid {name} window')
    names = sorted(windows)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            if max(windows[first][0], windows[second][0]) <= min(windows[first][1], windows[second][1]):
                raise ValueError(f'seed leakage between {first} and {second}')
    n9_start, n9_end = n9_window()
    for name, window in windows.items():
        if max(window[0], n9_start) <= min(window[1], n9_end):
            raise ValueError(f'{name} window overlaps the spent N9 window; outcomes already used')
    for source in occupied:
        for name, window in windows.items():
            if max(window[0], source['start']) <= min(window[1], source['end']):
                raise ValueError(f'{name} overlaps occupied window {source["source"]}')
    evaluation = cfg['evaluation']
    if sorted(evaluation['conditions']) != sorted(['home'] + list(SHIFTED_CONDITIONS)):
        raise ValueError('evaluation covers home plus the four trained joint conditions')
    models = 3 * 3 * 2
    if evaluation['resets_per_condition'] * 5 * models != evaluation['total_episodes']:
        raise ValueError('evaluation episode total must follow from 18 models x 5 conditions x resets')
    budget = cfg['budget']
    if budget['total_active_hours_cap'] <= 0 or budget['expert_generation_share_cap'] > budget['total_active_hours_cap']:
        raise ValueError('budget caps must be positive and the expert share bounded')
    if cfg.get('checkpoint_rule') != 'registered_offline_validation_rule_not_test_performance':
        raise ValueError('checkpoints are never selected by test outcomes')
    return cfg


def pool_provenance(pool_rows, cohort, design):
    """Every attempted trajectory stays in the ledger; qualifying coverage gates feasibility."""
    attempts, accepted_ids = [], set()
    seen = set()
    per_condition = {name: [] for name in ['home'] + sorted(design['candidate_conditions'])}
    for row in pool_rows:
        if row['cohort'] != cohort:
            continue
        if row['id'] in seen:
            raise ValueError(f'duplicate attempt identity in the pool: {row["id"]}')
        seen.add(row['id'])
        if row['source'] != 'simulation_expert' or type(row['accepted']) is not bool:
            raise ValueError('attempt provenance and quality status must be explicit')
        attempts.append(row)
        if row['accepted']:
            accepted_ids.add(row['id'])
            per_condition[row['cell']].append(row)
    for name, rows in per_condition.items():
        rows.sort(key=lambda r: (r['seed'], r['id']))
        if len(rows) < CANDIDATES_PER_CONDITION:
            raise ValueError(f'INFEASIBLE cohort {cohort}: {name} supplied {len(rows)} qualifying '
                             f'demonstrations below the registered minimum; stop the data gate, report '
                             'coverage and revise the protocol before any student training')
    candidates = {name: [r['id'] for r in rows[:CANDIDATES_PER_CONDITION]]
                  for name, rows in per_condition.items()}
    return {'schema': 'post-n9-pool-provenance-v1', 'research_track': 'L1', 'cohort': cohort,
            'attempts': len(attempts), 'accepted': len(accepted_ids),
            'rejected': len(attempts) - len(accepted_ids),
            'pool_identity': digest(sorted(attempts, key=lambda r: r['id'])),
            'candidate_view': candidates,
            'candidate_rule': f'first {CANDIDATES_PER_CONDITION} qualifying attempts in frozen (seed, id) order',
            'no_refill': 'an infeasible cell stops the cohort gate; no refill, discard or easier seed'}


def _per_condition_seed(design_seed, cohort, arm, condition):
    return int(digest([design_seed, cohort, arm, condition])[:16], 16)


def select_members(pool_rows, cohort, arm, design, quota_vector=None, occupied=()):
    """Equal-size membership for one arm: 8 home plus 16 shifted under the capacity contract.

    balanced draws an equal 4-per-condition share; the score arms consume a quota vector produced
    from the aggregated teacher scores. Within-condition picks are deterministic under the frozen
    selection seed. Every arm gets the same candidate view of the same shared pool.
    """
    validate_selection_design(design, occupied)
    if arm not in ARMS:
        raise ValueError('unknown selection arm')
    provenance = pool_provenance(pool_rows, cohort, design)
    candidates = provenance['candidate_view']
    rng_home = _per_condition_seed(design['selection_seed'], cohort, arm, 'home')
    home = sorted(random.Random(rng_home).sample(candidates['home'], HOME_SLOTS))
    shifted = []
    if arm == 'balanced':
        shares = {name: SHIFTED_SLOTS // len(SHIFTED_CONDITIONS) for name in sorted(SHIFTED_CONDITIONS)}
    else:
        if not quota_vector:
            raise ValueError('score arms require the aggregated-teacher quota vector')
        quotas = {k: v for k, v in quota_vector.items() if k in SHIFTED_CONDITIONS}
        if set(quotas) != set(SHIFTED_CONDITIONS) or sum(quotas.values()) != SHIFTED_SLOTS:
            raise ValueError('quota vector must cover all shifted conditions and sum to 16')
        if any(q < MIN_PER_SHIFTED or q > MAX_PER_SHIFTED for q in quotas.values()):
            raise ValueError('quota vector violates the per-condition capacity contract')
        shares = quotas
    for name in sorted(shares):
        seed = _per_condition_seed(design['selection_seed'], cohort, arm, name)
        shifted += sorted(random.Random(seed).sample(candidates[name], shares[name]))
    members = sorted(home + shifted)
    if len(members) != TRAINING_SET_SIZE or len(set(members)) != TRAINING_SET_SIZE:
        raise ValueError('selection did not produce the exact registered training-set size')
    counts = {name: sum(1 for mid in shifted if mid in set(candidates[name])) for name in shares}
    if any(count < MIN_PER_SHIFTED or count > MAX_PER_SHIFTED for count in counts.values()):
        raise ValueError('selected membership violates the per-condition capacity contract')
    return {'schema': 'post-n9-arm-selection-v1', 'research_track': 'L1',
            'status': 'DESIGN_ONLY_NOT_LAUNCHABLE', 'execution_enabled': False,
            'cohort': cohort, 'arm': arm, 'pool_identity': provenance['pool_identity'],
            'quota_vector': {name: shares[name] for name in sorted(shares)},
            'home_members': home, 'shifted_members': shifted, 'members': members,
            'per_condition_counts': counts,
            'equal_size_check': {'total': len(members), 'home': len(home), 'shifted': len(shifted),
                                 'min_per_shifted_met': all(c >= MIN_PER_SHIFTED for c in counts.values()),
                                 'max_per_shifted_met': all(c <= MAX_PER_SHIFTED for c in counts.values())},
            'selection_rule': 'deterministic under the frozen selection seed; the candidate view is the '
                              'first eight qualifying attempts per condition, never the best-looking',
            'limits': 'Selection is prepared, not evaluated; no efficacy claim precedes the trained matrix.'}


def compile_pilot_plan(cfg, occupied=()):
    """Design-only compilation: the job matrix shape and its costs, with execution disabled."""
    validate_selection_design(cfg, occupied)
    models = len(cfg['cohorts']) * len(cfg['arms']) * len(cfg['optimizer_seeds'])
    evaluation = cfg['evaluation']
    return {'schema': 'post-n9-selection-plan-v1', 'research_track': 'L1',
            'status': 'DESIGN_ONLY_NOT_LAUNCHABLE', 'execution_enabled': False,
            'design_digest': digest(cfg), 'training_runs': models,
            'training_updates_total': models * cfg['training']['updates'],
            'evaluation_episodes': evaluation['total_episodes'],
            'candidate_attempts_total': len(cfg['cohorts']) * cfg['candidate_generation']['total_attempts'],
            'budget': cfg['budget'],
            'limits': ['Pool reuse across arms is a paired-design convenience, not free data for a deployable selector.',
                       'Three development cohorts decide compute allocation, not method efficacy or novelty.',
                       'The end-to-end coordinator follows the frozen statistical design as a separate work package.']}
