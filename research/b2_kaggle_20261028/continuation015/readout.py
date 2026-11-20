"""Read returned HOLD006 artifacts; no worker, provider, model or native import.

This reports the registered teacher timing comparison, never student learning.
Provider collection/source verification remains the original Root lifecycle's job.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.b2_kaggle_20261026 import predicate_core as core

PLAN = ROOT / 'reports/b2_kaggle_20261026/hold005/PLAN.json'
PLAN_SHA = 'cf482c94759577e768dfc69db37801c0e7c5acd4aa13c8188aba276f091ff920'
FREEZE_SHA = '035bdd35cf02dbf687e1dc8fcbe79434612e4f41d442f6f7f0e0e29fad10f4d1'
CORE_SHA = '5c69062ed5cd658bcec8b8f35d9a28f2234ab727943539c1b80850841bf56d64'
REQUIRED = {'trace.npz', 'episode.json', 'manifest.json', 'INITIAL.json',
            'PROPOSALS.jsonl', 'ACCEPTED_STEPS.jsonl'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def source_plan():
    if sha(PLAN) != PLAN_SHA or sha(core.__file__) != CORE_SHA:
        raise ValueError('ORIGINAL_PLAN_OR_PREDICATE_DRIFT')
    return read(PLAN)


def lines(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def unit_readout(directory, unit, identity, plan):
    """Verify commits and recompute from Truth NPZ and accepted-state JSON.

    Only Truth arrays are decoded, without materializing RGB observations.
    """
    commit = read(directory/'COMMITTED.json')
    if (commit['unit'] != unit or commit['identity'] != identity
            or commit.get('synthetic') is not False
            or set(commit['files']) not in (REQUIRED, REQUIRED-{'ACCEPTED_STEPS.jsonl'})):
        raise ValueError('EXACT_NATIVE_UNIT_COMMIT_REQUIRED')
    for name, digest in commit['files'].items():
        if sha(directory/name) != digest:
            raise ValueError('COMMITTED_BYTES_DRIFT:'+name)
    initial = read(directory/'INITIAL.json')
    reference = next(x['initial_state_reference'] for x in plan['inputs'] if x['root'] == unit['root'])
    if initial != reference or commit['initial'] != initial:
        raise ValueError('PAIRED_INITIAL_STATE_DRIFT')
    episode, manifest = read(directory/'episode.json'), read(directory/'manifest.json')
    encoded_identity = (json.dumps(identity, sort_keys=True, allow_nan=False)+'\n').encode()
    if (manifest['identity'] != {'spec': plan['task_spec'], 'render': True, 'source': 'simulation_expert'}
            or manifest['identity_hash'] != hashlib.sha256(encoded_identity).hexdigest()
            or episode['identity'] != manifest['identity_hash'] or episode['unit'] != unit
            or episode.get('synthetic') is not False or episode['source'] != 'simulation_expert'
            or episode['trace_sha256'] != commit['files']['trace.npz']):
        raise ValueError('EPISODE_SOURCE_IDENTITY')
    steps = lines(directory/'ACCEPTED_STEPS.jsonl') if 'ACCEPTED_STEPS.jsonl' in commit['files'] else []
    proposals = lines(directory/'PROPOSALS.jsonl')
    n = episode['steps']
    if type(n) is not int or n != len(steps) or not 0 <= n <= 240 or len(proposals) not in (n, n+1):
        raise ValueError('ACCEPTED_AND_PROPOSED_COUNT')
    arrays = {k: [] for k in (*core.FIELDS, 'time')}
    hold_ticks = 0
    previous = None
    for index, (step, proposal) in enumerate(zip(steps, proposals), 1):
        before, after = step['before'], step['after']
        if (step['accepted_step'] != index or proposal['accepted_before'] != index-1
                or any(step[k] != proposal[k] for k in ('action', 'phase_before', 'phase_after_query', 'target_before', 'before'))
                or (previous is not None and before != previous)):
            raise ValueError('ACCEPTED_CLOCK_OR_PROPOSAL_SEQUENCE')
        action = step['action']
        if (len(action) != 4 or any(type(x) not in (int, float) or not math.isfinite(x) or abs(x)>1 for x in action)):
            raise ValueError('ACTION_RANGE')
        for k in arrays:
            if index == 1:
                arrays[k].append(before[k])
            arrays[k].append(after[k])
        if index == 1 and any(before[k] != initial[k] for k in ('object_pose', 'goal_pose', 'ee_pose', 'time')):
            raise ValueError('INITIAL_TRACE_DISAGREEMENT')
        if step['phase_before'] == 'b2_stationary_hold5':
            hold_ticks += 1
            if (unit['arm'] != 'stationary_hold5' or action != [0,0,0,1]
                    or step['target_before'] != step['target_after'] or hold_ticks > 5):
                raise ValueError('FROZEN_HOLD_INTERVENTION_DRIFT')
        previous = after
    truth = core.load_truth(directory/'trace.npz')
    if (any(truth[k][0] != initial[k] for k in ('object_pose','goal_pose','ee_pose','time'))
            or (n and truth != arrays)):
        raise ValueError('NPZ_ACCEPTED_JSON_DISAGREEMENT')
    diag = core.predicates(truth, n, plan['task_spec'])
    if (diag['status'] != 'VALID' or diag != episode['predicate']
            or (steps and diag != steps[-1]['predicate']) or type(episode['success']) is not bool
            or episode['success'] != diag['full_success']):
        raise ValueError('FROZEN_PREDICATE_DISAGREEMENT')
    termination = episode['termination']
    if ((termination == 'success') != episode['success'] or termination not in ('success','timeout','policy_failure')
            or (termination == 'timeout' and n != 240)
            or (len(proposals) == n+1 and (termination != 'policy_failure' or proposals[-1]['accepted_before'] != n))):
        raise ValueError('ORIGINAL_TERMINATION_DISAGREEMENT')
    return dict(unit=unit, status='COMMITTED_NATIVE_JSON_RECOMPUTED', accepted_controls=n,
                stable_lift5=diag['stable_lift5'], full_place=diag['full_success'],
                max_lift_ready_streak=diag['max_lift_ready_streak'],
                first_lift5_frame=diag['first_lift5_frame'], hold_accepted_ticks=hold_ticks,
                termination=termination, unit_commit_sha256=sha(directory/'COMMITTED.json'))


def contrast(rows, plan):
    pairs = []
    for original in plan['inputs']:
        arms = {row['unit']['arm']:row for row in rows if row['unit']['root'] == original['root']}
        control, treatment = arms['original_place'], arms['stationary_hold5']
        valid = all(x['status']=='COMMITTED_NATIVE_JSON_RECOMPUTED' for x in arms.values())
        pairs.append(dict(root=original['root'], technically_complete=valid,
            stable_lift5_difference=int(treatment['stable_lift5'])-int(control['stable_lift5']) if valid else 'UNKNOWN',
            original_place_regression=control['full_place'] and not treatment['full_place'] if valid else 'UNKNOWN'))
    valid = [p for p in pairs if p['technically_complete']]
    observed_sum = sum(p['stable_lift5_difference'] for p in valid)
    missing = 4-len(valid)
    return dict(paired_roots_denominator=4, pairs=pairs, complete_pairs=len(valid),
        full_denominator_difference=observed_sum/4 if not missing else 'UNKNOWN',
        full_denominator_bounds=[(observed_sum-missing)/4, (observed_sum+missing)/4],
        directional_support=observed_sum>0 and not any(p['original_place_regression'] for p in valid) if not missing else 'UNKNOWN',
        scope='EXPOSED_DEVELOPMENT_TEACHER_TIMING_ONLY_NO_STUDENT_OR_GENERALIZATION_CLAIM')


def analyze(run):
    plan = source_plan()
    run = Path(run).resolve()
    opened = read(run/'OPENED.json')
    identity = opened['identity']
    binding = read(run/'EXECUTION_BINDING.json')
    if (identity['mode'] != 'native' or identity['plan_sha256'] != PLAN_SHA or identity['freeze_sha256'] != FREEZE_SHA
            or identity['binding_sha256'] != sha(run/'EXECUTION_BINDING.json')
            or binding['status'] != 'LAUNCH_ADMITTED' or binding['run'] != identity['run']
            or binding['plan_sha256'] != PLAN_SHA or binding['freeze_sha256'] != FREEZE_SHA):
        raise ValueError('ORIGINAL_NATIVE_BINDING_REQUIRED')
    rows, seen_gap = [], False
    if (run/'units').exists() and set(p.name for p in (run/'units').iterdir())-set(u['unit_id'] for u in plan['units']):
        raise ValueError('UNREGISTERED_UNIT_NO_EXPANDED_SCOPE')
    for unit in plan['units']:
        directory = run/'units'/unit['unit_id']
        if (directory/'COMMITTED.json').exists():
            if seen_gap:
                raise ValueError('NONPREFIX_COMMIT')
            row = unit_readout(directory, unit, identity, plan)
        else:
            seen_gap = True
            row = dict(unit=unit, status='UNKNOWN_NO_REPLAY' if (directory/'OPENED.json').exists() else 'NOT_RUN',
                       stable_lift5='UNKNOWN', full_place='UNKNOWN')
        rows.append(row)
    batch = read(run/'COMMITTED.json') if (run/'COMMITTED.json').exists() else None
    if batch:
        if (seen_gap or batch.get('synthetic') is not False or batch['identity'] != identity
                or batch['units'] != plan['units'] or (run/'UNKNOWN.json').exists()
                or batch['unit_commits'] != {r['unit']['unit_id']:r['unit_commit_sha256'] for r in rows}):
            raise ValueError('EXACT_EIGHT_UNIT_BATCH_COMMIT')
    return dict(status='READ_ONLY_SCIENTIFIC_READOUT_NOT_PROVIDER_ACCEPTANCE',
        plan_sha256=PLAN_SHA, freeze_sha256=FREEZE_SHA, run_identity=identity,
        batch_commit_sha256=sha(run/'COMMITTED.json') if batch else None,
        unknown_record_sha256=sha(run/'UNKNOWN.json') if (run/'UNKNOWN.json').exists() else None,
        stop_preserved=(run/'STOP').exists(), units=rows, contrast=contrast(rows,plan),
        native_calls=0, model_calls=0, training_updates=0, provider_calls=0,
        original_npz_truth_decoded_rgb_not_materialized=True, provider_collection_and_release_not_inferred=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run), indent=2, allow_nan=False))
