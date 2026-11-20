"""Prove the reused P02 arms still behave identically under the current controller source.

P03 runs only the two new single-factor conditions and reuses P02's recorded baseline/hold/align
for the same four models and same ten paired states. That reuse is only legitimate if the existing
branches did not drift, so every P02 hold/align trace is rebuilt through the current controller and
compared action-by-action, with the recomputed override count checked against the recorded episode table.
"""
import csv
import json
import numpy as np

from manipulation_lab.storage import ROOT, inside, read_json, write_json, file_hash, digest
from manipulation_lab.placement_feedback import verify_feedback_trace

PLAN_PATH = ROOT / 'configs/cubeplace_placement_20261010/PLAN.json'
OPERATION = ROOT / '.runtime/control/operations/20261010_140459_placement_4e85dc1b'
OUTPUT = ROOT / 'reports/placement_ablation_preparation_20261010/REUSED_ARM_EQUIVALENCE.json'
REUSED_MODES = ('baseline', 'hold', 'align')


def p02_reanalysis():
    """The refactor must reproduce the committed P02 verdict field for field.

    Only the keys added for the ablation may differ; every shared number, interval and the
    development_signal decision have to come out identical, otherwise this edit would be
    silently re-judging an already recorded cycle.
    """
    from manipulation_lab.horizon_runtime import PLACEMENT_PLAN_PATH, load_plan
    from manipulation_lab.placement_results import analyze
    plan = load_plan(PLACEMENT_PLAN_PATH)
    committed = read_json(OPERATION / 'results/RESULTS.json')
    fresh = analyze(plan)
    differences = []
    for key, before in committed.items():
        if key == 'rates':
            continue  # compared field-by-field below so the added reuse marker does not mask a real change
        after = fresh[key]
        if before != after:
            differences.append({'field': key, 'committed': before, 'refactored': after})
    for key, row in committed['rates'].items():
        rebuilt = {k: fresh['rates'][key][k] for k in row}
        if rebuilt != row:
            differences.append({'field': f'rates/{key}', 'committed': row, 'refactored': rebuilt})
    sample = next(iter(committed['rates'].values()))
    added = {'top_level': sorted(set(fresh) - set(committed)),
             'per_unit': sorted(set(next(iter(fresh['rates'].values()))) - set(sample))}
    if differences:
        raise ValueError('refactored analyzer changed the recorded P02 verdict: ' + json.dumps(differences, default=str)[:600])
    return {'episodes_compared': len(committed['rates']), 'committed_fields': len(committed),
            'development_signal_unchanged': fresh['development_signal'] == committed['development_signal'],
            'only_new_fields': added}


def main():
    plan = read_json(PLAN_PATH)['payload']
    behaviour = read_json(OPERATION / 'results/BEHAVIOR.json')
    recorded = {}
    with (OPERATION / 'results/EPISODES.csv').open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            recorded[(row['unit'], int(row['seed']))] = int(float(row['overrides']))
    units = {u['id']: u for u in plan['units']}
    results = []
    for unit_id in sorted(behaviour):
        mode = units[unit_id]['feedback']['mode']
        if mode not in REUSED_MODES:
            continue
        for episode in behaviour[unit_id]['episodes']:
            blob = np.load(inside(episode['trace_path']), allow_pickle=True)
            overrides = verify_feedback_trace(blob, {'placement_feedback': units[unit_id]['feedback'], 'spec': plan['task_spec']})
            expected = recorded[(unit_id, episode['seed'])]
            if overrides != expected:
                raise ValueError(f'rebuilt override count drifted for {unit_id}/{episode["seed"]}: {overrides} != {expected}')
            results.append({'unit': unit_id, 'mode': mode, 'seed': episode['seed'], 'overrides': int(overrides),
                            'actions_reproduced_within_1e-12': True, 'recorded_overrides': expected})
    by_mode = {}
    for r in results:
        bucket = by_mode.setdefault(r['mode'], {'episodes': 0, 'overrides': 0})
        bucket['episodes'] += 1
        bucket['overrides'] += r['overrides']
    payload = {'schema': 'cubeplace-reused-arm-equivalence-v1', 'status': 'PASS',
        'source_controller_sha256': file_hash(ROOT / 'src/manipulation_lab/placement_feedback.py'),
        'p02_plan_sha256': digest(plan), 'p02_operation': str(inside(OPERATION)),
        'p02_results_manifest_sha256': file_hash(inside(OPERATION) / 'results/RESULTS_MANIFEST.json'),
        'episodes_replayed': len(results), 'by_mode': by_mode,
        'p02_reanalysis_under_refactored_analyzer': p02_reanalysis(),
        'tolerance': 'rtol=0 atol=1e-12 per action component plus exact trigger/release-candidate flags',
        'meaning': 'Every recorded baseline/hold/align action is reproduced by the current controller source and the '
                   'refactored analyzer still returns the committed P02 verdict, so P03 may compare its two new '
                   'conditions against the P02 records for these same models and states.'}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT, payload, replace=True)
    print(f"PASS: {len(results)} reused P02 episodes replayed action-for-action; P02 verdict reproduced: "
          f"{payload['p02_reanalysis_under_refactored_analyzer']['development_signal_unchanged']}")


if __name__ == '__main__':
    main()
