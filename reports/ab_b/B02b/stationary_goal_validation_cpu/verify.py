"""Verify the frozen validation with independent scalar and pairwise calculations."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
WORK = ROOT / '.runtime/ab_b_local_20261110/stationary_goal_validation_cpu_001'


def read(name):
    return json.loads((WORK / name).read_bytes())


def classify(value, threshold):
    return 1 if value >= threshold else -1 if value <= -threshold else 0


def check_metrics(rows, field, expected):
    positive = [row[field] for row in rows if row['truth'] >= .001]
    negative = [row[field] for row in rows if row['truth'] < .001]
    auc = (sum((a > b) + .5 * (a == b) for a in positive for b in negative) / (len(positive) * len(negative))
           if positive and negative else None)
    counts = Counter((classify(row['truth'], .001), classify(row[field], 1.)) for row in rows)
    assert expected['auc'] == auc
    assert expected['evaluated'] == len(rows)
    assert expected['missed_positive'] == counts[1, 0] + counts[1, -1]
    assert expected['false_nonneutral'] == counts[0, 1] + counts[0, -1]
    assert expected['opposite_signs'] == counts[1, -1] + counts[-1, 1]
    assert expected['positive'] == len(positive)
    return dict(auc=auc, positive=len(positive), false_nonneutral=expected['false_nonneutral'])


def main():
    contract, packet, result, analysis = (read(name) for name in
        ('CONTRACT_001.json', 'INPUT_001.json', 'RESULT_001.json', 'ANALYSIS_001.json'))
    assert [row['root_id'] for row in contract['roster']] == [f'ncal-r{i:02d}' for i in range(2, 6)]
    assert not set(row['root_id'] for row in contract['roster']) & set(contract['excluded_readout_roots'])
    assert result['status'] == 'COMPLETE' and result['failure'] is None
    assert result['counts'] == dict(observations=484, exact_histories=484, derived_initializations=4,
                                   resets=0, executed_actions=0, physics_steps=0, policy_queries=0,
                                   teacher_queries=0, optimizer_updates=0)
    assert len(analysis['rows']) == 80
    goal_site = packet['native_mapping']['site_names'].index('T_sign_anchor')
    scores_checked, original_windows, source_proofs = 0, 0, []
    for root, original in zip(result['roots'], packet['roots'], strict=True):
        assert root['root_id'] == original['planned']['root_id'] and root['status'] == 'EXACT_OBSERVATIONS'
        trace = original['trace']
        observed = sha256(b''.join(bytes.fromhex(row['observation_sha256']) for row in trace)).hexdigest()
        boundary = sha256(b''.join(bytes.fromhex(row['integration_sha256'])
                                   + bytes.fromhex(row['observation_sha256']) for row in trace)).hexdigest()
        assert root['ordered_observation_sha256'] == observed and root['original_boundary_sha256'] == boundary
        goal = original['physics'][0]['site_xpos'][goal_site]
        assert max(math.dist(goal, row['site_xpos'][goal_site]) for row in original['physics']) <= 1e-12
        source_proofs.append(dict(root_id=root['root_id'], histories=len(trace),
                                  ordered_observation_sha256=observed, original_boundary_sha256=boundary))
        frames = {row['step']: row for row in root['frames']}
        for window in root['windows']:
            point = next(point for point in analysis['rows'] if point['root_id'] == root['root_id']
                         and point['end'] == window['end'])
            start, end = window['start'], window['end']
            assert point['truth'] == trace[start]['dxy_m'] - trace[end]['dxy_m']
            data = b''.join(struct.pack('<2f', *action) for action in original['actions'][start:end])
            assert sha256(data).hexdigest() == window['action_sha256']
            for field in ('adjacent', 'memory', 'raw_adjacent', 'raw_memory'):
                left = frames[end - 1 if field.endswith('adjacent') else start]
                right = frames[end]
                available = frames[0]['yellow']['available'] and all(
                    left[color]['available'] and right[color]['available']
                    and .5 <= right[color]['count'] / left[color]['count'] <= 2 for color in ('green', 'yellow'))
                if not available:
                    assert point[field] is None
                    continue
                left_goal = left['yellow']['xy'] if field.startswith('raw_') else frames[0]['yellow']['xy']
                right_goal = right['yellow']['xy'] if field.startswith('raw_') else frames[0]['yellow']['xy']
                value = math.hypot(*(a-b for a, b in zip(left['green']['xy'], left_goal))) - math.hypot(
                    *(a-b for a, b in zip(right['green']['xy'], right_goal)))
                assert math.isclose(value, point[field], rel_tol=0, abs_tol=1e-12)
                scores_checked += 1
            original_windows += 1
    paired = [row for row in analysis['rows'] if row['adjacent'] is not None and row['memory'] is not None]
    metrics = {}
    for group, rows, values in [('pooled', paired, analysis['metrics'])] + [
        (name, [row for row in paired if row['root_id'] == name], value['performance'])
        for name, value in analysis['roots'].items()]:
        metrics[group] = {field: check_metrics(rows, field, values[field])
                          for field in ('adjacent', 'memory', 'raw_adjacent', 'raw_memory')}
    output = dict(status='PASS', original_windows=original_windows, scalar_scores_checked=scores_checked,
                  original_float32_action_windows_checked=original_windows, source_proofs=source_proofs,
                  all_archived_physical_goal_records_stationary=True, metrics=metrics,
                  analysis_sha256=sha256((WORK / 'ANALYSIS_001.json').read_bytes()).hexdigest(),
                  verifier_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    with (HERE / 'INDEPENDENT_CHECK_001.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(output, stream, indent=2)
        stream.write('\n')
    print(json.dumps({key: value for key, value in output.items() if key not in ('metrics', 'source_proofs')}))


if __name__ == '__main__':
    main()
