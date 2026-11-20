"""Independently recompute image scores, pairwise ranks and source action encodings."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
WORK = ROOT / '.runtime/ab_b_local_20261110/archived_visual_reconstruction_cpu_001'


def read(path):
    return json.loads(path.read_bytes())


def sign(value, threshold):
    return 1 if value >= threshold else -1 if value <= -threshold else 0


def verify():
    packet, rendered = (read(WORK / name) for name in ('INPUT_002.json', 'RESULT_002.json'))
    initial, fixed = (read(WORK / name) for name in ('ANALYSIS_002.json', 'ANALYSIS_003.json'))
    assert initial['decision'] == 'NO_TRIAGE_ADMISSION' and fixed['decision'] == 'EXPLORATORY_SIGNAL'
    fields = ('adjacent', 'memory', 'fixed_adjacent', 'fixed_memory')
    windows = 0
    for root, original in zip(rendered['roots'], packet['roots'], strict=True):
        frames = {frame['step']: frame for frame in root['frames']}
        for window in root['windows']:
            row = next(row for row in fixed['rows'] if row['root_id'] == root['root_id'] and row['end'] == window['end'])
            start, end = window['start'], window['end']
            for field in fields:
                left = frames[end - 1 if field.endswith('adjacent') else start]
                right = frames[end]
                goal_left = frames[0]['yellow']['xy'] if field.startswith('fixed_') else left['yellow']['xy']
                goal_right = frames[0]['yellow']['xy'] if field.startswith('fixed_') else right['yellow']['xy']
                score = math.hypot(*(a - b for a, b in zip(left['green']['xy'], goal_left))) - math.hypot(
                    *(a - b for a, b in zip(right['green']['xy'], goal_right)))
                assert math.isclose(score, row[field], rel_tol=0, abs_tol=1e-12)
            actions = original['actions'][start:end]
            assert all(list(struct.unpack('<2f', struct.pack('<2f', *action))) == action for action in actions)
            # The JSON action lists were normalized to float64 by the rendering helper.
            normalized = b''.join(struct.pack('<2d', *action) for action in actions)
            assert sha256(normalized).hexdigest() == window['action_sha256']
            expected = [1., *actions[0], *actions[-1],
                        *(math.fsum(action[i] for action in actions) / 6 for i in range(2)),
                        *(math.fsum(action[i] for action in actions[3:]) / 3
                          - math.fsum(action[i] for action in actions[:3]) / 3 for i in range(2))]
            assert all(math.isclose(a, b, rel_tol=0, abs_tol=1e-15)
                       for a, b in zip(expected, window['action_features'], strict=True))
            windows += 1
    assert windows == 33
    checks = {}
    for name, result, names in (('original', initial, fields[:2]), ('fixed', fixed, fields)):
        for field in names:
            rows = result['rows']
            positives = [row[field] for row in rows if row['truth'] >= .001]
            negatives = [row[field] for row in rows if row['truth'] < .001]
            auc = sum((a > b) + .5 * (a == b) for a in positives for b in negatives) / (len(positives) * len(negatives))
            pairs = Counter((sign(row['truth'], .001), sign(row[field], 1.)) for row in rows)
            actual = result['metrics'][field]
            assert auc == actual['auc']
            assert actual['missed_positive'] == pairs[1, 0] + pairs[1, -1]
            assert actual['false_nonneutral'] == pairs[0, 1] + pairs[0, -1]
            assert actual['opposite_signs'] == pairs[1, -1] + pairs[-1, 1]
            checks[name + '_' + field] = dict(auc=auc, missed_positive=actual['missed_positive'],
                                              false_nonneutral=actual['false_nonneutral'])
    output = dict(status='PASS', windows=windows, scalar_scores_checked=windows * 4,
                  pairwise_metrics=checks,
                  action_encoding='RESULT_002 window action_sha256 hashes float64 JSON-normalized values; '
                  'all original numerical action values round-trip exactly as float32, and features match. '
                  'Do not treat this normalized hash as the original float32 action-byte digest.',
                  source_inputs={name: sha256((WORK / name).read_bytes()).hexdigest()
                                 for name in ('INPUT_002.json', 'RESULT_002.json', 'ANALYSIS_002.json', 'ANALYSIS_003.json')},
                  verifier_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    with (HERE / 'INDEPENDENT_CHECK_004.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(output, stream, indent=2)
        stream.write('\n')
    print(json.dumps(output))


if __name__ == '__main__':
    verify()
