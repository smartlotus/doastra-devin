"""Score the B2 temporal-response experiment against its pre-registered predictions.

The predictions were fixed in
reports/b2_gripper_diagnosis_20261029/analysis001/NEXT_EXPERIMENT.md before the plan and
before any run. This module only implements that table; it does not choose thresholds,
select flips, or reinterpret a miss.

Readouts per flip, from the student's dimension-4 (gripper) prediction over the five frames
around an open->close flip (f-2..f+2) and the three around a close->open flip (f2-1..f2+1):
  * sign crossing: first frame whose prediction sign equals the NEW command;
  * saturation: first frame whose |prediction| >= 0.8.
Uniform rows give the plain gripper MAE over frames that are not adjacent to a flip.
"""
from __future__ import annotations

import json
from pathlib import Path

SATURATION = 0.8
WINDOW = (-2, -1, 0, 1, 2)
CLOSE_OPEN_WINDOW = (-1, 0, 1)


def gripper_mae(rows):
    if not rows:
        return None
    return sum(abs(r['prediction'][3] - r['target'][3]) for r in rows) / len(rows)


def flip_readout(rows_by_offset, new_sign, offsets):
    """Return (crossing_offset, saturation_offset) for one flip, or None where absent."""
    crossing = None
    saturation = None
    for offset in offsets:
        row = rows_by_offset.get(offset)
        if row is None:
            continue
        value = row['prediction'][3]
        if crossing is None and (value > 0) == (new_sign > 0) and value != 0:
            crossing = offset
        if saturation is None and abs(value) >= SATURATION:
            saturation = offset
    return crossing, saturation


def classify(flips_open_close, flips_close_open, uniform_mae, prior):
    """Apply the frozen prediction table. prior carries the earlier 106-probe numbers."""
    oc_total = len(flips_open_close)
    early_cross = sum(1 for c, _ in flips_open_close if c == -1)
    early_saturate = sum(1 for _, s in flips_open_close if s is not None and s <= 3)
    late_saturate = sum(1 for _, s in flips_open_close if s is None or s > 5)
    scattered = sum(1 for c, _ in flips_open_close if c is None or not -2 <= c <= 3)
    evidence = {
        'open_close_flips': oc_total,
        'close_open_flips': len(flips_close_open),
        'crossing_at_flip_minus_1_fraction': early_cross / oc_total,
        'saturation_within_3_fraction': early_saturate / oc_total,
        'saturation_absent_or_later_than_5_fraction': late_saturate / oc_total,
        'crossing_outside_minus2_to_plus3_fraction': scattered / oc_total,
        'uniform_gripper_mae': uniform_mae,
        'prior': prior,
    }
    if early_cross / oc_total >= 0.8 and early_saturate / oc_total >= 0.8:
        return 'C_NARROW_STUDENT_CAN_RESOLVE', evidence
    if (scattered / oc_total > 0.5 and late_saturate / oc_total >= 0.5
            and uniform_mae is not None and uniform_mae <= 0.25):
        return 'E_OBSERVATION_CEILING', evidence
    if (uniform_mae is not None and uniform_mae >= 0.40
            and prior.get('interior_opening_mae', 0.0) >= 0.6
            and prior.get('interior_closing_mae', 1.0) <= 0.1):
        return 'CLASS_SPECIFIC_DEFICIT', evidence
    return 'INDISTINGUISHABLE_STOP_THIS_VERSION', evidence


def score(requests, predictions, prior):
    """requests: the frozen plan rows; predictions: {sample_id: prediction} or row list."""
    index = {}
    for row in (predictions.values() if isinstance(predictions, dict) else predictions):
        index[(row['episode_id'], row['frame'])] = row
    by_episode = {}
    uniform = []
    for request in requests:
        key = (request['episode_id'], request['frame'])
        prediction = index.get(key)
        if prediction is None:
            raise ValueError('missing prediction for %s@%s' % key)
        merged = {'prediction': prediction['prediction'], 'target': prediction['target']}
        if request['group'] == 'uniform_sample':
            uniform.append(merged)
            continue
        label = request['reasons'][0]
        if label.startswith('open_close_flip'):
            offset = int(label.replace('open_close_flip', ''))
            by_episode.setdefault(request['episode_id'], {})[('open_close', offset)] = merged
        elif label.startswith('close_open_flip'):
            offset = int(label.replace('close_open_flip', ''))
            by_episode.setdefault(request['episode_id'], {})[('close_open', offset)] = merged
        else:
            raise ValueError('unknown reason ' + label)
    open_close, close_open = [], []
    for episode, cells in sorted(by_episode.items()):
        oc = {off: row for (kind, off), row in cells.items() if kind == 'open_close'}
        co = {off: row for (kind, off), row in cells.items() if kind == 'close_open'}
        if oc:
            open_close.append(flip_readout(oc, 1.0, WINDOW))
        if co:
            close_open.append(flip_readout(co, -1.0, CLOSE_OPEN_WINDOW))
    verdict, evidence = classify(open_close, close_open, gripper_mae(uniform), prior)
    return {'verdict': verdict, 'evidence': evidence,
            'pre_registration': 'reports/b2_gripper_diagnosis_20261029/analysis001/'
                                'NEXT_EXPERIMENT.md',
            'no_threshold_chosen_here': True}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--prior', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_bytes())
    payload = json.loads(args.predictions.read_bytes())
    rows = payload['rows'] if isinstance(payload, dict) and 'rows' in payload else payload
    prior = json.loads(args.prior.read_bytes()) if args.prior else {}
    result = score(plan['requests'], rows, prior)
    result['plan_document_sha256'] = __import__('hashlib').sha256(
        json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if args.output.exists():
        raise SystemExit('output exists; refusing to overwrite')
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
