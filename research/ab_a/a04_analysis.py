"""Assess accepted A04 paired labels using the rule frozen before collection."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

from .a04_gate_training import training_data


FITTED = 'A04_FIT_COMPLETE_PENDING_VALIDATION'


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def assess_scores(targets, predictions, rule):
    """Select one validation threshold; never use fit or confirmation outcomes."""
    if (not targets or len(predictions) != 2 or any(len(row) != len(targets) for row in predictions)
            or any(type(target) is not int or target not in (-1, 0, 1) for target in targets)
            or any(not math.isfinite(score) for row in predictions for score in row)):
        raise ValueError('A04 validation scores or paired targets are incomplete')
    grid = rule['threshold_grid']
    if grid != [round(-1+.1*index, 1) for index in range(21)]:
        raise ValueError('A04 threshold grid differs from the frozen rule')
    count = len(targets)
    def gains(threshold):
        return [sum(target*(score > threshold) for target, score in zip(targets, row, strict=True))/count
                for row in predictions]
    selected = max(grid, key=lambda threshold: (sum(gains(threshold))/2, threshold))
    per_seed_gain = gains(selected)
    mse = [sum((score-target)**2 for target, score in zip(targets, row, strict=True))/count
           for row in predictions]
    zero_mse = sum(target**2 for target in targets)/count
    disagreement = sum((left > selected) != (right > selected)
                       for left, right in zip(*predictions, strict=True))/count
    checks = dict(nonzero_validation=sum(target != 0 for target in targets) >= rule['minimum_nonzero_validation_labels'],
        both_mse_below_zero_predictor=all(value < zero_mse for value in mse),
        both_paired_gains_positive=all(value > 0 for value in per_seed_gain),
        seed_action_agreement=disagreement <= rule['maximum_validation_action_disagreement_fraction'])
    return dict(threshold=selected, validation_count=count, zero_predictor_mse=zero_mse,
        seed_validation_mse=mse, seed_paired_validation_gain=per_seed_gain,
        validation_action_disagreement_fraction=disagreement, checks=checks,
        stable=all(checks.values()))


def analyze(frozen, accepted):
    spec = frozen['spec']
    unsigned = {key: value for key, value in spec.items() if key != 'binding'}
    if canonical(unsigned) != spec['binding'] or spec['mode'] != 'PAIR_COLLECTION_AND_FIT':
        raise ValueError('Exact frozen A04 scientific specification required')
    result, archive, compute = accepted['result'], accepted['archive'], accepted['compute']
    seconds = result.get('active_seconds')
    if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0
            or (result.get('status') == FITTED and seconds > spec['active_seconds'])):
        raise ValueError('A04 recorded activity cost is invalid or over cap')
    if (accepted.get('automatic_replay') is not False or result.get('automatic_replay') is not False
            or archive.get('provider_readback') != 'FULL_BYTE_SHA256_PASS' or not archive.get('file_id')
            or type(archive.get('bytes')) is not int or archive['bytes'] <= 0
            or not re.fullmatch('[a-f0-9]{64}', archive.get('sha256', ''))
            or compute.get('provider_status') != 'COMPLETE' or compute.get('version') != 1
            or compute.get('run_id') != spec['run_id'] or result.get('run_id') != spec['run_id']
            or result.get('binding') != spec['binding'] or accepted.get('status') != result.get('status')
            or compute.get('archive') != {key: archive[key] for key in ('name', 'bytes', 'sha256')}):
        raise ValueError('A04 analysis requires exact full-byte Drive acceptance')
    labels = result['pair_labels']
    groups = training_data(spec, labels)
    rows = labels['rows']
    for row in rows:
        if row['label'] is not None and row['cut_identity']['source_sha256'] != spec['source_hashes'][str(row['slot']['head'])]:
            raise ValueError('A04 paired label source differs from the frozen head')
    count = Counter(row['label'] for row in rows)
    disposition = dict(schema='ab-a-a04-signal-analysis-v1', run_id=spec['run_id'], binding=spec['binding'],
        archive=archive, planned_slots=len(spec['slots']), planned_roots=len(spec['roots']),
        labels={str(key): count[key] for key in (-1, 0, 1, None)},
        split_labels={name: {str(label): sum(row[2] == label for row in group) for label in (-1, 0, 1)}
                      for name, group in groups.items()},
        counts=result['counts'], active_seconds=result['active_seconds'],
        threshold_assessment=None, a05_evaluation_admitted=False, automatic_replay=False,
        interpretation='Root-grouped development labels and validation routing only. Local single-action effects are not global learned-policy performance or independent confirmation.')
    if result['status'] not in (FITTED, 'INCONCLUSIVE'):
        return dict(disposition, status='A04_INCOMPLETE_RECONCILE_SAME_RUN')
    training = result['training']
    if training['status'] == 'INCONCLUSIVE':
        if training.get('optimizer_updates') != 0 or training.get('endpoints'):
            raise ValueError('A04 no-fit disposition conflicts with optimizer endpoints')
        return dict(disposition, status='A04_INCONCLUSIVE', reason=training['reason'])
    if (training['status'] != FITTED or result['status'] != FITTED
            or training['optimizer_updates'] != 2000 or result['counts']['counts']['optimizer_updates'] != 2000
            or [row['seed'] for row in training['endpoints']] != spec['training']['seeds']):
        raise ValueError('A04 training endpoints are incomplete')
    validation = groups['validation']
    predictions = []
    for endpoint in training['endpoints']:
        if (endpoint['checkpoint']['updates'] != 1000
                or [row['cut_id'] for row in endpoint['validation']] != [row[0] for row in validation]
                or [row['target'] for row in endpoint['validation']] != [row[2] for row in validation]):
            raise ValueError('A04 validation scores differ from the held-out root labels')
        predictions.append([row['score'] for row in endpoint['validation']])
    rule = spec['signal_assessment']
    assessed = assess_scores([row[2] for row in validation], predictions, rule)
    assessed['checks']['nonzero_fit'] = sum(row[2] != 0 for row in groups['fit']) >= rule['minimum_nonzero_fit_labels']
    stable = all(assessed['checks'].values())
    assessed['stable'] = stable
    return dict(disposition, threshold_assessment=assessed,
        status='A04_STABLE_SIGNAL_PREPARE_A05_BASELINES' if stable else 'A04_INCONCLUSIVE',
        reason='Registered development signal rule passed; qualify strong baselines before A05' if stable
               else 'Registered development signal rule not met; no outcome-driven extra collection')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('freeze', type=Path)
    parser.add_argument('acceptance', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for path in (args.freeze, args.acceptance):
        if path.stat().st_size > 768*1024:
            raise ValueError('A04 compact evidence exceeds its local bound')
    result = analyze(json.loads(args.freeze.read_bytes()), json.loads(args.acceptance.read_bytes()))
    body = (json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n').encode()
    if len(body) > 256*1024:
        raise ValueError('A04 compact analysis exceeds its result bound')
    with args.output.open('xb') as stream:
        stream.write(body)
    print(json.dumps(dict(status=result['status'], output_bytes=len(body))))
