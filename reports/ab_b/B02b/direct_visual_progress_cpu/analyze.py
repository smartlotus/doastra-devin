"""Compare direct image progress with saved regressions on existing evidence."""
import argparse
from collections import Counter
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
INPUTS = {
    'historical': (HERE.parent / 'visual_transport_cpu/RESULT_002.json',
                   '15eba9a465876e85453094ec2a1d6d5a942ef47b612439b15d44f63c303c6b28'),
    'student': (HERE.parent / 'student_visual_transfer_cpu/RESULT_001.json',
                '542e42bd45d3fbd04202676b7a5edad3282b3dcc4d0d085fe3e1fe30dd89b083'),
}


def auc(scores, truth):
    positives = sum(value >= .001 for value in truth)
    negatives = len(truth) - positives
    if not positives or not negatives:
        return None
    lower_negatives = 0
    wins = 0.0
    for _, tie in itertools.groupby(sorted(zip(scores, truth)), key=lambda pair: pair[0]):
        labels = [value >= .001 for _, value in tie]
        positive_ties = sum(labels)
        negative_ties = len(labels) - positive_ties
        wins += positive_ties * (lower_negatives + negative_ties / 2)
        lower_negatives += negative_ties
    return wins / (positives * negatives)


def sign(value, threshold):
    if value >= threshold:
        return 1
    if value <= -threshold:
        return -1
    return 0


def direct(pair):
    first, last = pair
    distance = lambda frame: math.dist(frame['green']['xy'], frame['yellow']['xy'])
    return (distance(first) - distance(last),
            math.dist(first['green']['xy'], last['green']['xy']))


def dot(features, model):
    return math.fsum(value * coefficient[2]
                     for value, coefficient in zip(features, model['coefficients'], strict=True))


def metrics(points, field, threshold):
    selected = [row for row in points if row[field] is not None]
    truth = [row['truth'] for row in selected]
    scores = [row[field] for row in selected]
    pairs = Counter((sign(target, .001), sign(score, threshold))
                    for target, score in zip(truth, scores, strict=True))
    return {
        'planned': len(points), 'evaluated': len(selected),
        'abstentions': len(points) - len(selected),
        'positive': sum(value >= .001 for value in truth),
        'negative_or_neutral': sum(value < .001 for value in truth),
        'auc': auc(scores, truth),
        'sign_confusion': {f'{a},{b}': pairs[a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)},
        'false_nonneutral': pairs[0, -1] + pairs[0, 1],
        'true_neutral': sum(pairs[0, b] for b in (-1, 0, 1)),
        'missed_positive': pairs[1, -1] + pairs[1, 0],
        'opposite_signs': pairs[-1, 1] + pairs[1, -1],
        'correct_signs': sum(pairs[a, a] for a in (-1, 0, 1)),
    }


def summarize(points):
    return {field: metrics(points, field, threshold) for field, threshold in (
        ('direct', 1.), ('action', .001), ('visual', .001), ('neutral', .001))}


def historical_points(rows, comparison, label):
    scope, mode = label.split('_')
    points = []
    for row in rows:
        variant = row['variants'][mode]
        point = dict(ancestor=row['ancestor'], reset_seed=row['reset_seed'], truth=row['truth'][2],
                     direct=None, action=None, visual=None, neutral=0.)
        selected = not variant['abstention_reasons']
        if scope == 'common':
            selected = selected and all(not item['abstention_reasons'] for item in row['variants'].values())
        if selected:
            point['direct'], _ = direct(variant['pixel_observations'])
            point['action'] = dot(row['action_features'], comparison['action_model'])
            point['visual'] = dot(row['action_features'] + variant['visual_features'], comparison['visual_model'])
        points.append(point)
    return points


def run(output):
    started = time.monotonic()
    proofs, source = {}, {}
    for name, (path, digest) in INPUTS.items():
        raw = path.read_bytes()
        actual = sha256(raw).hexdigest()
        if actual != digest:
            raise ValueError('Frozen source changed: ' + name)
        proofs[name] = dict(sha256=actual, bytes=len(raw))
        source[name] = json.loads(raw)
    history = source['historical']
    comparisons = {}
    for label, comparison in history['comparisons'].items():
        comparison_result = {}
        for partition in ('train', 'validation'):
            rows = [row for row in history['windows'] if row['partition'] == partition]
            points = historical_points(rows, comparison, label)
            expected = comparison['eligible_train' if partition == 'train' else 'eligible_diagnostic']
            if sum(row['direct'] is not None for row in points) != expected:
                raise ValueError('Historical eligibility differs: ' + label)
            groups = {}
            for row in points:
                groups.setdefault(row['ancestor'], []).append(row)
            comparison_result[partition] = dict(
                pooled=summarize(points),
                roots=[dict(ancestor=key, reset_seed=group[0]['reset_seed'], estimates=summarize(group))
                       for key, group in groups.items()])
        comparisons[label] = comparison_result
    student = []
    for row in source['student']['roots']:
        available = not row['abstention_reasons']
        progress, motion = direct(row['pixel_observations']) if available else (None, None)
        student.append(dict(root_id=row['root_id'], cut=row['cut'], truth=row['true_progress_m'],
                            direct=progress, block_centroid_motion_pixels=motion,
                            action=row['action']['progress_m'],
                            visual=row['visual']['progress_m'] if available else None,
                            neutral=0., memory=None))
    elapsed = time.monotonic() - started
    if elapsed >= 60:
        raise TimeoutError('Frozen analysis budget exceeded')
    result = dict(schema='ab-b-direct-visual-progress-v1', sources=proofs,
                  rules_sha256=sha256((HERE / 'RULES_001.md').read_bytes()).hexdigest(),
                  code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  elapsed_seconds=elapsed, historical=comparisons,
                  student=dict(pooled=summarize(student), roots=student),
                  new_work=dict(model_fits=0, simulation_controls=0, teacher_calls=0,
                                neural_forward_calls=0, network_calls=0))
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)
