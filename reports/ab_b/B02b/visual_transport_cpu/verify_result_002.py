"""Verify the saved CPU readout without rerunning pixels or fitting new probes."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def equal(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            equal(a, b)
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9), (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def score(rows, model, visual):
    if not rows:
        return None
    predictions = []
    for row in rows:
        features = row['action_features'] + (row['visual_features'] if visual else [])
        predictions.append([math.fsum(x * c[j] for x, c in zip(features, model['coefficients'])) for j in range(3)])
    signs = lambda v: 1 if v >= .001 else -1 if v <= -.001 else 0
    truth = [row['truth'] for row in rows]
    moving = [math.hypot(*y[:2]) >= .001 for y in truth]
    predicted_moving = [math.hypot(*p[:2]) >= .001 for p in predictions]
    pairs = [(signs(y[2]), signs(p[2])) for y, p in zip(truth, predictions)]
    return dict(
        windows=len(rows),
        mean_displacement_error_mm=1000 * math.fsum(math.dist(y[:2], p[:2]) for y, p in zip(truth, predictions)) / len(rows),
        progress_mae_mm=1000 * math.fsum(abs(y[2] - p[2]) for y, p in zip(truth, predictions)) / len(rows),
        true_translation_windows=sum(moving),
        translation_misses=sum(m and not p for m, p in zip(moving, predicted_moving)),
        true_stationary_windows=sum(not m for m in moving),
        translation_false_positives=sum(not m and p for m, p in zip(moving, predicted_moving)),
        nonneutral_truth_progress=sum(a != 0 for a, b in pairs),
        opposite_progress_signs=sum(a * b == -1 for a, b in pairs),
        all_progress_sign_mismatches=sum(a != b for a, b in pairs),
        progress_sign_confusion={f'{a},{b}': pairs.count((a, b)) for a in (-1, 0, 1) for b in (-1, 0, 1)})


def selected(rows, mode, common):
    return [row | row['variants'][mode] for row in rows
            if not row['variants'][mode]['abstention_reasons']
            and (not common or all(not variant['abstention_reasons'] for variant in row['variants'].values()))]


def check_fit(rows, model, visual):
    counts = Counter(row['ancestor'] for row in rows)
    assert model['training_windows'] == len(rows) and model['training_roots'] == len(counts)
    x = np.asarray([row['action_features'] + (row['visual_features'] if visual else []) for row in rows])
    y = np.asarray([row['truth'] for row in rows])
    weights = np.asarray([1 / counts[row['ancestor']] for row in rows])
    gradient = x.T @ ((x @ np.asarray(model['coefficients']) - y) * weights[:, None])
    assert float(np.abs(gradient).max()) < 1e-9


def verify(root, output):
    raw = (HERE / 'RESULT_002.json').read_bytes()
    result = json.loads(raw)
    assert sha256(raw).hexdigest() == '15eba9a465876e85453094ec2a1d6d5a942ef47b612439b15d44f63c303c6b28'
    for name, digest in result['rules_sha256'].items():
        assert sha256((HERE / name).read_bytes()).hexdigest() == digest
    assert sha256((HERE / 'analyze_002.py').read_bytes()).hexdigest() == result['code_sha256']
    manifest_raw = (root / '.runtime/ops_ab_b_b02a/reports/ab_b/B02a/BOTTLENECK_INPUT_BYTES_001.json').read_bytes()
    assert sha256(manifest_raw).hexdigest() == result['manifest_sha256']
    manifest = json.loads(manifest_raw)
    rows = result['windows']
    source_bytes = 0
    assert len({(row['ancestor'], row['end']) for row in rows}) == len(rows) == 1168
    for episode, proof in zip(manifest['episodes'], result['source_episodes']):
        path = root / proof['path']
        source_raw = path.read_bytes()
        source_bytes += len(source_raw)
        equal(dict(bytes=len(source_raw), sha256=sha256(source_raw).hexdigest()), episode['source_episode'])
        assert proof['ancestor'] == episode['ancestor']
        subset = [row for row in rows if row['ancestor'] == episode['ancestor']]
        assert len(subset) == episode['h6_windows']
        with np.load(path, allow_pickle=False) as source:
            actions, block, target = (source[key] for key in ('action_xy', 'block_xy', 'target_xy'))
            executed = np.ascontiguousarray(actions[:episode['h6_windows'] * 6])
            assert sha256(executed.tobytes()).hexdigest() == episode['executed_h6_label_sha256']
            for row in subset:
                assert row['partition'] == episode['partition'] and row['reset_seed'] == episode['reset_seed']
                a, b = row['start'], row['end']
                assert b - a == 6 and a % 6 == 0
                past = actions[a:b].astype(float)
                equal(row['action_features'], [1., *past[0], *past[-1], *past.mean(axis=0), *(past[3:].mean(axis=0) - past[:3].mean(axis=0))])
                equal(row['truth'], [*(block[b].astype(float) - block[a]), float(np.linalg.norm(block[a].astype(float) - target[a]) - np.linalg.norm(block[b].astype(float) - target[b]))])
    train = [row for row in rows if row['partition'] == 'train']
    diagnostic = [row for row in rows if row['partition'] == 'validation']
    assert (len(train), len(diagnostic)) == (945, 223)
    assert not {r['ancestor'] for r in train} & {r['ancestor'] for r in diagnostic}
    assert (len({r['ancestor'] for r in train}), len({r['ancestor'] for r in diagnostic})) == (24, 4)
    check_fit(train, result['all_action_model'], False)
    equal(score(diagnostic, result['all_action_model'], False), result['all_action_diagnostic'])
    for name, comparison in result['comparisons'].items():
        group, mode = name.split('_')
        tr, va = (selected(part, mode, group == 'common') for part in (train, diagnostic))
        assert (len(tr), len(va)) == (comparison['eligible_train'], comparison['eligible_diagnostic'])
        for kind, visual in [('action', False), ('visual', True)]:
            check_fit(tr, comparison[kind + '_model'], visual)
            equal(score(va, comparison[kind + '_model'], visual), comparison[kind])
    for ancestor in result['root_results']:
        rr = [row for row in rows if row['ancestor'] == ancestor['ancestor']]
        assert len(rr) == ancestor['windows']
        for name, saved in ancestor['comparisons'].items():
            group, mode = name.split('_')
            subset = selected(rr, mode, group == 'common')
            assert len(subset) == saved['eligible']
            for kind, visual in [('action', False), ('visual', True)]:
                equal(score(subset, result['comparisons'][name][kind + '_model'], visual), saved[kind])
        for mode in ('adjacent', 'memory'):
            equal(dict(Counter(reason for row in rr for reason in row['variants'][mode]['abstention_reasons'])), ancestor['abstentions'][mode])
    receipt = dict(status='PASS', observed_utc=datetime.now(timezone.utc).isoformat(),
                   result_sha256=sha256(raw).hexdigest(), source_episodes=28, source_bytes=source_bytes,
                   train_windows=len(train), diagnostic_windows=len(diagnostic),
                   checks=['Full source NPZ and manifest hashes; exact frozen rules and code hashes',
                           'Every executed H6 command digest, action feature and truth label',
                           'Disjoint root partitions; every pooled and root-wise metric from stored coefficients',
                           'Root-balanced least-squares stationarity for all saved fits; eligibility and abstentions'],
                   limits=['Stored pixel centroids were not re-extracted; no independent camera calibration',
                           'No new probe fitting, neural training, simulation, teacher or network calls'])
    with output.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    verify(args.root, args.output)
