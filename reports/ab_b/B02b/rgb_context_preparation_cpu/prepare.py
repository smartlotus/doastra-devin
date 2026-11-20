"""Bind decision-time RGB context to the original FTE conditions and future labels."""
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
MANIFEST = ROOT / '.runtime/ops_ab_b_b02a/reports/ab_b/B02a/BOTTLENECK_INPUT_BYTES_001.json'
HISTORY = HERE.parent / 'visual_transport_cpu/RESULT_002.json'
HISTORY_SHA = '15eba9a465876e85453094ec2a1d6d5a942ef47b612439b15d44f63c303c6b28'


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def point_features(previous, current, goal):
    points = (previous['green'], current['green'], goal['yellow'])
    coordinates = [number / 224 for point in points
                   for number in (point['xy'] if point['available'] else (0., 0.))]
    return np.asarray(coordinates + [point['count'] / 224**2 for point in points]
                      + [float(point['available']) for point in points], dtype=np.float32)


def source_pair(windows, anchor):
    reset = windows[6]['variants']['memory']['pixel_observations'][0]
    if anchor == 0:
        return reset, reset, reset, [0, 0, 0]
    row = windows[anchor]
    require(row['start'] == anchor - 6 and row['end'] == anchor, 'past-window clock differs')
    previous, current = row['variants']['adjacent']['pixel_observations']
    return previous, current, reset, [anchor - 1, anchor, 0]


def prepare():
    started = time.monotonic()
    manifest_raw, history_raw = MANIFEST.read_bytes(), HISTORY.read_bytes()
    history = json.loads(history_raw)
    require(proof(history_raw)['sha256'] == HISTORY_SHA
            and history['manifest_sha256'] == proof(manifest_raw)['sha256'], 'verified RGB source differs')
    source_program = HERE.parent / 'visual_transport_cpu/analyze_002.py'
    require(sha256(source_program.read_bytes()).hexdigest() == history['code_sha256'], 'source frame extractor changed')
    manifest = json.loads(manifest_raw)
    require(len(manifest['episodes']) == 28 and len({e['ancestor'] for e in manifest['episodes']}) == 28,
            'historical ancestor inventory differs')
    by_root = {}
    for row in history['windows']:
        by_root.setdefault(row['ancestor'], {})[row['end']] = row
    baseline, augmented, labels, partitions, roots, clocks, details = [], [], [], [], [], [], []
    for episode in manifest['episodes']:
        require(time.monotonic() - started < 120, 'preparation deadline reached')
        ancestor = episode['ancestor']
        source = ROOT / episode['relative_material'] / 'episode.npz'
        with source.open('rb') as stream:
            source_sha = file_digest(stream, 'sha256').hexdigest()
        require(dict(bytes=source.stat().st_size, sha256=source_sha) == episode['source_episode'], 'source episode differs')
        cache_path = ROOT / episode['feature_cache']['path']
        cache_raw = cache_path.read_bytes()
        require(proof(cache_raw) == {key: episode['feature_cache'][key] for key in ('bytes', 'sha256')},
                'original FTE condition cache differs')
        n = episode['h6_windows']
        windows = by_root[ancestor]
        require(sorted(windows) == list(range(6, n * 6 + 1, 6)), 'RGB window roster differs')
        with np.load(source, allow_pickle=False) as arrays:
            # Read only small source arrays. RGB and physical block state are not loaded.
            actions = np.asarray(arrays['action_xy'][:n * 6], dtype=np.float32).reshape(n, 6, 2)
            physical_target = arrays['target_xy']
        require(sha256(actions.tobytes()).hexdigest() == episode['executed_h6_label_sha256'],
                'original future executed labels differ')
        with np.load(cache_path, allow_pickle=False) as cache:
            z, target, anchors = cache['z'], cache['labels'], cache['anchors']
            require(z.shape == (n, 266) and z.dtype == np.float32 and np.isfinite(z).all()
                    and target.dtype == np.float32 and np.array_equal(target, actions)
                    and np.array_equal(anchors, np.arange(0, n * 6, 6)), 'cached condition/label clocks differ')
            extras, frame_clocks = [], []
            for anchor in anchors.tolist():
                previous, current, reset, used = source_pair(windows, anchor)
                require(max(used) <= anchor and min(used) >= 0, 'future frame enters policy input')
                extras.append(point_features(previous, current, reset))
                frame_clocks.append(used)
            extra = np.asarray(extras, dtype=np.float32)
            require(extra.shape == (n, 12) and np.isfinite(extra).all(), 'RGB context values differ')
            baseline.append(z.copy())
            augmented.append(np.concatenate((z, extra), axis=1))
            labels.append(target.copy())
        roots.extend([ancestor] * n)
        partitions.extend([episode['partition']] * n)
        clocks.extend(anchors.tolist())
        details.append(dict(ancestor=ancestor, partition=episode['partition'], windows=n,
                            source_episode=episode['source_episode'], condition_cache=proof(cache_raw),
                            context_sha256=sha256(extra.tobytes()).hexdigest(),
                            context_missing_flags=(extra[:, 9:] == 0).sum(axis=0).tolist(),
                            max_target_displacement_m=float(np.linalg.norm(physical_target - physical_target[0], axis=1).max()),
                            frame_clocks_sha256=sha256(np.asarray(frame_clocks, dtype='<i8').tobytes()).hexdigest()))
    x, z, y = (np.concatenate(values) for values in (augmented, baseline, labels))
    require(Counter(partitions) == dict(train=945, validation=223) and x.shape == (1168, 278)
            and y.shape == (1168, 6, 2) and np.array_equal(x[:, :266], z), 'original split or input prefix differs')
    require(x.nbytes + z.nbytes + y.nbytes < 32 * 1024**2, 'compact-array cap exceeded')
    result = dict(schema='ab-b-rgb-context-input-preparation-v1', status='DECISION_TIME_INPUTS_BOUND',
                  code=proof(Path(__file__).read_bytes()), proposal=proof((HERE / 'PROPOSAL_001.md').read_bytes()),
                  manifest=proof(manifest_raw), centroids=proof(history_raw),
                  shapes=dict(baseline=list(z.shape), augmented=list(x.shape), labels=list(y.shape)),
                  tensor_sha256=dict(baseline=sha256(z.tobytes()).hexdigest(), augmented=sha256(x.tobytes()).hexdigest(),
                                     labels=sha256(y.tobytes()).hexdigest()),
                  partitions=dict(Counter(partitions)), roots=details,
                  anchors_sha256=sha256(np.asarray(clocks, dtype='<i8').tobytes()).hexdigest(),
                  ancestors_sha256=sha256(json.dumps(roots, separators=(',', ':')).encode()).hexdigest(),
                  missing_flags_total=np.sum([row['context_missing_flags'] for row in details], axis=0).tolist(),
                  original_condition_prefix_bitwise=True, future_frames_in_inputs=0,
                  privileged_fields_in_inputs=[], raw_RGB_decompressed=False, feature_matrix_persisted=False,
                  elapsed_seconds=time.monotonic() - started,
                  new_work=dict(model_calls=0, teacher_queries=0, optimizer_updates=0, physics_steps=0, controls=0))
    require(result['elapsed_seconds'] < 120, 'preparation deadline exceeded')
    with (HERE / 'INPUT_RECEIPT_001.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({key: value for key, value in result.items() if key not in ('roots', 'ancestors_sha256')}))


if __name__ == '__main__':
    prepare()
