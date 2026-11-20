"""Build one small private CPU input using the already qualified causal features."""
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
WORK = ROOT / '.runtime/ab_b_local_20261110/rgb_context_fit_cpu_001'
PREP = HERE.parent / 'rgb_context_preparation_cpu'
sys.path.insert(0, str(PREP))
from prepare import MANIFEST, HISTORY, point_features, source_pair, proof, require


def build():
    require(not (WORK / 'PACKET_001.json').exists(), 'original fit packet already exists')
    receipt = json.loads((PREP / 'INPUT_RECEIPT_001.json').read_bytes())
    require(receipt['status'] == 'DECISION_TIME_INPUTS_BOUND'
            and proof((PREP / 'prepare.py').read_bytes()) == receipt['code'], 'qualified input preparation changed')
    manifest_raw, history_raw = MANIFEST.read_bytes(), HISTORY.read_bytes()
    require(proof(manifest_raw) == receipt['manifest'] and proof(history_raw) == receipt['centroids'],
            'qualified manifest or centroids changed')
    manifest, history = json.loads(manifest_raw), json.loads(history_raw)
    by_root = {}
    for row in history['windows']:
        by_root.setdefault(row['ancestor'], {})[row['end']] = row
    arrays, targets, partition, ancestors, anchors, contexts = [], [], [], [], [], []
    for row in manifest['episodes']:
        path = ROOT / row['feature_cache']['path']
        pin = {key: row['feature_cache'][key] for key in ('bytes', 'sha256')}
        require(proof(path.read_bytes()) == pin, 'pinned original condition cache changed')
        with np.load(path, allow_pickle=False) as source:
            z, y, clocks = (source[key] for key in ('z', 'labels', 'anchors'))
            require(len(z) == row['h6_windows'] and np.array_equal(clocks, np.arange(0, len(z) * 6, 6)),
                    'original decision clocks differ')
            extra = np.stack([point_features(*source_pair(by_root[row['ancestor']], int(t))[:3]) for t in clocks])
            arrays.append(np.concatenate((z, extra), axis=1))
            targets.append(y.copy())
            contexts.append(extra)
            partition.extend([row['partition'] == 'train'] * len(z))
            ancestors.extend([row['ancestor']] * len(z))
            anchors.extend(clocks.tolist())
    x, y = np.concatenate(arrays), np.concatenate(targets)
    require(proof(x.tobytes())['sha256'] == receipt['tensor_sha256']['augmented']
            and proof(x[:, :266].copy().tobytes())['sha256'] == receipt['tensor_sha256']['baseline']
            and proof(y.tobytes())['sha256'] == receipt['tensor_sha256']['labels'], 'qualified tensor fingerprint differs')
    stats_raw = (ROOT / manifest['action_stats']['path']).read_bytes()
    require(proof(stats_raw) == {key: manifest['action_stats'][key] for key in ('bytes', 'sha256')},
            'original action statistics changed')
    stats = json.loads(stats_raw)['action']
    minimum, maximum = np.asarray(stats['min'], dtype=np.float32), np.asarray(stats['max'], dtype=np.float32)
    values = dict(conditions=x.astype('<f4'), labels=y.astype('<f4'),
                  train=np.asarray(partition, dtype=np.bool_), ancestors=np.asarray(ancestors),
                  anchors=np.asarray(anchors, dtype='<i8'), minimum=minimum, span=maximum-minimum)
    # Fixed ZIP metadata makes the small migration packet reproducible.
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, array in values.items():
            body = io.BytesIO()
            np.save(body, array, allow_pickle=False)
            info = zipfile.ZipInfo(name + '.npy', date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, body.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    raw = stream.getvalue()
    require(len(raw) < 2 * 1024**2, 'compact private packet exceeds2MiB cap')
    WORK.mkdir(exist_ok=False)
    staging = WORK / 'input'
    staging.mkdir()
    with (staging / 'RGB_CONTEXT_INPUT.npz').open('xb') as out:
        out.write(raw)
    result = dict(schema='ab-b-rgb-context-fit-packet-v1', packet=proof(raw),
                  preparation=proof((PREP / 'INPUT_RECEIPT_001.json').read_bytes()),
                  source_stats=proof(stats_raw), tensor_sha256=receipt['tensor_sha256'],
                  arrays={name: dict(shape=list(value.shape), dtype=str(value.dtype),
                                     **proof(np.ascontiguousarray(value).tobytes())) for name, value in values.items()},
                  train_windows=int(sum(partition)), diagnostic_windows=len(partition)-int(sum(partition)),
                  local_generated_bytes=len(raw), purpose='One-time migration of already local compact historical conditions/context.',
                  raw_RGB_in_packet=False, privileged_fields_in_packet=False,
                  model_calls=0, optimizer_updates=0, controls=0)
    for path in (WORK / 'PACKET_001.json', staging / 'INPUT_MANIFEST.json'):
        with path.open('x', encoding='utf-8', newline='\n') as out:
            json.dump(result, out, indent=2)
            out.write('\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'arrays'}))


if __name__ == '__main__':
    build()
