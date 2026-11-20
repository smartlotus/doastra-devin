"""Read-only PH split/initial-snapshot audit; no simulator or behavior access."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'reports/branch3_can_r2_20261020/initial_snapshot_audit_v1'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024**2), b''):
            h.update(data)
    return h.hexdigest()


def write(name, value):
    payload = (json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode()
    if sum(p.stat().st_size for p in REPORT.iterdir() if p.is_file()) + len(payload) > 1024**2:
        raise OSError('Frozen audit output cap')
    with (REPORT / name).open('xb') as f:
        f.write(payload)


def main():
    start = time.monotonic()
    c = json.loads((REPORT / 'CONTRACT.json').read_text())
    if sha(Path(__file__)) != c['source_sha256']:
        raise ValueError('Frozen audit source differs')
    write('STARTED.json', dict(pid=os.getpid(), epoch=time.time(),
                              contract_sha256=sha(REPORT / 'CONTRACT.json')))
    import h5py
    import numpy as np
    if not Path(h5py.__file__).resolve().is_relative_to(ROOT / c['reader_environment']):
        raise ValueError('Use the existing compatible isolated HDF5 reader')
    path = ROOT / c['raw_path']
    before = path.stat()
    if before.st_size != c['raw_bytes'] or sha(path) != c['raw_sha256']:
        raise ValueError('Original PH source identity differs')
    records = []
    groups = {'full_initial_state': defaultdict(list), 'initial_state_without_time': defaultdict(list)}
    with h5py.File(path, 'r') as f:
        decode = lambda x: x.decode('utf8') if isinstance(x, bytes) else str(x)
        masks = {k: [decode(x) for x in f['mask/' + k][()]] for k in ('train', 'valid')}
        if (len(masks['train']), len(masks['valid'])) != (180, 20):
            raise ValueError('Official split cardinality differs')
        if any(len(v) != len(set(v)) for v in masks.values()) or set(masks['train']) & set(masks['valid']):
            raise ValueError('Official mask repeats or overlaps IDs')
        if set(masks['train']) | set(masks['valid']) != set(f['data']):
            raise ValueError('Official masks do not cover all source episodes')
        for partition, ids in masks.items():
            for ident in sorted(ids, key=lambda x: int(x.split('_')[1])):
                if time.monotonic() - start > c['wall_seconds']:
                    raise TimeoutError('Finite metadata audit deadline')
                episode = f['data/' + ident]
                dataset = episode['states']
                if dataset.ndim != 2 or dataset.shape[1] != 71 or dataset.dtype != np.dtype('float64'):
                    raise ValueError('Raw initial-state schema differs')
                # No actions, later states, RGB, rewards or success labels are read.
                initial = dataset[0]
                if not np.isfinite(initial).all():
                    raise ValueError('Nonfinite initial audit fields')
                xml = decode(episode.attrs['model_file']).encode('utf8')
                model_hash = hashlib.sha256(xml).hexdigest()
                state_hash = hashlib.sha256(initial.tobytes()).hexdigest()
                no_time_hash = hashlib.sha256(initial[1:].tobytes()).hexdigest()
                row = dict(source_id=ident, partition=partition, dtype=dataset.dtype.str,
                           initial_time=float(initial[0]), raw_state_sha256=state_hash,
                           raw_state_without_time_sha256=no_time_hash, model_xml_sha256=model_hash,
                           source_parent_sha256=c['raw_sha256'])
                records.append(row)
                groups['full_initial_state'][(model_hash, state_hash)].append(row)
                groups['initial_state_without_time'][(model_hash, no_time_hash)].append(row)
    if path.stat().st_size != before.st_size or path.stat().st_mtime_ns != before.st_mtime_ns or sha(path) != c['raw_sha256']:
        raise ValueError('Raw source changed during read-only audit')
    duplicates = {}
    for kind, mapping in groups.items():
        repeated = [[dict(source_id=r['source_id'], partition=r['partition']) for r in rows]
                    for rows in mapping.values() if len(rows) > 1]
        cross = [g for g in repeated if len({r['partition'] for r in g}) > 1]
        duplicates[kind] = dict(unique_snapshots=len(mapping), repeated_groups=repeated,
                                cross_partition_groups=cross)
    result = dict(status='RAW_INITIAL_SNAPSHOT_METADATA_AUDITED_PHYSICAL_INDEPENDENCE_UNQUALIFIED',
                  source_sha256=c['raw_sha256'], episodes=200, official_train=180, official_valid=20,
                  xml_identities=len({r['model_xml_sha256'] for r in records}),
                  duplicates=duplicates, exact_policy='No rounding or quaternion normalization; XML plus raw float64 bytes',
                  excluded_time_policy='Second fingerprint omits raw time only; all remaining audit-state fields retained',
                  simulator_imports=[k for k in ('mujoco', 'robosuite') if k in sys.modules],
                  simulator_native_calls=0, behavior_or_action_arrays_read=0, training_stats_fitted=False,
                  dose45_selected=False, validation_behavior_exposed=False, holdout_roots_opened=0,
                  physical_initial_state_independence='UNQUALIFIED: raw state omits controller/gripper memory; no independence of sampling or hidden state established',
                  qualified_visual_episodes=0, student='NOT_MEASURED',
                  reader=dict(python=sys.version, h5py=h5py.__version__, numpy=np.__version__),
                  elapsed_seconds=time.monotonic()-start)
    if result['simulator_imports']:
        raise ValueError('Unexpected simulator import in metadata-only audit')
    write('INITIAL_SNAPSHOT_MANIFEST.json', records)
    write('RESULT.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if not (REPORT / 'FAILURE.json').exists():
            write('FAILURE.json', dict(type=type(exc).__name__, error=str(exc), epoch=time.time()))
        raise
