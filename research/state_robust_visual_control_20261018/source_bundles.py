"""Build immutable, source-specific ACT data manifests without copying or training."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/state_robust_visual_control_20261018'


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _stat(arrays):
    values = np.concatenate(arrays).astype(np.float64)
    return dict(mean=values.mean(0).tolist(), std=np.maximum(values.std(0), 1e-6).tolist(),
                min=values.min(0).tolist(), max=values.max(0).tolist(), count=len(values))


def build_source_a():
    manifest = json.loads((ROOT / 'reports/fte_paper_act_baseline_20261017/ACT_DATA_MANIFEST.json').read_text())
    rows = []
    states, actions = [], []
    for row in manifest['rows']:
        folder = Path(row['folder'])
        files = {k: folder / (k + '.npy') for k in ('cam_top', 'cam_side', 'joint_state', 'action_xy')}
        state = np.asarray(np.load(files['joint_state'], mmap_mode='r', allow_pickle=False))
        action = np.asarray(np.load(files['action_xy'], mmap_mode='r', allow_pickle=False))
        steps = int(row['steps'])
        rows.append(dict(id=row['episode_id'], split=row['split'], condition=row['condition'],
                         seed=row['reset_seed'], steps=steps, folder=str(folder),
                         arrays_sha256={k: _sha(v) for k, v in files.items()},
                         observation_frames=steps + 1, action_rows=steps,
                         terminal_observation_excluded=True))
        if row['split'] == 'train':
            states.append(state[:steps]); actions.append(action[:steps])
    return dict(schema='state-robust-source-bundle-v1', source_id='A_DDPM100_FTE',
                source_manifest='reports/fte_paper_act_baseline_20261017/ACT_DATA_MANIFEST.json',
                source_manifest_sha256=_sha(ROOT / 'reports/fte_paper_act_baseline_20261017/ACT_DATA_MANIFEST.json'),
                rows=rows, stats={'state': _stat(states), 'action': _stat(actions)},
                preprocessing='shared ImageNet RGB and source-specific state/action train-only statistics',
                action_semantics='absolute planar mocap XY meters', chunk_size=16, execution_horizon=6)


def build_source_b():
    bundle_path = ROOT / 'reports/generalization_adapters_20260922/legacy_bundle/bundle.json'
    bundle = json.loads(bundle_path.read_text())
    request = json.loads((ROOT / 'reports/generalization_adapters_20260922/TRAINING_REQUEST.json').read_text())
    selected_ids = request['arguments']['ids'] + bundle['validation_ids']
    rows = []
    states, actions = [], []
    for ident in selected_ids:
        row = bundle['catalog'][ident]; cache = Path(row['cache'])
        files = {k: cache / (k + '.npy') for k in ('cam_top', 'cam_side', 'joint_state', 'action_xy')}
        state = np.load(files['joint_state'], mmap_mode='r', allow_pickle=False)
        action = np.load(files['action_xy'], mmap_mode='r', allow_pickle=False)
        rows.append(dict(id=ident, split=row['split'], condition=row['cell'], seed=row['seed'],
                         steps=int(row['frames']), cache=str(cache),
                         arrays_sha256={k: _sha(v) for k, v in files.items()},
                         observation_frames=int(row['frames']), action_rows=int(row['frames']),
                         terminal_observation_excluded=False))
        if row['split'] == 'train':
            states.append(np.asarray(state)); actions.append(np.asarray(action))
    return dict(schema='state-robust-source-bundle-v1', source_id='B_SIMULATION_EXPERT',
                source_manifest='reports/generalization_adapters_20260922/legacy_bundle/bundle.json',
                source_manifest_sha256=_sha(bundle_path), rows=rows,
                stats={'state': _stat(states), 'action': _stat(actions)},
                preprocessing='shared ImageNet RGB and source-specific state/action train-only statistics',
                action_semantics='absolute planar mocap XY meters', chunk_size=16, execution_horizon=6)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    manifests = {'A_DDPM100_FTE': build_source_a(), 'B_SIMULATION_EXPERT': build_source_b()}
    for source_id, manifest in manifests.items():
        path = OUT / ('P2_SOURCE_BUNDLE_' + source_id + '.json')
        if path.exists():
            raise FileExistsError(path)
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifests


if __name__ == '__main__':
    result = build()
    print(json.dumps({k: {'rows': len(v['rows']), 'train_stats_count': v['stats']['state']['count']}
                      for k, v in result.items()}))
