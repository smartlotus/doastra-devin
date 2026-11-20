"""G05 data plane: the frozen expert bundle, two-frame windows and sampling.

The compact student consumes *windows*, not single frames: for a window
anchored at frame ``t`` of an episode it receives the camera pair at ``t-1`` and
``t`` plus the state at ``t``, and is asked for the 16 actions starting at ``t``.
Windows never cross an episode boundary, and the action target is padded by
replicating the last valid action with that lane masked out of the loss.

Only the frozen train split is reachable for training; validation episodes are
isolated by episode identity (they are different episodes, not different frames
of the same episode).

The bundle is generated in-project from the committed expert episodes. It never
copies the expert ``.npz`` payload; it records the source and cache hashes so
the material is verifiable.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

REGISTERED_CELLS = ('home', 'target_x_m020', 'target_x_p020',
                    'target_y_m020', 'target_y_p020')
DATASET_PATH = ROOT / 'runs/campaign_20260906_133552_3b44e6f2/expert_collection/dataset.json'
DEFAULT_BUNDLE = ROOT / 'runs/g05_data_bundle/bundle.json'

#: A window must carry at least this many real action lanes. The final window of
#: an episode would otherwise contribute a single lane and dominate the loss
#: with a replicate-padded target.
MIN_VALID_LANES = 2


def sha256_file(path):
    import hashlib
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def window_id(episode_id, anchor):
    import hashlib
    return hashlib.sha256(f'{episode_id}|{anchor}'.encode('utf-8')).hexdigest()


def _cache_key(source_sha256):
    import hashlib
    payload = json.dumps({'source': source_sha256, 'schema': 'student-cache-v1'},
                         sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def build_bundle(bundle_path=DEFAULT_BUNDLE, dataset_path=DATASET_PATH, root=ROOT):
    """Materialize the G05 data bundle from the committed expert episodes.

    Reuses the established ``data/student_cache/<key>`` layout (the same key the
    existing student pipeline computes) so no expert payload is copied twice.
    """
    import numpy as np
    bundle_path = Path(bundle_path)
    dataset_path = Path(dataset_path)
    dataset = json.loads(dataset_path.read_text(encoding='utf-8-sig'))
    if dataset.get('source') != 'simulation_expert':
        raise ValueError('G05 requires the simulation_expert dataset provenance')
    rows = [row for row in dataset['episodes'] if row['cell'] in REGISTERED_CELLS]
    if not rows:
        raise ValueError('no registered-cell episodes in the frozen dataset')

    catalog = {}
    for row in rows:
        source = Path(row['path'])
        if not source.is_file():
            raise ValueError(f"expert episode missing: {source}")
        if sha256_file(source) != row['sha256']:
            raise ValueError(f"expert episode hash drift: {source.name}")
        folder = Path(root) / 'data/student_cache' / _cache_key(row['sha256'])
        meta_path = folder / 'cache.json'
        if not meta_path.is_file():
            raise ValueError(f'student cache not materialized for {row["id"]}; run '
                             'src.spatial.student_data.prepare_bundle first')
        meta = json.loads(meta_path.read_text(encoding='utf-8-sig'))
        if meta['source'] != row['sha256']:
            raise ValueError(f'cache identity mismatch for {row["id"]}')
        for name, expected in meta['files'].items():
            if sha256_file(folder / name) != expected:
                raise ValueError(f'cache file drift: {row["id"]}/{name}')
        catalog[row['id']] = {
            'id': row['id'], 'cell': row['cell'], 'split': row['split'],
            'seed': row['seed'], 'frames': int(row['frames']),
            'cache': str(folder.relative_to(root).as_posix()),
            'cache_hash': sha256_file(meta_path),
            'source_sha256': row['sha256'],
            'action_frames': int(shape_of(folder / 'action_xy.npy')[0]),
        }
    train_ids = sorted(k for k, v in catalog.items() if v['split'] == 'train')
    validation_ids = sorted(k for k, v in catalog.items() if v['split'] == 'validation')
    if not train_ids or not validation_ids:
        raise ValueError('the bundle needs both train and validation episodes')
    bundle = {
        'schema': 'g05-data-bundle-v1',
        'dataset': str(Path(dataset_path).relative_to(root).as_posix()),
        'dataset_hash': sha256_file(dataset_path),
        'cells': list(REGISTERED_CELLS),
        'train_ids': train_ids,
        'validation_ids': validation_ids,
        'catalog': catalog,
        'stats': dataset.get('learner_features'),
        'note': 'window material for G05; validation is isolated by episode identity',
    }
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    if bundle_path.exists():
        existing = json.loads(bundle_path.read_text(encoding='utf-8-sig'))
        if existing != bundle:
            raise ValueError('the frozen G05 data bundle would change; refusing to overwrite')
    else:
        bundle_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + '\n',
                               encoding='utf-8')
    return bundle_path


def shape_of(path):
    """Read an ``.npy`` header without loading the payload."""
    import numpy as np
    with open(Path(path), 'rb') as stream:
        version = np.lib.format.read_magic(stream)
        shape, _fortran, _dtype = np.lib.format._read_array_header(stream, version)
    return tuple(int(value) for value in shape)


class WindowCatalog:
    """Deterministic window enumeration and stratified sampling."""

    def __init__(self, bundle, split='train', *, root=ROOT, action_lengths=None):
        self.bundle = bundle
        if split not in ('train', 'validation'):
            raise ValueError('split must be train or validation')
        self.split = split
        self.root = Path(root)
        ids = bundle[f'{split}_ids']
        self.rows = {key: bundle['catalog'][key] for key in ids}
        if action_lengths is None:
            action_lengths = {episode_id: int(shape_of(self.root / row['cache'] /
                                                      'action_xy.npy')[0])
                              for episode_id, row in self.rows.items()}
        self.action_lengths = dict(action_lengths)
        self.frame_count = sum(int(row['frames']) for row in self.rows.values())

    def anchors_of(self, episode_id):
        """Anchors whose window carries at least ``MIN_VALID_LANES`` real lanes."""
        frames = max(1, int(self.rows[episode_id]['frames']))
        actions = int(self.action_lengths[episode_id])
        anchors = []
        for anchor in range(1, frames):
            if min(16, max(0, actions - anchor)) >= MIN_VALID_LANES:
                anchors.append(anchor)
        return anchors

    def windows_of(self, episode_id):
        return len(self.anchors_of(episode_id))

    def group_of(self, episode_id, anchor, quartiles):
        row = self.rows[episode_id]
        total = max(1, self.windows_of(episode_id))
        position = min(total - 1, max(0, anchor - 1))
        return (row['cell'], episode_id, min(quartiles - 1, position * quartiles // total))

    def sample_stratified(self, *, quartiles, max_per_episode_quartile, max_windows,
                          seed_text):
        """Draw windows per (cell, episode, quartile) group, deterministically."""
        import numpy as np
        groups = {}
        for episode_id in sorted(self.rows):
            for anchor in self.anchors_of(episode_id):
                groups.setdefault(self.group_of(episode_id, anchor, quartiles),
                                  []).append((episode_id, anchor))
        rng = np.random.default_rng(_seed_from_text(seed_text))
        drawn = []
        for key in sorted(groups):
            candidates = sorted(groups[key])
            take = min(len(candidates), max_per_episode_quartile)
            if take <= 0:
                continue
            picks = np.sort(rng.choice(len(candidates), take, replace=False))
            drawn.extend(candidates[int(index)] for index in picks)
        drawn.sort()
        cap = min(int(max_windows), len(drawn))
        if cap < len(drawn):
            # trim by evenly spaced positions so every stratum stays represented
            keep = np.linspace(0, len(drawn) - 1, cap).round().astype(int)
            drawn = [drawn[int(index)] for index in sorted(set(keep.tolist()))]
        available = sum(self.windows_of(episode_id) for episode_id in self.rows)
        return {
            'windows': drawn,
            'available_windows': available,
            'materialized_windows': len(drawn),
            'requested_max_windows': int(max_windows),
            'cap_binding': 'cache_max_windows' if len(drawn) == int(max_windows)
                           else 'available_material',
            'per_episode_quartile_cap': int(max_per_episode_quartile),
            'quartiles': int(quartiles),
            'seed_text': seed_text,
        }


def shape_of(path):
    """Read an ``.npy`` header without loading the payload."""
    import numpy as np
    with open(Path(path), 'rb') as stream:
        version = np.lib.format.read_magic(stream)
        shape, _fortran, _dtype = np.lib.format._read_array_header(stream, version)
    return tuple(int(value) for value in shape)


def shape_of(path):
    """Read an ``.npy`` header without loading the payload."""
    import numpy as np
    with open(Path(path), 'rb') as stream:
        version = np.lib.format.read_magic(stream)
        shape, _fortran, _dtype = np.lib.format._read_array_header(stream, version)
    return tuple(int(value) for value in shape)


def usable_windows(bundle, root=ROOT):
    """The registered material count: windows with enough real action lanes."""
    total = 0
    for episode_id in bundle['train_ids']:
        row = bundle['catalog'][episode_id]
        frames = int(row['frames'])
        actions = int(shape_of(Path(root) / row['cache'] / 'action_xy.npy')[0])
        for anchor in range(1, frames):
            if min(16, max(0, actions - anchor)) >= MIN_VALID_LANES:
                total += 1
    return total


def _seed_from_text(text):
    import hashlib
    return int.from_bytes(hashlib.sha256(text.encode('utf-8')).digest()[:8], 'little')


class WindowDataset:
    """Random-access two-frame windows with the frozen normalization applied.

    ``pool`` is the list of ``(episode_id, anchor)`` pairs a sampler may draw
    from. Batches are built on CPU and moved as one block, so the training loop
    performs exactly one host-to-device transfer per microbatch.
    """

    def __init__(self, bundle, contract, ids, *, horizon=16, root=ROOT):
        import numpy as np
        self.np = np
        self.bundle = bundle
        self.contract = contract
        self.horizon = int(horizon)
        if self.horizon != 16:
            raise ValueError('the registered action horizon is 16; a different horizon '
                             'would be a new protocol identity')
        self.root = Path(root)
        self.rows = [bundle['catalog'][key] for key in ids]
        if not self.rows:
            raise ValueError('empty window dataset')
        self.index = {row['id']: position for position, row in enumerate(self.rows)}
        self.arrays = []
        for row in self.rows:
            folder = self.root / row['cache']
            meta = json.loads((folder / 'cache.json').read_text(encoding='utf-8-sig'))
            if sha256_file(folder / 'cache.json') != row['cache_hash']:
                raise ValueError(f'cache metadata drift: {row["id"]}')
            for name, expected in meta['files'].items():
                if sha256_file(folder / name) != expected:
                    raise ValueError(f'cache file drift: {row["id"]}/{name}')
            self.arrays.append({key: np.load(folder / f'{key}.npy', mmap_mode='r')
                                for key in ('cam_top', 'cam_side', 'joint_state',
                                            'action_xy')})
        self.windows = [(row['id'], anchor) for row in self.rows
                        for anchor in range(1, max(1, int(row['frames'])))
                        if min(self.horizon, max(0, int(row.get('action_frames')
                                                        or row['frames']) - anchor))
                        >= MIN_VALID_LANES]

    def __len__(self):
        return len(self.windows)

    def window_meta(self, episode_id, anchor):
        row = self.rows[self.index[episode_id]]
        frames = int(row['frames'])
        actions = self.arrays[self.index[episode_id]]['action_xy'].shape[0]
        available = max(0, actions - anchor)
        valid = min(self.horizon, available)
        return row, frames, int(valid)

    def window_arrays(self, episode_id, anchor):
        """Raw (unnormalized) window material: uint8 images plus float32 state."""
        position = self.index[episode_id]
        arrays = self.arrays[position]
        row, frames, valid = self.window_meta(episode_id, anchor)
        images = {}
        for camera in ('cam_top', 'cam_side'):
            previous = arrays[camera][max(0, anchor - 1)]
            current = arrays[camera][anchor]
            images[camera] = self.np.stack([previous, current], axis=0)
        state = arrays['joint_state'][anchor].astype(self.np.float32)
        # The teacher runs with n_obs_steps=2 and its observation queue holds one
        # state per frame. 'state' stays the current frame alone for the existing
        # callers; 'states' carries the same two-frame history the images do.
        states = self.np.stack([arrays['joint_state'][max(0, anchor - 1)].astype(
            self.np.float32), state], axis=0)
        actions = arrays['action_xy'][anchor:anchor + valid].astype(self.np.float32)
        return {'images': images, 'state': state, 'states': states,
                'expert_actions': actions,
                'valid': valid, 'frame_count': frames, 'cell': row['cell'],
                'episode_id': episode_id, 'anchor': anchor,
                'window_id': window_id(episode_id, anchor)}

    def build_batch(self, windows, device):
        """One (B, 2, 3, 224, 224) camera block per camera, padded action targets."""
        import torch
        batch_size = len(windows)
        if batch_size == 0:
            raise ValueError('empty batch')
        top = self.np.zeros((batch_size, 2, 3, 224, 224), dtype=self.np.float32)
        side = self.np.zeros_like(top)
        state = self.np.zeros((batch_size, 5), dtype=self.np.float32)
        expert = self.np.zeros((batch_size, self.horizon, 2), dtype=self.np.float32)
        mask = self.np.zeros((batch_size, self.horizon), dtype=self.np.float32)
        cells, ids = [], []
        for index, (episode_id, anchor) in enumerate(windows):
            window = self.window_arrays(episode_id, anchor)
            for camera, target in (('cam_top', top), ('cam_side', side)):
                raw = window['images'][camera]
                moved = self.np.ascontiguousarray(
                    raw.transpose(0, 3, 1, 2)).astype(self.np.float32) / 255.0
                target[index] = moved
            state[index] = window['state']
            valid = window['valid']
            if valid <= 0:
                raise ValueError(f'window {window["window_id"]} has no valid action lane')
            expert[index, :valid] = window['expert_actions'][:valid]
            expert[index, valid:] = window['expert_actions'][valid - 1]
            mask[index, :valid] = 1.0
            cells.append(window['cell'])
            ids.append(window['window_id'])
        images = {
            'cam_top': self.contract.normalize_images(
                'cam_top', torch.from_numpy(top).to(device)),
            'cam_side': self.contract.normalize_images(
                'cam_side', torch.from_numpy(side).to(device)),
        }
        batch = {
            'images': images,
            'state': self.contract.normalize_state(torch.from_numpy(state).to(device)),
            'state_raw': torch.from_numpy(state).to(device),
            'expert_actions': torch.from_numpy(expert).to(device),
            'action_mask': torch.from_numpy(mask).to(device),
            'window_ids': ids,
            'cells': cells,
        }
        return batch


class EpisodeSampler:
    """Episode-balanced draws over a fixed window pool; state is resumable."""

    def __init__(self, windows, seed, batch_size, steps):
        import numpy as np
        if not windows:
            raise ValueError('empty window pool')
        if batch_size < 1 or steps < 1:
            raise ValueError('batch_size and steps must be positive')
        by_episode = {}
        for episode_id, anchor in windows:
            by_episode.setdefault(episode_id, []).append((episode_id, anchor))
        self.episodes = sorted(by_episode)
        self.by_episode = {key: sorted(value) for key, value in by_episode.items()}
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.steps = int(steps)
        self.cursor = 0
        self.rng = np.random.default_rng(self.seed)

    def draw(self):
        batch = []
        for _ in range(self.batch_size):
            episode_id = self.episodes[int(self.rng.integers(0, len(self.episodes)))]
            options = self.by_episode[episode_id]
            batch.append(options[int(self.rng.integers(0, len(options)))])
        self.cursor += 1
        return batch

    def state(self):
        return {'seed': self.seed, 'cursor': self.cursor, 'batch_size': self.batch_size,
                'steps': self.steps,
                'rng': self.rng.bit_generator.state}

    def restore(self, state):
        if state['seed'] != self.seed or state['batch_size'] != self.batch_size:
            raise ValueError('sampler state belongs to a different stream')
        self.cursor = int(state['cursor'])
        self.rng.bit_generator.state = state['rng']
