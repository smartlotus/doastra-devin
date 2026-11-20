"""G05 teacher-target cache: fixed-target distillation material.

The teacher is sampled **once, offline**. Training never runs a 100-step
diffusion chain inside the optimisation loop; it reads frozen targets from this
cache.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Running this file by path is the documented interface, and a script launch puts
# only its own directory on sys.path. Without this the documented command fails
# with ModuleNotFoundError before it can do anything.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))


def cache_root(protocol_digest, root=ROOT):
    return Path(root) / f'runs/g05_teacher_cache_{protocol_digest[:12]}'


def served_cache_root(protocol_digest, root=ROOT):
    """The aligned (executed-lane) target cache derived from a raw full cache."""
    return Path(root) / f'runs/g05_served_cache_{protocol_digest[:12]}'


def window_seed(protocol, window_id):
    """``sha256(teacher_weight_hash, protocol_id, cache_version, window_id)``."""
    payload = '|'.join([protocol['teacher']['weights_sha256'], protocol['protocol_id'],
                        str(protocol['cache']['cache_version']), window_id])
    return int.from_bytes(hashlib.sha256(payload.encode('utf-8')).digest()[:8], 'little')


def plan_cache(protocol, catalog, *, seed_prefix=None):
    """Deterministically enumerate the cache windows for this protocol."""
    strat = protocol['cache']['stratification']
    seed_text = seed_prefix or f"{protocol['protocol_id']}|cache-v{protocol['cache']['cache_version']}"
    plan = catalog.sample_stratified(
        quartiles=strat['temporal_quartiles'],
        max_per_episode_quartile=strat['max_per_episode_quartile'],
        max_windows=protocol['cache']['max_windows'],
        seed_text=seed_text)
    material = protocol['cache']['data_material']
    plan['declared_usable_windows'] = material['usable_windows']
    plan['declared_train_episodes'] = material['train_episodes']
    if plan['available_windows'] != material['usable_windows']:
        raise ValueError('bundle material disagrees with the protocol data contract: '
                         f"{plan['available_windows']} != {material['usable_windows']}")
    plan['windows'] = [
        {'episode_id': episode_id, 'anchor': anchor,
         'window_id': _window_id(episode_id, anchor)}
        for episode_id, anchor in plan['windows']]
    return plan


def _window_id(episode_id, anchor):
    return hashlib.sha256(f'{episode_id}|{anchor}'.encode('utf-8')).hexdigest()


def write_cache(root, spec, store_pixels=False):
    """Materialize one cache directory; returns the committed file list.

    By default only the teacher targets and their window binding are stored. The
    training inputs are read from the hash-verified expert material through
    WindowDataset, so duplicating 0.57 MiB of pixels per window here would add
    ~1.9 GiB that nothing reads and that could silently drift from the source it
    was copied from. ``store_pixels`` keeps that copy only when an audit run
    explicitly asks for it.
    """
    import numpy as np
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    actions = np.asarray(spec['actions'], dtype=np.float32)
    (root / 'TARGETS.npy').parent.mkdir(parents=True, exist_ok=True)
    with open(root / 'TARGETS.npy', 'wb') as stream:
        np.save(stream, actions, allow_pickle=False)
    stored = ['TARGETS.npy', 'WINDOW_IDS.txt']
    if store_pixels:
        with open(root / 'WINDOW_INPUTS.npz', 'wb') as stream:
            np.savez(stream, **spec['pixels'])
        stored.append('WINDOW_INPUTS.npz')
    (root / 'WINDOW_IDS.txt').write_text('\n'.join(spec['window_ids']) + '\n',
                                         encoding='utf-8')
    manifest = {
        'schema': 'g05-teacher-cache-manifest-v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'protocol_id': spec['protocol_id'],
        'protocol_digest': spec['protocol_digest'],
        'teacher_model_id': spec['teacher_model_id'],
        'teacher_weights_sha256': spec['teacher_weights_sha256'],
        'cache_version': spec['cache_version'],
        'mode': spec['mode'],
        'per_window_seed_rule': spec['per_window_seed_rule'],
        'targets_space': 'physical_action_space',
        'targets_shape': list(actions.shape),
        'targets_dtype': 'float32',
        'pixels_stored': store_pixels,
        'pixels_note': ('WINDOW_INPUTS.npz duplicates the expert material and is not read '
                        'by training; it is written only when an audit run asks for it'
                        if not store_pixels else
                        'pixels copied from the expert material for auditing only'),
        'row_order': ('index i of TARGETS.npy belongs to line i of WINDOW_IDS.txt'
                      + (' and to WINDOW_INPUTS.npz[i]' if store_pixels else '')),
        'window_ids': spec['window_ids'],
        'windows': spec['windows'],
        'plan': spec['plan'],
        'planned_windows': spec['planned_windows'],
        'complete': spec['complete'],
        'determinism_check': spec['determinism_check'],
        'train_split_only': True,
        'expert_material': spec['expert_material'],
        'elapsed_seconds': spec['elapsed_seconds'],
    }
    (root / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)
                                        + '\n', encoding='utf-8')
    files = {}
    for name in stored + ['MANIFEST.json']:
        files[name] = _sha256(root / name)
    receipt = {'schema': 'g05-teacher-cache-receipt-v1',
               'protocol_digest': spec['protocol_digest'],
               'sampling_contract_digest': sampling_contract_digest(spec['protocol']),
               'window_count': len(spec['window_ids']),
               'planned_windows': spec['planned_windows'],
               'complete': spec['complete'],
               'files': files,
               'targets_sha256': files['TARGETS.npy'],
               'determinism_check': spec['determinism_check']}
    (root / 'RECEIPT.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False)
                                       + '\n', encoding='utf-8')
    return receipt


def read_cache(root, protocol_digest=None, *, protocol=None):
    """Load a cache, refusing anything that would silently mis-supervise.

    With ``protocol`` the binding is to the sampling contract rather than to the
    whole protocol digest, so an unrelated revision does not invalidate hours of
    teacher sampling while a changed teacher or seed rule still does. The
    producing digest is always recorded for provenance.
    """
    import numpy as np
    root = Path(root)
    receipt_path = root / 'RECEIPT.json'
    if not receipt_path.is_file():
        raise ValueError('no teacher cache receipt; refusing to train without targets')
    receipt = json.loads(receipt_path.read_text(encoding='utf-8-sig'))
    if receipt.get('complete') is not True:
        raise ValueError(
            'teacher cache is a bounded prefix, not the registered material: '
            f"{receipt.get('window_count')} of {receipt.get('planned_windows')} windows. "
            'Training refuses it; rebuild the cache without --limit.')
    if protocol is not None:
        wanted = sampling_contract_digest(protocol)
        found = receipt.get('sampling_contract_digest')
        if found is None:
            # a cache written before this field existed: fall back to comparing the
            # declared sampling inputs directly, still refusing on any difference
            manifest_path = root / 'MANIFEST.json'
            manifest_probe = (json.loads(manifest_path.read_text(encoding='utf-8-sig'))
                              if manifest_path.is_file() else {})
            contract = sampling_contract(protocol)
            for field, key in (('teacher_model_id', 'teacher_model_id'),
                               ('teacher_weights_sha256', 'teacher_weights_sha256'),
                               ('cache_version', 'cache_version'),
                               ('mode', 'mode'),
                               ('per_window_seed_rule', 'per_window_seed_rule'),
                               ('protocol_id', 'protocol_id')):
                if manifest_probe.get(key) != contract[field]:
                    raise ValueError(
                        f'teacher cache sampling contract differs at {field}: '
                        f'{manifest_probe.get(key)!r} != {contract[field]!r}')
            receipt.setdefault('sampling_contract_digest', wanted)
        elif found != wanted:
            raise ValueError('teacher cache was sampled under a different sampling '
                             f'contract ({found[:12]} != {wanted[:12]}); the teacher, '
                             'seed rule or declared material changed, so the targets '
                             'are not reusable')
    elif protocol_digest is not None and receipt.get('protocol_digest') != protocol_digest:
        raise ValueError('teacher cache belongs to a different protocol digest')
    for name, expected in receipt['files'].items():
        if _sha256(root / name) != expected:
            raise ValueError(f'teacher cache corruption: {name}')
    manifest = json.loads((root / 'MANIFEST.json').read_text(encoding='utf-8-sig'))
    targets = np.load(root / 'TARGETS.npy', mmap_mode='r')
    if list(targets.shape)[0] != len(manifest['window_ids']):
        raise ValueError('teacher cache row/window count mismatch')
    return {'receipt': receipt, 'manifest': manifest, 'targets': targets, 'root': root}


def verify_alignment(cache, window_ids):
    """The training window order must be exactly the cached order."""
    cached = list(cache['manifest']['window_ids'])
    if cached != list(window_ids):
        raise ValueError('teacher cache does not align with the training window pool')
    return True


# ------------------------------------------------- served (executed-lane) targets
# The pre-repair DISTILLED arm compared the student's lane k against the teacher's
# raw lane k. The teacher's raw horizon starts at a[t-1] while the student's starts
# at a[t], so that pairing supervised one output with two different times. These
# helpers produce and consume the aligned ``[N, executed_chunk_length, 2]`` block
# instead, and the shape is what makes the old mistake impossible to express.

SERVED_TARGETS_FILE = 'SERVED_TARGETS.npy'


def served_targets_from_full(protocol, full):
    """Map a raw ``(..., horizon, 2)`` teacher block onto the served lanes."""
    import numpy as np
    from research.deployment_efficiency import g05_protocol as protocol_mod
    value = np.asarray(full, dtype=np.float32)
    horizon = int(protocol['information_contract']['horizon'])
    executed = int(protocol['information_contract']['executed_chunk_length'])
    if value.ndim < 2 or value.shape[-2] != horizon:
        raise ValueError(f'the raw teacher block must carry the registered horizon '
                         f'{horizon} on the second-to-last axis, got {value.shape}')
    start, end = protocol_mod.serving_slice_teacher(protocol)
    served = value[..., start:end, :]
    if served.shape[-2] != executed:
        raise ValueError(f'served targets carry {served.shape[-2]} lanes, expected '
                         f'{executed}')
    return np.ascontiguousarray(served, dtype=np.float32)


def read_historical_cache(root):
    """Load a cache read-only without binding it to the current sampling contract.

    ``read_cache`` refuses a cache whose sampling contract moved; that is right for
    training and wrong for an audit of a frozen round. This loader verifies the
    receipt hashes and labels the material as pre-repair, so a historical cache can
    be measured without ever being re-used as supervision.
    """
    import numpy as np
    root = Path(root)
    receipt = json.loads((root / 'RECEIPT.json').read_text(encoding='utf-8-sig'))
    if receipt.get('complete') is not True:
        raise ValueError(f'{root}: the historical cache is not marked complete')
    manifest = json.loads((root / 'MANIFEST.json').read_text(encoding='utf-8-sig'))
    targets_path = root / 'TARGETS.npy'
    actual = _sha256(targets_path)
    if receipt.get('targets_sha256') and actual != receipt['targets_sha256']:
        raise ValueError(f'{root}: TARGETS.npy hash {actual} does not match the receipt; '
                         'refusing to read drifted material')
    targets = np.load(targets_path, mmap_mode='r')
    if list(targets.shape)[0] != len(manifest['window_ids']):
        raise ValueError('teacher cache row/window count mismatch')
    return {'receipt': receipt, 'manifest': manifest, 'targets': targets, 'root': root,
            'receipt_sha256': _sha256(root / 'RECEIPT.json'),
            'targets_sha256': actual, 'label': 'PRE_REPAIR_CACHE'}


def write_served_cache(source_root, protocol, protocol_digest, *, out_root=None,
                       version=2, limit=None):
    """Derive the executed-lane cache from a raw full-horizon cache.

    The full 16 lanes of one window come from a single ``conditional_sample`` under
    the window's registered seed, so slicing lanes ``1:7`` is exactly what a
    re-sample followed by LeRobot's slice would produce - at zero GPU cost. The new
    cache records the source receipt/target hashes and the slice rule, so the
    derivation is auditable rather than assumed.

    ``limit`` writes a deliberately truncated cache for inspection; it is marked
    incomplete and ``read_served_cache`` refuses it, so it can never become
    training material the way the G05-C ``--limit`` cache once could.
    """
    import numpy as np
    from research.deployment_efficiency import g05_protocol as protocol_mod
    source_root = Path(source_root)
    source = read_historical_cache(source_root)
    horizon = int(protocol['information_contract']['horizon'])
    if list(source['targets'].shape)[1:] != [horizon, 2]:
        raise ValueError(f'{source_root}: the served cache is derived from a raw '
                         f'horizon-{horizon} cache, got {list(source["targets"].shape)}')
    served = served_targets_from_full(protocol, source['targets'])
    window_ids = list(source['manifest']['window_ids'])
    source_windows = list(source['manifest'].get('windows') or [])
    if len(source_windows) != len(window_ids):
        raise ValueError(f'{source_root}: the source manifest does not carry one '
                         '(episode_id, anchor) row per window id; the served cache cannot '
                         'reconstruct the training pool without it')
    truncated = limit is not None and int(limit) < len(window_ids)
    if truncated:
        keep = int(limit)
        served = served[:keep]
        window_ids = window_ids[:keep]
        source_windows = source_windows[:keep]
    out = Path(out_root) if out_root else served_cache_root(protocol_digest)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / SERVED_TARGETS_FILE, 'wb') as stream:
        np.save(stream, served, allow_pickle=False)
    (out / 'WINDOW_IDS.txt').write_text('\n'.join(window_ids) + '\n', encoding='utf-8')
    start, end = protocol_mod.serving_slice_teacher(protocol)
    manifest = {
        'schema': 'g05-served-target-cache-manifest-v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'protocol_id': protocol['protocol_id'],
        'protocol_digest': protocol_digest,
        'cache_version': int(version),
        'source_cache': str(source_root),
        'source_targets_sha256': source['targets_sha256'],
        'source_receipt_sha256': source['receipt_sha256'],
        'slice_rule': protocol_mod.SERVING_TEACHER_SLICE_RULE,
        'slice': [int(start), int(end)],
        'served_shape': list(served.shape),
        'served_dtype': 'float32',
        'row_order': f'index i of {SERVED_TARGETS_FILE} belongs to line i of WINDOW_IDS.txt',
        'window_ids': window_ids,
        'windows': source_windows,
        'planned_windows': int(len(window_ids)),
        'complete': not truncated,
        'truncated': bool(truncated),
        'source_window_count': int(len(source['manifest']['window_ids'])),
        'note': 'executed-lane teacher targets; the KD loss may only consume this shape. '
                'The window list is carried forward from the source cache, so the aligned '
                'arm trains on exactly the cached pool instead of re-planning windows.',
    }
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)
                                       + '\n', encoding='utf-8')
    files = {name: _sha256(out / name)
             for name in (SERVED_TARGETS_FILE, 'WINDOW_IDS.txt', 'MANIFEST.json')}
    receipt = {'schema': 'g05-served-target-cache-receipt-v1',
               'protocol_digest': protocol_digest,
               'source_cache': str(source_root),
               'source_targets_sha256': source['targets_sha256'],
               'window_count': int(served.shape[0]),
               'executed_chunk_length': int(served.shape[1]),
               'complete': not truncated,
               'files': files,
               'served_targets_sha256': files[SERVED_TARGETS_FILE]}
    (out / 'RECEIPT.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False)
                                      + '\n', encoding='utf-8')
    return {'root': out, 'manifest': manifest, 'receipt': receipt}


def read_served_cache(root, protocol, *, expected_window_ids=None):
    """Load a served-target cache, refusing any shape or hash drift."""
    import numpy as np
    from research.deployment_efficiency import g05_protocol as protocol_mod
    root = Path(root)
    receipt_path = root / 'RECEIPT.json'
    if not receipt_path.is_file():
        raise ValueError(f'no served-target cache receipt at {receipt_path}')
    receipt = json.loads(receipt_path.read_text(encoding='utf-8-sig'))
    if receipt.get('complete') is not True:
        raise ValueError(f'{root}: the served-target cache is marked incomplete '
                         "(a truncated inspection cache is never training material)")
    for name, expected in (receipt.get('files') or {}).items():
        if _sha256(root / name) != expected:
            raise ValueError(f'served-target cache corruption: {name}')
    manifest = json.loads((root / 'MANIFEST.json').read_text(encoding='utf-8-sig'))
    executed = int(protocol['information_contract']['executed_chunk_length'])
    start, end = protocol_mod.serving_slice_teacher(protocol)
    if manifest.get('slice') != [int(start), int(end)]:
        raise ValueError('served-target cache was sliced by a different serving contract')
    targets_path = root / SERVED_TARGETS_FILE
    if not targets_path.is_file():
        raise ValueError(f'served-target cache has no {SERVED_TARGETS_FILE}')
    targets = np.load(targets_path, mmap_mode='r')
    if list(targets.shape)[1:] != [executed, 2]:
        raise ValueError(f'served-target cache carries {list(targets.shape)}, expected '
                         f'[N, {executed}, 2]')
    if list(targets.shape)[0] != len(manifest['window_ids']):
        raise ValueError('served-target cache row/window count mismatch')
    windows = list(manifest.get('windows') or [])
    if len(windows) != len(manifest['window_ids']):
        raise ValueError('served-target cache must carry one (episode_id, anchor) row per '
                         'window id; the training pool is read from the cache')
    if expected_window_ids is not None and \
            list(manifest['window_ids']) != list(expected_window_ids):
        raise ValueError('served-target cache does not align with the training window pool')
    return {'receipt': receipt, 'manifest': manifest, 'targets': targets, 'root': root,
            'window_ids': list(manifest['window_ids']),
            'windows': [(row['episode_id'], int(row['anchor'])) for row in windows]}


def _sha256(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


# ------------------------------------------------------------- teacher device

class TeacherChunkServer:
    """Loads the frozen teacher through the verified RC0 serving path.

    The heavy MuJoCo/LeRobot imports happen inside the licensed GPU phase only;
    the offline parts of this module stay importable without them.
    """

    def __init__(self, protocol, device='cuda'):
        import sys
        sys.path.insert(0, str(ROOT / 'src'))
        from spatial.backend import RealBackend
        self.protocol = protocol
        self.backend = RealBackend(device)
        self._pin()
        self.device = device

    def _pin(self):
        from research.deployment_efficiency.g05_contract import verify_teacher_files
        drifted = verify_teacher_files(self.protocol, _sha256)
        if drifted:
            raise ValueError(f'teacher checkpoint drift before load: {drifted}')
        expected = {}
        root = Path(self.protocol['teacher']['weights_path'])
        for name, pin in self.protocol['teacher']['files'].items():
            expected[str(root / name)] = {'sha256': pin['sha256']}
        self.backend.paths['diffusion'] = root
        self.backend.expected = expected

    def load(self):
        import torch
        self.backend.load('diffusion')
        policy, pre, post, ptype = self.backend.bundle
        if ptype != 'diffusion':
            raise ValueError('the G05 teacher must be the diffusion policy')
        for parameter in policy.parameters():
            parameter.requires_grad_(False)
        policy.eval()
        self.policy, self.pre, self.post = policy, pre, post
        self.torch = torch
        return {'policy_type': ptype,
                'parameters': sum(p.numel() for p in policy.parameters()),
                'num_train_timesteps': int(policy.config.num_train_timesteps)}

    def chunk(self, observation, seed):
        """One full-horizon teacher generation from a two-frame PushT window.

        Two things matter here and both were wrong in the first draft.

        **Information parity.** The teacher runs with ``n_obs_steps = 2`` and the
        registered information contract gives the student the same two frames. The
        policy only fills its observation queues inside ``select_action``, which is
        the closed-loop single-step entry point; sampling without that bookkeeping
        leaves the queues empty and silently degrades a two-frame teacher to one
        frame. The frames are therefore pushed through the policy's own
        ``populate_queues`` before sampling.

        **Target extent.** ``generate_actions`` samples the whole ``horizon`` and
        then keeps only ``actions[:, n_obs_steps-1 : n_obs_steps-1+n_action_steps]``
        - 6 of 16 steps here. The student emits all 16, so caching the executed
        slice would drop three quarters of the supervision target. The full 16-step
        sequence is cached; the executed slice is recovered downstream by the same
        index rule the policy uses.
        """
        import numpy as np
        torch = self.torch
        from lerobot.policies.utils import build_inference_frame, populate_queues
        from lerobot.utils.constants import ACTION, OBS_IMAGES
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        self.policy.reset()
        with torch.inference_mode():
            for frame_observation in observation:
                frame = build_inference_frame(observation=frame_observation,
                                              ds_features=self.backend.meta.features,
                                              device=self.backend.device)
                tensor = self.pre(frame)
                tensor.pop(ACTION, None)
                if self.policy.config.image_features:
                    tensor = dict(tensor)
                    tensor[OBS_IMAGES] = torch.stack(
                        [tensor[key] for key in self.policy.config.image_features], dim=-4)
                self.policy._queues = populate_queues(self.policy._queues, tensor)
            queued = {key: torch.stack(list(self.policy._queues[key]), dim=1)
                      for key in self.policy._queues if key != ACTION
                      and len(self.policy._queues[key])}
            expected = int(self.policy.config.n_obs_steps)
            for key, value in self.policy._queues.items():
                if key == ACTION:
                    continue
                if len(value) != expected:
                    raise ValueError(f'teacher queue {key} holds {len(value)} frames, '
                                     f'expected n_obs_steps={expected}; the cache must '
                                     'not degrade the teacher to a shorter history')
            model = self.policy.diffusion
            global_cond = model._prepare_global_conditioning(queued)
            full = model.conditional_sample(batch_size=1,
                                            global_cond=global_cond, noise=None)
            value = self.post(full)
            if isinstance(value, dict):
                value = value['action']
            actions = value[0].detach().cpu().numpy()
        if actions.shape != (16, 2):
            raise ValueError(f'unexpected teacher chunk shape {actions.shape}; '
                             'the cache stores the full horizon of 16 steps')
        if not np.isfinite(actions).all():
            raise ValueError('non-finite teacher action chunk')
        return actions.astype(np.float32)

    def close(self):
        if getattr(self, 'backend', None) is not None:
            self.backend.close()
            self.backend = None


def materialize(protocol, protocol_digest, catalog, plan, *, dry_run=True, limit=None,
                server_factory=None, progress=None, root=ROOT, dataset=None,
                store_pixels=False):
    """Build the cache from a plan. ``dry_run`` stops after the first window.

    ``catalog`` answers planning questions (``windows_of``); ``dataset`` is the
    :class:`~research.deployment_efficiency.g05_data.WindowDataset` that actually
    reads window material. They are different classes on purpose - the catalog is
    metadata only and holds no arrays - so the caller must supply both, and a
    missing dataset is an error rather than a silent fallback.
    """
    import numpy as np
    root = cache_root(protocol_digest, root)
    if dry_run:
        return {'dry_run': True, 'root': str(root),
                'planned_windows': len(plan['windows']),
                'first_windows': plan['windows'][:5],
                'cap_binding': plan['cap_binding'],
                'available_windows': plan['available_windows'],
                'requested_max_windows': plan['requested_max_windows']}

    if dataset is None:
        raise ValueError('materialize needs a WindowDataset for window material; '
                         'WindowCatalog carries metadata only and cannot serve '
                         'window_arrays()')
    if not hasattr(dataset, 'window_arrays'):
        raise TypeError(f'dataset must provide window_arrays(); got {type(dataset).__name__}')

    server = None
    started = time.monotonic()
    window_ids, windows, pixel_blocks, actions = [], [], {}, []
    try:
        if server_factory is None:
            server = TeacherChunkServer(protocol, device='cuda')
        else:
            server = server_factory(protocol)
        load_info = server.load()
        selected = plan['windows'] if limit is None else plan['windows'][:limit]
        if not selected:
            raise ValueError('the cache plan is empty; refusing to write an empty cache')
        for index, window in enumerate(selected):
            episode_id, anchor = window['episode_id'], window['anchor']
            material = dataset.window_arrays(episode_id, anchor)
            observation = _observation(material)
            seed = window_seed(protocol, window['window_id'])
            chunk = server.chunk(observation, seed)
            actions.append(chunk)
            # A cache build is hours of unattended GPU work. Writing the cursor on
            # every window is what makes the run observable from the read-only
            # monitor instead of looking identical to a stage that never started.
            _write_heartbeat(root, protocol_digest, index + 1, len(selected),
                             time.monotonic() - started)
            if store_pixels:
                for camera, block in material['images'].items():
                    pixel_blocks.setdefault(camera, []).append(block)
            window_ids.append(window['window_id'])
            windows.append({'window_id': window['window_id'], 'episode_id': episode_id,
                            'anchor': int(anchor), 'cell': material['cell'],
                            'temporal_quartile': _quartile(catalog, episode_id, anchor,
                                                           protocol), 'seed': seed})
            if progress is not None and (index + 1) % 50 == 0:
                progress(index + 1, len(selected))
        # determinism check: resample the first window and require bit equality
        first = selected[0]
        replay = server.chunk(_observation(dataset.window_arrays(first['episode_id'],
                                                                 first['anchor'])),
                              window_seed(protocol, first['window_id']))
        identical = bool(np.array_equal(replay, actions[0]))
        if not identical:
            raise ValueError('teacher sampling is not reproducible for a fixed seed; '
                             'the cache refuses to commit')
        pixels = ({camera: np.stack(blocks) for camera, blocks in pixel_blocks.items()}
                  if store_pixels else None)
        # A bounded prefix writes a real, self-consistent cache directory. Mark it
        # incomplete so training can refuse it: an unreceipted partial cache must
        # never be mistaken for the registered full material.
        complete = limit is None and len(selected) == len(plan['windows'])
        receipt = write_cache(root, {
            'protocol': protocol,
            'protocol_id': protocol['protocol_id'],
            'protocol_digest': protocol_digest,
            'teacher_model_id': protocol['teacher']['model_id'],
            'teacher_weights_sha256': protocol['teacher']['weights_sha256'],
            'cache_version': protocol['cache']['cache_version'],
            'mode': protocol['cache']['mode'],
            'per_window_seed_rule': protocol['cache']['per_window_seed'],
            'actions': np.stack(actions),
            'pixels': pixels,
            'window_ids': window_ids,
            'windows': windows,
            'plan': {key: value for key, value in plan.items() if key != 'windows'},
            'planned_windows': len(plan['windows']),
            'complete': complete,
            'determinism_check': {'replayed_window': window_ids[0], 'bit_identical': True},
            'expert_material': protocol['cache']['data_material'],
            'elapsed_seconds': round(time.monotonic() - started, 3),
        }, store_pixels=store_pixels)
        receipt['teacher_load'] = load_info
        # The realized number of teacher forward passes. Cache cost is dominated
        # by this count, so the receipt records it rather than leaving the cost
        # of a run to be estimated after the fact.
        receipt['teacher_calls'] = len(selected) + 1
        receipt['seconds_per_window'] = round(
            (time.monotonic() - started) / max(1, len(selected)), 4)
        _write_heartbeat(root, protocol_digest, len(selected), len(selected),
                         time.monotonic() - started,
                         status='COMPLETE' if complete else 'INCOMPLETE_PREFIX')
        return receipt
    finally:
        if server is not None:
            server.close()


def sampling_contract(protocol):
    """Exactly the inputs that determine what the cached targets *are*.

    A cache is 1.5 GPU hours of teacher sampling. Binding its validity to the
    whole protocol digest would throw that away every time an unrelated field
    moves - a budget revision, a heartbeat, a monitor. Binding it to these fields
    keeps the guarantee that matters: same teacher weights, same seed rule, same
    version, same mode, same declared material. Change any of them and the cache
    is refused, which is the case that must never be papered over.
    """
    return {
        'protocol_id': protocol['protocol_id'],
        'teacher_model_id': protocol['teacher']['model_id'],
        'teacher_weights_sha256': protocol['teacher']['weights_sha256'],
        'cache_version': protocol['cache']['cache_version'],
        'mode': protocol['cache']['mode'],
        'per_window_seed_rule': protocol['cache']['per_window_seed'],
        'data_material': protocol['cache']['data_material'],
        'information_contract': protocol['information_contract'],
    }


def sampling_contract_digest(protocol):
    payload = json.dumps(sampling_contract(protocol), sort_keys=True, ensure_ascii=False,
                         separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _sampling_contract_ok(root, receipt, protocol):
    """True when a recorded cache is usable under this protocol's sampling contract.

    New caches carry the digest outright. One written before the field existed is
    checked field by field against its manifest, and still refused on any
    difference; it is never accepted merely for lacking the field.
    """
    wanted = sampling_contract_digest(protocol)
    found = receipt.get('sampling_contract_digest')
    if found is not None:
        return found == wanted
    manifest_path = Path(root) / 'MANIFEST.json'
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return False
    contract = sampling_contract(protocol)
    for field, key in (('teacher_model_id', 'teacher_model_id'),
                       ('teacher_weights_sha256', 'teacher_weights_sha256'),
                       ('cache_version', 'cache_version'),
                       ('mode', 'mode'),
                       ('per_window_seed_rule', 'per_window_seed_rule'),
                       ('protocol_id', 'protocol_id')):
        if manifest.get(key) != contract[field]:
            return False
    if manifest.get('expert_material') != contract['data_material']:
        return False
    return True


def find_cache(protocol, digest, *, root=ROOT):
    """Locate a cache usable under the current protocol.

    Prefers the directory named for this digest. Otherwise accepts any recorded
    cache whose sampling contract matches exactly, so an unrelated protocol
    revision does not force re-sampling the teacher, while a changed teacher or
    seed rule still refuses.
    """
    here = cache_root(digest, root)
    if (here / 'RECEIPT.json').is_file():
        return here, 'current_digest'
    for candidate in sorted(Path(root).glob('runs/g05_teacher_cache_*')):
        receipt_path = candidate / 'RECEIPT.json'
        if not receipt_path.is_file():
            continue
        try:
            receipt = json.loads(receipt_path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            continue
        if receipt.get('complete') is True and _sampling_contract_ok(candidate, receipt,
                                                                     protocol):
            return candidate, (f'sampling_contract_match:'
                               f'{receipt.get("protocol_digest")}')
    return here, 'absent'


def _write_heartbeat(root, protocol_digest, done, total, elapsed, status='RUNNING'):
    """Publish the sampling cursor. Best effort: never fail a run over telemetry."""
    try:
        payload = {'schema': 'g05-teacher-cache-heartbeat-v1',
                   'protocol_digest': protocol_digest,
                   'stage': 'G05-C teacher-target cache',
                   'status': status,
                   'windows_done': int(done), 'windows_total': int(total),
                   'elapsed_seconds': round(float(elapsed), 2),
                   'seconds_per_window': round(float(elapsed) / max(1, done), 4),
                   'eta_seconds': (round(float(elapsed) / max(1, done) * (total - done), 1)
                                   if done else None),
                   'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        path = Path(root) / 'heartbeat.json'
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n',
                       encoding='utf-8')
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError):
        pass


def _quartile(catalog, episode_id, anchor, protocol):
    total = max(1, catalog.windows_of(episode_id))
    position = min(total - 1, max(0, anchor - 1))
    quartiles = int(protocol['cache']['stratification']['temporal_quartiles'])
    return min(quartiles - 1, position * quartiles // total)


def _observation(material):
    """The two PushT observation frames a window hands to the teacher.

    A list of two frames, oldest first, because the teacher runs with
    ``n_obs_steps = 2`` and the registered contract gives the student the same two
    frames. Feeding it only the current frame would make the student the only
    party running on a degraded history.
    """
    def frame(position):
        states = material['states']
        return {'cam_top': material['images']['cam_top'][position],
                'cam_side': material['images']['cam_side'][position],
                'Rotation': float(states[position][0]),
                'Pitch': float(states[position][1]),
                'Elbow': float(states[position][2]),
                'Wrist_Pitch': float(states[position][3]),
                'Wrist_Roll': float(states[position][4])}
    return [frame(0), frame(1)]


def main(argv=None):
    """CLI: plan-only by default; a real build needs its own authorization.

    ``--dry-run`` is accepted for explicitness and is the default. Nothing is
    sampled unless ``--execute`` is given together with an authorization bound to
    the frozen protocol digest, so a cache can never be built by accident.
    """
    import argparse
    import time
    from research.deployment_efficiency import execution, g05_data, g05_protocol
    from research.deployment_efficiency.g05_contract import (NormalizationContract,
                                                             verify_teacher_files)
    from research.deployment_efficiency.g05_train import read_json, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default=str(
        ROOT / 'reports/deployment_direction_20261003/G05_PROTOCOL.json'))
    parser.add_argument('--dry-run', action='store_true',
                        help='plan only (this is the default behaviour)')
    parser.add_argument('--execute', action='store_true',
                        help='actually sample the teacher; requires an authorization '
                             'bound to this protocol digest with the '
                             'teacher-target-cache action')
    parser.add_argument('--max-windows', type=int, default=None,
                        help='registered cap on materialized windows; must not exceed '
                             'cache.max_windows in the frozen protocol, and the plan '
                             'is bound to it (this is the documented interface)')
    parser.add_argument('--run', default=None,
                        help='run directory holding authorization.json')
    parser.add_argument('--limit', type=int, default=None,
                        help='sample only the first N windows (bounded prefix)')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--with-pixels', action='store_true',
                        help='also copy the expert pixels into the cache (~0.57 MiB per '
                             'window, ~1.9 GiB at full material) for auditing; training '
                             'never reads them and the default is to omit them')
    args = parser.parse_args(argv)

    protocol = g05_protocol.load_protocol(args.protocol)
    digest = g05_protocol.protocol_digest(protocol)
    drifted = g05_protocol.check_source_closure(protocol['source_closure'])
    if drifted:
        raise SystemExit(f'source closure drift before caching: {drifted}')
    teacher_drift = verify_teacher_files(protocol, g05_protocol.sha256_file)
    if teacher_drift:
        raise SystemExit(f'teacher checkpoint drift before caching: {teacher_drift}')
    contract = NormalizationContract.from_protocol(protocol)
    bundle = read_json(ROOT / protocol['cache']['data_material']['bundle'])
    catalog = g05_data.WindowCatalog(bundle, 'train')
    plan = plan_cache(protocol, catalog)
    if args.max_windows is not None:
        # The documented interface passes the registered cap explicitly. It may
        # lower the plan but never raise it past the frozen protocol, and a cap
        # below the available material is recorded as the binding reason.
        if args.max_windows > protocol['cache']['max_windows']:
            raise SystemExit(f"--max-windows {args.max_windows} exceeds the frozen "
                             f"cache.max_windows {protocol['cache']['max_windows']}")
        if args.max_windows < len(plan['windows']):
            plan = dict(plan, windows=plan['windows'][:args.max_windows],
                        cap_binding='cli_max_windows')
    run = Path(args.run) if args.run else cache_root(digest)
    if not args.execute:
        summary = materialize(protocol, digest, catalog, plan, dry_run=True)
        summary.update({'digest': digest, 'run': str(run),
                        'authorization_present': (run / 'authorization.json').is_file(),
                        'mode': 'dry-run (nothing was sampled)'})
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    auth_path = run / 'authorization.json'
    if not auth_path.is_file():
        raise SystemExit(f'no authorization at {auth_path}; the run owner must mint one '
                         'bound to this protocol digest before the cache may be built')
    auth = read_json(auth_path)
    cap = execution.check_authorization(auth, action='teacher-target-cache',
                                        protocol_digest=digest, run_root=run)
    budget = execution.Budget(run, cap)
    started = time.monotonic()
    # The sampling path needs window material, which lives on WindowDataset;
    # WindowCatalog only carries the planning metadata.
    dataset = g05_data.WindowDataset(bundle, contract, bundle['train_ids'],
                                     horizon=protocol['information_contract']['horizon'])

    def progress(done, total):
        print(f'teacher cache {done}/{total}', flush=True)

    receipt = materialize(protocol, digest, catalog, plan, dry_run=False,
                          limit=args.limit, progress=progress, dataset=dataset,
                          store_pixels=args.with_pixels)
    budget.charge('teacher-target-cache', time.monotonic() - started)
    receipt['budget_spent_seconds'] = round(budget.state['spent_seconds'], 2)
    write_json(run / 'RECEIPT.json', receipt)
    print(json.dumps({key: receipt[key] for key in
                      ('schema', 'window_count', 'targets_sha256',
                       'determinism_check', 'budget_spent_seconds')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
