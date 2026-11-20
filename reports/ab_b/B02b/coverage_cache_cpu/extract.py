"""Bounded CPU condition-cache extraction; no model, native or provider imports.

The caller verifies the frozen spec and archive envelopes, supplies the exact
CPU encoder and owns attempted-call reservations and elapsed-time accounting.
This module calls guard immediately before each one-window encode, never retries
an encode and commits only a complete new cache. Labels remain physical metres.
"""
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import zipfile

import numpy as np

from .serving import CAMERAS, STATE_NAMES, prepare_history


MIB = 1024**2
HISTORICAL_CAP = 512*MIB
RECOVERY_CAP = 96*MIB
ROOTS = (('b02ag-r02', 234, 49), ('b02ag-r19', 120, 99),
         ('b02ag-r20', 120, 129), ('b02ag-r21', 534, 77))
LEARNER_FIELDS = ['cam_top', 'cam_side', 'joint_state', 'action_xy']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def array_sha(array):
    return sha256(memoryview(np.ascontiguousarray(array)).cast('B')).hexdigest()


def array_proof(array):
    return dict(sha256=array_sha(array), bytes=array.nbytes,
                dtype=str(array.dtype), shape=list(array.shape))


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def hex_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def safe_name(name):
    return isinstance(name, str) and name not in ('', '.', '..') and Path(name).name == name and not any(c in name for c in '/\\:')


def load_arrays(raw, layouts, cap, *, exact):
    """Validate selected NPY headers and expansion before allocating.

    Original episodes may retain privileged members. Their bodies are never
    opened or decoded; recovery members must contain exactly the six fields.
    """
    require(len(raw) <= 64*MIB, 'compressed NPZ capacity exceeded')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        infos = archive.infolist()
        names = [i.filename for i in infos]
        expected = {n+'.npy' for n in layouts}
        require(len(names) == len(set(names)) and len(names) <= 128
                and all(safe_name(n) and n.endswith('.npy') for n in names)
                and expected <= set(names) and (not exact or set(names) == expected),
                'NPZ member inventory differs')
        total = 0
        for name, (shapes, dtype) in layouts.items():
            info = archive.getinfo(name+'.npy')
            total += info.file_size
            require(total <= cap+4096*len(layouts) and not info.is_dir()
                    and not stat.S_ISLNK(info.external_attr >> 16) and not info.flag_bits & 1
                    and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED), 'unsafe or oversized NPZ member')
            with archive.open(info) as stream:
                version = np.lib.format.read_magic(stream)
                require(version in ((1, 0), (2, 0)), 'unsupported NPY header')
                reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, fortran, actual = reader(stream, max_header_size=4096)
                require(not actual.hasobject and not fortran and actual == np.dtype(dtype)
                        and shape in shapes and all(type(n) is int and n >= 0 for n in shape),
                        'NPY shape/dtype/order differs: '+name)
                require(math.prod(shape)*actual.itemsize+stream.tell() == info.file_size,
                        'NPY payload length differs')
        require(sum(math.prod(s[0])*np.dtype(d).itemsize for s, d in layouts.values()) <= cap,
                'array capacity exceeded')
    with np.load(io.BytesIO(raw), allow_pickle=False, max_header_size=4096) as archive:
        arrays = {name: archive[name] for name in layouts}
    require(sum(a.nbytes for a in arrays.values()) <= cap, 'expanded array capacity exceeded')
    for array in arrays.values():
        require(array.dtype.kind not in 'f' or np.isfinite(array).all(), 'nonfinite source array')
        array.setflags(write=False)
    return arrays


def frames_at(top, side, joints, indices):
    frames = []
    for index in indices:
        frame = {c: a[index] for c, a in zip(CAMERAS, (top, side))}
        frame.update(zip(STATE_NAMES, joints[index]))
        frames.append(frame)
    return frames


def recovery_arrays(raw, pin, cut, count, bounds):
    """Validate one approved recovery root, with no encoder execution."""
    require(proof(raw) == pin['archive_npz'], 'recovery NPZ hash differs')
    layouts = {c: ([(count, 2, 224, 224, 3)], np.uint8) for c in CAMERAS}
    layouts.update(joints=([(count, 2, 5)], np.float64), actions=([(count, 6, 2)], np.float32),
                   steps=([(count,)], np.int64), input_sha256=([(count,)], 'U64'))
    source = load_arrays(raw, layouts, RECOVERY_CAP, exact=True)
    require({k: array_proof(v) for k, v in source.items()} == pin['arrays'], 'recovery approved array proof differs')
    require(np.array_equal(source['steps'], cut+6*np.arange(count, dtype=np.int64))
            and np.all(source['steps']+6 <= 1000), 'recovery window clock differs')
    require(np.all(source['actions'] >= bounds[0]) and np.all(source['actions'] <= bounds[1]),
            'recovery physical labels outside envelope')
    return source


def extract(spec, historical_root: Path, recovery_members: dict[str, bytes], encode,
            output: Path, guard) -> dict:
    """Write one new complete NPZ and return compact proofs (see IMPLEMENTATION)."""
    output = Path(output)
    require(not output.exists(), 'output exists; automatic cache resume/replacement forbidden')
    manifest = spec['historical_manifest']
    require(manifest['schema'] == 'ab-b-bottleneck-input-v1' and manifest['version'] == 1
            and manifest['private'] is True and manifest['learner_fields'] == LEARNER_FIELDS,
            'historical manifest or learner fields differ')
    episodes, roots, audited = manifest['episodes'], spec['recovery_roots'], spec['recovery_audit']
    require(len(episodes) == 28 and len(roots) == len(audited) == 4, 'root count differs')
    require([r['root_id'] for r in roots] == [r[0] for r in ROOTS]
            and [r['root_id'] for r in audited] == [r[0] for r in ROOTS], 'recovery order differs')
    require(len({r['physical_root_sha256'] for r in roots}) == 4, 'duplicate recovery physical root')
    expected_members = {r[0]+'_RECOVERED.npz' for r in ROOTS}
    require(set(recovery_members) == expected_members, 'recovery member inventory differs')
    require(len({r['ancestor'] for r in episodes}) == 28
            and all(hex_digest(r['ancestor']) and r['partition'] in ('train', 'validation') for r in episodes),
            'invalid historical ancestry/partition')
    require(sum(r['h6_windows'] for r in episodes if r['partition'] == 'train') == 945
            and sum(r['h6_windows'] for r in episodes if r['partition'] == 'validation') == 223
            and sum(r['partition'] == 'train' for r in episodes) == 24,
            'historical split differs')
    stats_raw = (Path(historical_root)/'ACTION_STATS.json').read_bytes()
    require(proof(stats_raw) == manifest['action_stats'], 'action statistics bytes differ')
    stats = json.loads(stats_raw)
    require(stats == spec['action_stats'] and stats['schema'] == 'fte-action-stats-v1'
            and stats['episodes'] == 24, 'action statistics identity differs')
    minimum = np.asarray(stats['action']['min'], dtype=np.float32)
    maximum = np.asarray(stats['action']['max'], dtype=np.float32)
    span = maximum-minimum
    require(minimum.shape == maximum.shape == (2,) and np.isfinite(minimum).all()
            and np.isfinite(span).all() and np.all(span > 0), 'invalid original min/span')
    bounds = np.asarray(spec['action_bounds_m'], dtype=np.float64)
    require(bounds.shape == (2, 2) and np.isfinite(bounds).all() and np.all(bounds[0] < bounds[1]),
            'invalid physical recovery action bounds')
    arrays = dict(conditions=np.empty((1522, 266), np.float32), labels=np.empty((1522, 6, 2), np.float32),
                  train=np.empty(1522, bool), source_kind=np.empty(1522, 'U16'),
                  ancestors=np.empty(1522, 'U64'), anchors=np.empty(1522, np.int64),
                  history_sha256=np.empty(1522, 'U64'), minimum=minimum, span=span)
    cursor, completed_calls, seen, receipts = 0, 0, set(), []

    def append(kind, ancestor, step, label, frames, is_train, expected_history=None):
        nonlocal cursor, completed_calls
        key = (kind, ancestor, step)
        require(key not in seen and cursor < 1522, 'duplicate/oversized window inventory')
        prepared, history_sha = prepare_history(*frames, previous_step=max(0, step-1), current_step=step)
        require(expected_history is None or history_sha == expected_history, 'history proof differs')
        for frame in prepared:
            require(set(frame) == {*CAMERAS, *STATE_NAMES}, 'privileged encoder inputs')
            for camera in CAMERAS:
                frame[camera].setflags(write=False)
        # Reserve attempts and enforce elapsed time inside the caller wrapper.
        guard()
        condition = encode(prepared)
        completed_calls += 1
        require(isinstance(condition, np.ndarray) and condition.shape == (266,)
                and condition.dtype == np.float32 and np.isfinite(condition).all(), 'encoder condition ABI differs')
        arrays['conditions'][cursor] = condition
        arrays['labels'][cursor] = label
        arrays['train'][cursor] = is_train
        arrays['source_kind'][cursor] = kind
        arrays['ancestors'][cursor] = ancestor
        arrays['anchors'][cursor] = step
        arrays['history_sha256'][cursor] = history_sha
        seen.add(key)
        cursor += 1

    historical_root = Path(historical_root).resolve(strict=True)
    for row in episodes:
        guard()
        require(safe_name(row['file']), 'unsafe historical filename')
        path = (historical_root/row['file']).resolve(strict=True)
        require(path.is_relative_to(historical_root) and path.stat().st_size == row['bytes']
                and row['bytes'] <= 64*MIB, 'historical path/size differs')
        raw = path.read_bytes()
        require(proof(raw) == {k: row[k] for k in ('bytes', 'sha256')}, 'historical NPZ hash differs')
        n, count = row['steps'], row['h6_windows']
        require(type(n) is int and 0 < n <= 1000 and type(count) is int and count == n//6,
                'historical window clock differs')
        layouts = {c: ([(n+1, 224, 224, 3)], np.uint8) for c in CAMERAS}
        layouts.update(joint_state=([(n+1, 5)], np.float32), action_xy=([(n, 2), (n+1, 2)], np.float32))
        source = load_arrays(raw, layouts, HISTORICAL_CAP, exact=False)
        del raw
        indices = sorted({i for step in range(0, count*6, 6) for i in (max(0, step-1), step)})
        require(row['selected_frame_indices'] == indices, 'historical selected clock differs')
        for camera in CAMERAS:
            pin = row['selected_cameras'][camera]
            digest = sha256()
            for index in indices:
                digest.update(memoryview(source[camera][index]).cast('B'))
            require(pin == dict(shape=list(source[camera].shape), dtype='uint8',
                                selected_frame_bytes=len(indices)*224*224*3,
                                selected_frame_sha256=digest.hexdigest()), 'historical selected RGB proof differs')
        labels = source['action_xy'][:count*6].reshape(count, 6, 2)
        require(array_sha(labels) == row['executed_h6_label_sha256'], 'historical executed H6 label proof differs')
        start = cursor
        for wi in range(count):
            step = wi*6
            frames = frames_at(source['cam_top'], source['cam_side'], source['joint_state'], (max(0, step-1), step))
            append('historical', row['ancestor'], step, labels[wi], frames, row['partition'] == 'train')
        receipts.append(dict(source_kind='historical', ancestor=row['ancestor'], partition=row['partition'],
                             windows=count, source_npz={k: row[k] for k in ('bytes', 'sha256')},
                             arrays={k: array_proof(v[start:cursor]) for k, v in arrays.items() if v.ndim > 1 or k not in ('minimum', 'span')}))
        del source, labels, frames
    for root, pin, (name, cut, count) in zip(roots, audited, ROOTS):
        guard()
        ancestor = root['physical_root_sha256']
        require(hex_digest(ancestor) and root['cut_after_executed_control'] == cut and pin['full_windows'] == count,
                'recovery ancestry/cut/count differs')
        raw = recovery_members[name+'_RECOVERED.npz']
        source = recovery_arrays(raw, pin, cut, count, bounds)
        start = cursor
        for wi in range(count):
            step = int(source['steps'][wi])
            expected_history = str(source['input_sha256'][wi])
            require(hex_digest(expected_history), 'invalid recovery history digest')
            frames = frames_at(source['cam_top'][wi], source['cam_side'][wi], source['joints'][wi], (0, 1))
            append('recovery', ancestor, step, source['actions'][wi], frames, True, expected_history)
        receipts.append(dict(source_kind='recovery', root_id=name, ancestor=ancestor, partition='train', windows=count,
                             initial_student_visited_windows=1, later_teacher_visited_windows=count-1,
                             source_npz=pin['archive_npz'], source_arrays=pin['arrays'],
                             arrays={k: array_proof(v[start:cursor]) for k, v in arrays.items() if k not in ('minimum', 'span')}))
        del source, frames
    require(cursor == completed_calls == len(seen) == 1522 and arrays['train'].sum() == 1299,
            'completed cache inventory differs')
    guard()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w+b', prefix=output.name+'.', suffix='.tmp', dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        with np.load(temporary, allow_pickle=False) as check:
            require(set(check.files) == set(arrays) and all(array_proof(check[k]) == array_proof(v) for k, v in arrays.items()),
                    'written cache readback differs')
        guard()
        require(not output.exists(), 'output appeared during extraction')
        # Hard-link creates the public name atomically without replacing a file.
        os.link(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return dict(status='COMPLETE', schema='ab-b-coverage-condition-cache-v1', total_windows=cursor,
                unique_windows=len(seen), encoder_calls=completed_calls, historical_windows=1168,
                historical_train_windows=945, historical_validation_windows=223, recovery_train_windows=354,
                train_windows=1299, validation_windows=223, initial_student_visited_windows=4,
                later_teacher_visited_windows=350, teacher_queries=0, policy_queries=0,
                physics_controls=0, optimizer_updates=0, normalization_applied=False,
                arrays={k: array_proof(v) for k, v in arrays.items()}, roots=receipts,
                output=dict(path=output.name, **proof(output.read_bytes())), automatic_resume=False)
