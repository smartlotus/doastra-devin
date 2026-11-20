"""Read original train-only targets for the independent Objective017 audit.

No provider calls or writes. As in accept_screen, return the untransformed
action at each frozen anchor, never model output or a rounded target receipt.
"""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath

import numpy as np

from research.b1_exposure_screen_20261025.schedule import CONTRACT_ID
from research.b1_exposure_screen_20261025.staging import METADATA_SHA
from research.b1_exposure_screen_20261025.worker import SCHEDULE_SHA


def _safe_path(root, name):
    if not isinstance(name, str) or not name:
        raise ValueError('Unsafe training path')
    relative = PurePosixPath(name)
    if (relative.is_absolute() or '..' in relative.parts or '\\' in name
            or ':' in name or relative.as_posix() != name):
        raise ValueError('Unsafe training path')
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Training path escapes data root')
    return path


def load_targets(schedule_path, data_root, contract):
    """Return ``{(episode_id, frame): action.tolist()}`` from verified bytes.

    ``contract`` is the frozen pair contract loaded by the deployment caller.
    Both its schedule identity and the historical schedule pin must agree.
    Only action arrays referenced by training anchors are opened, once each.
    """
    raw = Path(schedule_path).read_bytes()
    if (contract['schedule']['sha256'] != SCHEDULE_SHA
            or hashlib.sha256(raw).hexdigest() != SCHEDULE_SHA):
        raise ValueError('Schedule identity differs')
    anchors = json.loads(raw)['anchors']
    root = Path(data_root).resolve()
    raw = _safe_path(root, 'cubeplace_contract.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != METADATA_SHA['cubeplace_contract.json']:
        raise ValueError('Original metadata differs')
    metadata = json.loads(raw)
    if metadata['contract_id'] != CONTRACT_ID:
        raise ValueError('Original training contract differs')
    ids = metadata['data']['expanded_ids']
    if len(ids) != 120 or len(set(ids)) != 120:
        raise ValueError('Expected 120 unique expanded training IDs')
    rows = {row['id']: row for row in metadata['episodes']}
    if len(rows) != len(metadata['episodes']) or not set(ids).issubset(rows):
        raise ValueError('Missing or repeated episode metadata')
    # Validate every anchor before opening any action array, including holdout
    # references appearing later in the schedule.
    seen = set()
    for anchor in anchors:
        eid, frame = anchor['episode_id'], anchor['frame']
        if eid not in ids:
            raise ValueError('Non-training anchor')
        if type(frame) is not int or frame < 0 or (eid, frame) in seen:
            raise ValueError('Invalid or repeated anchor frame')
        seen.add((eid, frame))
    arrays, targets = {}, {}
    for anchor in anchors:
        eid, frame = anchor['episode_id'], anchor['frame']
        if eid not in arrays:
            ref = rows[eid]['files']['action']
            raw = _safe_path(root, ref['path']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != ref['sha256']:
                raise ValueError('Original action differs')
            # Load the very bytes hashed, avoiding a second mutable file read.
            array = np.load(io.BytesIO(raw), allow_pickle=False)
            if (not isinstance(array, np.ndarray) or array.ndim != 2
                    or array.shape[1] != 4 or array.dtype.kind not in 'fiu'
                    or not np.isfinite(array).all()):
                raise ValueError('Invalid original action array')
            arrays[eid] = array
        if frame >= len(arrays[eid]):
            raise ValueError('Anchor frame outside original action array')
        targets[eid, frame] = arrays[eid][frame].tolist()
    return targets
