"""Packet-compatible writes, with archive reservation and metadata published last."""
import json
import numpy as np
from pathlib import Path
from research.matched_labeler.packet import encode, fingerprint
from . import io


def dump(path, value, *, store=None):
    store = store or io.STORE
    path = store.own(path)
    if path.suffix:
        raise ValueError('Packet identity must be an extensionless stem')
    archive, meta = path.with_suffix('.npz'), path.with_suffix('.json')
    if archive.exists() or meta.exists():
        raise FileExistsError('Consumed/partial packet; never overwrite or replay')
    node, arrays = encode(value)
    digest = fingerprint(node, arrays)
    envelope = dict(schema='matched-labeler-packet-v1', tree=node, fingerprint=digest,
                    archive_sha256='0' * 64, array_count=len(arrays),
                    logical_array_bytes=sum(a.nbytes for a in arrays.values()))
    metadata_bound = len((json.dumps(envelope, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode('utf8'))
    archive_bound = sum(a.nbytes + 8192 for a in arrays.values()) + 65536
    combined = archive_bound + metadata_bound
    store.capacity(combined, combined if store.is_raw(path) else 0)
    with store.atomic(archive, archive_bound) as f:
        np.savez_compressed(f, **arrays)
    envelope['archive_sha256'] = io.sha(archive)
    store.write(meta, envelope)
    return digest
