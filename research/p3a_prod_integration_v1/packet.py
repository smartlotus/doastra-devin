"""Explicit packet trees: no pickle, native/model imports or RNG side effects."""
from collections import deque
from pathlib import Path
import hashlib
import json
import os
import numpy as np


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def encode(value, arrays=None, tensor_module=None):
    arrays = {} if arrays is None else arrays
    if tensor_module is not None and isinstance(value, tensor_module.Tensor):
        name = str(len(arrays))
        arrays[name] = value.detach().cpu().numpy().copy()
        return dict(kind='tensor', key=name, device=str(value.device), dtype=str(value.dtype)), arrays
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError('Object arrays are not packet evidence')
        name = str(len(arrays))
        arrays[name] = value.copy()
        return dict(kind='array', key=name), arrays
    if isinstance(value, np.generic):
        return encode(value.item(), arrays, tensor_module)
    if isinstance(value, bytes):
        name = str(len(arrays))
        arrays[name] = np.frombuffer(value, dtype=np.uint8).copy()
        return dict(kind='bytes', key=name), arrays
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError('Packet dictionaries require explicit string keys')
        items = {key: encode(item, arrays, tensor_module)[0] for key, item in value.items()}
        return dict(kind='dict', items=items), arrays
    if isinstance(value, (tuple, list, deque)):
        kind = 'deque' if isinstance(value, deque) else 'tuple' if isinstance(value, tuple) else 'list'
        result = dict(kind=kind, items=[encode(item, arrays, tensor_module)[0] for item in value])
        if kind == 'deque':
            result['maxlen'] = value.maxlen
        return result, arrays
    if value is None or type(value) in (str, bool, int, float):
        canonical(value)  # Reject nonfinite floats.
        return dict(kind='scalar', value=value), arrays
    raise TypeError('Unqualified packet object: ' + type(value).__name__)


def decode(node, arrays, tensor_module=None):
    kind = node['kind']
    if kind == 'scalar':
        return node['value']
    if kind == 'dict':
        return {key: decode(value, arrays, tensor_module) for key, value in node['items'].items()}
    if kind in ('tuple', 'list', 'deque'):
        items = [decode(item, arrays, tensor_module) for item in node['items']]
        return tuple(items) if kind == 'tuple' else deque(items, maxlen=node['maxlen']) if kind == 'deque' else items
    if kind == 'bytes':
        return arrays[node['key']].tobytes()
    if kind == 'array':
        return arrays[node['key']].copy()
    if kind == 'tensor':
        if tensor_module is None:
            raise TypeError('Tensor decode requires the actual admitted runtime')
        result = tensor_module.from_numpy(arrays[node['key']].copy()).to(node['device'])
        if str(result.dtype) != node['dtype']:
            raise ValueError('Restored tensor dtype changed')
        return result
    raise ValueError('Unknown packet tree kind')


def fingerprint(node, arrays):
    digest = hashlib.sha256(canonical(node).encode('utf8'))
    for key in sorted(arrays, key=int):
        value = np.ascontiguousarray(arrays[key])
        digest.update(canonical(dict(key=key, dtype=value.dtype.str, shape=list(value.shape))).encode('utf8'))
        digest.update(value.tobytes())
    return digest.hexdigest()


def dump(path, value, tensor_module=None, fail_after_archive=False):
    path = Path(path)
    if path.suffix:
        raise ValueError('Packet path is an extensionless stem')
    meta, archive = path.with_suffix('.json'), path.with_suffix('.npz')
    if meta.exists() or archive.exists():
        raise FileExistsError('Packet identity already consumed')
    node, arrays = encode(value, tensor_module=tensor_module)
    digest = fingerprint(node, arrays)
    path.parent.mkdir(parents=True, exist_ok=True)
    with archive.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    if fail_after_archive:raise OSError('CPU injected archive-only packet failure')
    envelope = dict(schema='matched-labeler-packet-v1', tree=node, fingerprint=digest,
                    archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                    array_count=len(arrays), logical_array_bytes=sum(value.nbytes for value in arrays.values()))
    with meta.open('x', encoding='utf8') as stream:
        stream.write(json.dumps(envelope, ensure_ascii=False, indent=2, allow_nan=False))
        stream.flush()
        os.fsync(stream.fileno())
    return digest


def load_evidence(path):
    path = Path(path)
    envelope = json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))
    archive = path.with_suffix('.npz')
    if envelope['schema'] != 'matched-labeler-packet-v1':
        raise ValueError('Packet schema differs')
    if hashlib.sha256(archive.read_bytes()).hexdigest() != envelope['archive_sha256']:
        raise ValueError('Packet archive hash differs')
    with np.load(archive, allow_pickle=False) as values:
        arrays = {name: values[name].copy() for name in values.files}
    if len(arrays) != envelope['array_count'] or fingerprint(envelope['tree'], arrays) != envelope['fingerprint']:
        raise ValueError('Packet tree or array identity differs')
    # The exact member set is bound by count, schema key traversal and fingerprint.
    return envelope['tree'], arrays, envelope


def load(path, tensor_module=None):
    tree, arrays, envelope = load_evidence(path)
    return decode(tree, arrays, tensor_module), envelope
