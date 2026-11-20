"""Persist existing typed reset fingerprints and their exact numeric payloads.

Pure observation: no simulator imports, native calls, RNG draws or corrections.
"""
import hashlib
import json
from pathlib import Path
import types
import numpy as np


def changed_paths(left, right, path='', limit=128):
    rows = []
    def visit(a, b, key):
        if len(rows) >= limit:
            return
        if type(a) is not type(b):
            rows.append(key or '/')
        elif isinstance(a, dict):
            for name in sorted(set(a) | set(b)):
                if name not in a or name not in b:
                    rows.append(key+'/'+name)
                else:
                    visit(a[name], b[name], key+'/'+name)
                if len(rows) >= limit:
                    break
        elif isinstance(a, list):
            if len(a) != len(b):
                rows.append(key+'/length')
            for index, (x, y) in enumerate(zip(a, b)):
                visit(x, y, key+'/'+str(index))
        elif a != b:
            rows.append(key or '/')
    visit(left, right, path)
    return rows


def persist(store, output, name, values, tree, *, references, model_reference=None):
    folder = Path(output)/'components'/name
    payloads = []
    pre=folder/'FINGERPRINT_BEFORE_PAYLOAD.json'
    store.write(pre,dict(fingerprint=tree,raw_payload_phase='PENDING',signature_rule_unchanged=True))
    def walk(value, path):
        if any(value is obj for obj in references.values()):
            return
        if isinstance(value, (np.ndarray, np.generic, bytes)):
            index = len(payloads)
            if isinstance(value, bytes):
                if path=='/model' and model_reference is not None and len(value)==model_reference['bytes'] and hashlib.sha256(value).hexdigest()==model_reference['sha256']:
                    payloads.append(dict(path=path,type='bytes',bytes=len(value),raw_sha256=model_reference['sha256'],external_reference=dict(model_reference)))
                    return
                raw = value
                target = folder/(str(index)+'.bin')
                from extensions.can_r2.min_path_artifacts import write_raw_stream
                view=memoryview(raw)
                write_raw_stream(store,target,(view[i:i+1024**2] for i in range(0,len(view),1024**2)),len(raw))
                metadata = dict(type='bytes', bytes=len(raw))
            else:
                array = np.asarray(value)
                if array.dtype.hasobject:
                    raise ValueError('No object payload serialization')
                raw = np.ascontiguousarray(array).tobytes()
                target = folder/(str(index)+'.npy')
                with store.atomic(target, array.nbytes+1024) as handle:
                    np.save(handle, array, allow_pickle=False)
                metadata = dict(type='numpy', dtype=array.dtype.str,
                                shape=list(array.shape), bytes=array.nbytes)
            payloads.append(dict(path=path, file=target.relative_to(output).as_posix(),
                                 raw_sha256=hashlib.sha256(raw).hexdigest(), **metadata))
        elif isinstance(value, dict):
            for key, item in sorted(value.items(), key=lambda item: str(item[0])):
                walk(item, path+'/'+str(key))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                walk(item, path+'/'+str(index))
        elif isinstance(value, (types.FunctionType, types.MethodType)):
            function = value.__func__ if isinstance(value, types.MethodType) else value
            walk(function.__defaults__, path+'/defaults')
            walk(function.__kwdefaults__, path+'/kwdefaults')
            for key, cell in zip(function.__code__.co_freevars, function.__closure__ or ()):
                walk(cell.cell_contents, path+'/closure/'+key)
        elif type(value).__module__ == 'robosuite.utils.buffers':
            walk(vars(value), path+'/fields')
        elif value is None or type(value) in (str, bool, int, float):
            pass  # The original typed fingerprint retains these values.
        else:
            raise ValueError('Unsupported component payload type: '+type(value).__name__)
    walk(values, '')
    record = folder/'FINGERPRINT_AND_PAYLOADS.json'
    store.write(record, dict(fingerprint=tree, payloads=payloads,
                             original_signature_unchanged=True))
    return [pre.relative_to(output).as_posix(),record.relative_to(output).as_posix()]+[row['file'] for row in payloads if 'file' in row]
