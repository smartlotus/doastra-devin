"""Standard-library immutable transaction helpers; no model imports."""
import hashlib
import json
import os
from pathlib import Path
import shutil

FLOOR = 3 * 1024**3


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def space(path, reserve=0):
    if shutil.disk_usage(path).free < FLOOR + reserve:
        raise OSError('Disk admission below 3GiB floor plus checkpoint reserve')


def commit(path, payload, dump, load, validate):
    """Never replace existing committed or interrupted generation."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix('.pending')
    with temp.open('xb') as f:
        dump(payload, f)
        f.flush()
        os.fsync(f.fileno())
    validate(load(temp))
    os.link(temp, path)  # atomic create, fails if another writer committed
    temp.unlink()
    receipt = dict(file=path.name, sha256=sha(path), bytes=path.stat().st_size)
    write(path.with_suffix('.receipt.json'), receipt)
    return receipt


def checked(path, load):
    path = Path(path)
    receipt = read(path.with_suffix('.receipt.json'))
    if receipt['file'] != path.name or receipt['bytes'] != path.stat().st_size or receipt['sha256'] != sha(path):
        raise ValueError('Checkpoint receipt mismatch')
    return load(path)


def boundary(step, identity, backend, data, metrics, lr):
    return dict(schema='pi0.common96.fullstate.v1', execution_kind='REAL_PI0_COMMON96',
        qualification_only=True, identity=identity, step=step,
        schedule=dict(total_updates=250, next_update=step+1, next_lr=lr(step+1)),
        counts=dict(updates=step, forwards=step, backwards=step, sampled_windows=step),
        boundary='OPTIMIZER_RETURNED_GRADIENTS_CLEARED', accumulation=1,
        data_state=data.state(), backend=backend.snapshot(), metrics=metrics)
