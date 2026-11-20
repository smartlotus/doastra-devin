"""Single writer inventory with reservations for all owned output paths."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

STORE = None


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


class CapacityError(RuntimeError):
    pass


class BoundedStream:
    def __init__(self, stream, bound):
        self.stream, self.bound = stream, bound

    def write(self, data):
        if self.stream.tell() + len(data) > self.bound:
            raise CapacityError('Encoded output exceeds pre-admitted bound')
        return self.stream.write(data)

    def __getattr__(self, name):
        return getattr(self.stream, name)


class Store:
    def __init__(self, run, limits):
        self.run = Path(run).resolve()
        self.run.mkdir(parents=True, exist_ok=True)
        self.limits = dict(limits)
        for key in ('new_cap_bytes', 'raw_cap_bytes', 'free_floor_bytes'):
            if type(limits[key]) is not int or limits[key] < 0:
                raise ValueError('Finite integer storage limits required')
        self.sizes, self.used, self.raw_used = {}, 0, 0
        self.holds = {}
        self.peak_reserved = 0
        self.reconcile(initial=True)

    def own(self, path):
        p = Path(path).resolve()
        p.relative_to(self.run)
        return p

    def is_raw(self, path):
        return path.is_relative_to(self.run / 'collection')

    def capacity(self, temp=0, raw_temp=0):
        if type(temp) is not int or type(raw_temp) is not int or min(temp, raw_temp) < 0 or raw_temp > temp:
            raise ValueError('Invalid byte reservation')
        total = self.used + sum(v[0] for v in self.holds.values()) + temp
        raw = self.raw_used + sum(v[1] for v in self.holds.values()) + raw_temp
        if total > self.limits['new_cap_bytes'] or raw > self.limits['raw_cap_bytes']:
            raise CapacityError('Output/raw capacity exceeded before write')
        # Holds include potential SQLite growth and its rollback journal.
        need_free = sum(v[0] for v in self.holds.values()) + temp
        if shutil.disk_usage(self.run).free < self.limits['free_floor_bytes'] + need_free:
            raise CapacityError('Free-space floor would be crossed')
        self.peak_reserved = max(self.peak_reserved, total)
        return dict(total=self.used, raw=self.raw_used)

    def hold(self, key, size, raw=0):
        if key in self.holds:
            raise RuntimeError('Reservation identity already held')
        self.capacity(size, raw)
        self.holds[key] = (size, raw)

    def release(self, key):
        del self.holds[key]

    def register(self, *paths):
        for path in paths:
            p = self.own(path)
            old = self.sizes.pop(p, 0)
            size = p.stat().st_size if p.is_file() else 0
            self.used += size - old
            if self.is_raw(p):
                self.raw_used += size - old
            if p.is_file():
                self.sizes[p] = size

    def reconcile(self, initial=False):
        actual = {}
        for p in self.run.rglob('*'):
            if p.is_file():
                resolved = self.own(p)
                if resolved in actual:
                    raise RuntimeError('Aliased owned file')
                actual[resolved] = p.stat().st_size
        if not initial and actual != self.sizes:
            raise RuntimeError('Unregistered writer, deletion or output growth')
        self.sizes = actual
        self.used = sum(actual.values())
        self.raw_used = sum(n for p, n in actual.items() if self.is_raw(p))
        self.capacity()
        return dict(total=self.used, raw=self.raw_used)

    @contextmanager
    def atomic(self, path, bound, *, replace=False):
        p = self.own(path)
        self.capacity(bound, bound if self.is_raw(p) else 0)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and not replace:
            raise FileExistsError(p)
        temp = p.with_name('.' + p.name + '.' + uuid.uuid4().hex + '.tmp')
        reservation = 'atomic:' + str(temp)
        self.hold(reservation, bound, bound if self.is_raw(p) else 0)
        try:
            with temp.open('xb') as stream:
                yield BoundedStream(stream, bound)
                stream.flush()
                os.fsync(stream.fileno())
            if replace:
                os.replace(temp, p)
            else:
                # Atomic exclusive publication also detects a second writer.
                os.link(temp, p)
                temp.unlink()
        finally:
            self.register(p, temp)  # Interrupted temporary files remain charged.
            self.release(reservation)

    def write(self, path, value, *, replace=False):
        data = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf8')
        with self.atomic(path, len(data), replace=replace) as f:
            f.write(data)

    def append(self, path, value):
        p = self.own(path)
        data = (json.dumps(value, sort_keys=True, allow_nan=False) + '\n').encode('utf8')
        self.capacity(len(data), len(data) if self.is_raw(p) else 0)
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            with p.open('ab') as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        finally:
            self.register(p)

    def remove(self, path, *, expected_sha256):
        p = self.own(path)
        if p not in self.sizes or sha(p) != expected_sha256:
            raise ValueError('Only owned verified superseded files may be removed')
        p.unlink()
        self.register(p)


def bind(run, limits):
    global STORE
    STORE = Store(run, limits)
    return STORE


def write(path, value, *, replace=False, **kwargs):
    if kwargs:
        raise TypeError('Unsupported writer options')
    if STORE is None:
        raise RuntimeError('No owned output inventory')
    return STORE.write(path, value, replace=replace)
