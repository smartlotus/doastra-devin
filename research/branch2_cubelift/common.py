"""B2-owned paths and atomic receipts; no runtime state is written on import."""
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'extensions/manipulation_lab'
RUN = ROOT / 'runs/b2_cubelift_fresh16_20261019_v1'
REPORT = ROOT / 'reports/branch2_cubelift_20261019_232127'
OP = ROOT / '.runtime/b2_cubelift_fresh16_20261019_v1'
GLOBAL_LOCK = ROOT / '.runtime/campaign.lock'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def write(path, value, *, replace=False):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('B2 write outside project')
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    if not replace:
        with path.open('xb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return
    temp = path.with_name('.' + path.name + '.' + str(time.time_ns()))
    with temp.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def alive(owner):
    import psutil
    try:
        return abs(psutil.Process(owner['pid']).create_time() - owner['created']) < .01
    except psutil.NoSuchProcess:
        return False


def contract():
    c = read(RUN / 'CONTRACT.json')
    assert digest({k: v for k, v in c.items() if k != 'digest'}) == c['digest']
    for relative, expected in c['source_hashes'].items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError('B2 frozen source drift: ' + relative)
    return c


def stopped():
    return any(p.exists() for p in (ROOT / 'STOP', LAB / '.runtime/STOP', RUN / 'STOP'))
