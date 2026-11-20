"""Operational-only resume acceleration and explicit, immutable run amendments.

Cache hits trust local filesystem identity/size/mtime/ctime, not arbitrary content at
an unchanged path. N9_FULL_VERIFY=1 bypasses caches for a full audit. Scientific job
identities, committed records and the original freeze are never rewritten here.
"""
import hashlib
import json
import os
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]


def stamps(paths):
    result = {}
    for value in sorted(set(map(str, paths))):
        path = Path(value).resolve(strict=True)
        if not path.is_relative_to(ROOT.resolve()):
            raise ValueError(f'cache input outside project: {path}')
        st = path.stat()
        result[str(path)] = [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]
    return result


def verified(label, paths, verify):
    """Only a successful verification is cached; concurrent writers replace atomically."""
    before = stamps(paths)
    key = hashlib.sha256(json.dumps([label, sorted(before)], sort_keys=True).encode()).hexdigest()
    folder = ROOT / '.runtime/n9_verified_cache'
    target = folder / (key + '.json')
    if os.environ.get('N9_FULL_VERIFY') != '1':
        try:
            old = json.loads(target.read_text(encoding='utf-8'))
            if old.get('stamps') == before and old.get('schema') == 1:
                return old['result']
        except (OSError, ValueError, KeyError):
            pass
    result = verify()
    if before != stamps(paths):
        raise ValueError('verification inputs changed while being checked')
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / (key + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps({'schema': 1, 'stamps': before, 'result': result}), encoding='utf-8')
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return result


def amendment(run, frozen):
    path = Path(run) / 'operational_amendment_20260926.json'
    if not path.exists():
        return None
    row = json.loads(path.read_text(encoding='utf-8'))
    original = hashlib.sha256((Path(run) / 'frozen_protocol.json').read_bytes()).hexdigest()
    if (row.get('schema') != 'n9-operational-amendment-v1'
            or row.get('original_freeze_sha256') != original
            or row.get('original_runtime') != frozen['source_manifest']['runtime']
            or row.get('added_hours') != 30
            or row.get('new_cap_hours') != frozen['config']['budget']['total_active_hours_cap'] + 30
            or not row.get('authorization')):
        raise ValueError('invalid N9 operational amendment')
    return row


def cap_hours(run, config):
    freeze = Path(run) / 'frozen_protocol.json'
    if not freeze.exists():
        return config['budget']['total_active_hours_cap']
    row = amendment(run, json.loads(freeze.read_text(encoding='utf-8')))
    return row['new_cap_hours'] if row else config['budget']['total_active_hours_cap']


def stop_requested(control):
    """Legacy/all-project STOP is honored; another named stage's request is not N9's."""
    path = Path(control) / 'STOP'
    if not path.exists():
        return False
    try:
        row = json.loads(path.read_text(encoding='utf-8'))
    except (ValueError, OSError):
        return True
    return row.get('stage') in (None, '', 'n9', 'all', 'project')
