"""Read-only, bounded diagnostic evidence; no admission, ledger writes or replay.

For a separately frozen future notebook only. Does not recover missing004 data.
All strings in the public output are fixed labels, safe filenames or hashes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat

FILE_CAP = 65536
TOTAL_CAP = 4 * 1024**2
DIRECTORY_CAP = 512
ERRORS = frozenset(('ValueError', 'RuntimeError', 'TimeoutError', 'FileNotFoundError',
    'PermissionError', 'CalledProcessError', 'ModuleNotFoundError', 'ImportError',
    'OSError', 'ConnectionError', 'ReadTimeout', 'HTTPError', 'ScopedStop',
    'AssertionError', 'MemoryError', 'KeyError', 'TypeError', 'IndexError'))
FRAMES = frozenset(('runner.py', 'run_worker.py', 'process_chain.py', 'adapter.py',
    'runtime.py', 'bootstrap.py', 'cloud_job.py', 'job_launcher.py', 'process.py',
    'deployment.py', 'preload.py', 'restore.py', 'models.py', 'worker.py',
    'evaluate.py', 'ledger.py', 'access_boundary.py', 'drive_transport.py',
    'provider_persistence.py', 'formal_native.py', 'serving.py'))
COUNTERS = frozenset(('model_load_entered', 'strict_model_load_returned',
    'environment_construct_entered', 'environment_construct_returned',
    'reset_entered', 'reset_returned', 'control_entered', 'control_returned',
    'physics_reserved', 'physics_returned', 'served_action', 'query_entered',
    'query_returned', 'native_reservation', 'post_action_state',
    'SUCCESS', 'FAILURE', 'INVALID_INITIAL', 'UNKNOWN_OPEN_NO_REPLAY', 'NOT_RUN'))
OUTCOMES = frozenset(('SUCCESS', 'FAILURE', 'INVALID_INITIAL'))


def safe_path(path):
    """Reject symlinks and Windows reparse points in every existing ancestor."""
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 1024:
            return False
    return True


class Reader:
    def __init__(self):
        self.remaining = TOTAL_CAP

    def read(self, path, tail=False):
        path = Path(path)
        if not safe_path(path):
            return {'state': 'LINK_SKIPPED'}, None
        try:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                return {'state': 'NONREGULAR_SKIPPED'}, None
            if self.remaining <= 0:
                return {'state': 'TOTAL_BUDGET_EXHAUSTED'}, None
            limit = min(FILE_CAP, self.remaining)
            if info.st_size > limit and not tail:
                return {'state': 'OVERSIZE_SKIPPED', 'bytes': info.st_size}, None
            offset = max(0, info.st_size - limit) if tail else 0
            with path.open('rb') as stream:
                stream.seek(offset)
                raw = stream.read(limit)
            self.remaining -= len(raw)
            after = path.stat()
            meta = dict(state='READ', bytes=info.st_size, sampled_bytes=len(raw),
                offset=offset, truncated=offset != 0 or len(raw) != info.st_size,
                sampled_sha256=hashlib.sha256(raw).hexdigest(),
                changed_during_read=(info.st_size, info.st_mtime_ns) != (after.st_size, after.st_mtime_ns))
            return meta, raw
        except FileNotFoundError:
            return {'state': 'MISSING'}, None
        except OSError:
            return {'state': 'UNREADABLE'}, None


def counters(value):
    if not isinstance(value, dict):
        return None
    return {key: number for key, number in value.items()
            if key in COUNTERS and type(number) is int and 0 <= number <= 10**12}


def receipt(reader, path):
    meta, raw = reader.read(path)
    if raw is None:
        return meta
    try:
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError()
    except (ValueError, UnicodeError):
        return dict(meta, parse='INVALID_JSON')
    meta['parse'] = 'OBJECT'
    if isinstance(value.get('error_type'), str) and value['error_type'] in ERRORS:
        meta['error_type'] = value['error_type']
    if isinstance(value.get('outcome'), str) and value['outcome'] in OUTCOMES:
        meta['reported_outcome'] = value['outcome']
    for key in ('counts', 'native_counts', 'counters'):
        if key in value:
            meta[key] = counters(value[key])
    for key in ('exit_code', 'steps'):
        if type(value.get(key)) is int and -255 <= value[key] <= 10**12:
            meta[key] = value[key]
    return meta


def log(reader, path):
    meta, raw = reader.read(path, tail=True)
    if raw is None:
        return meta
    text = raw.decode('utf8', errors='replace')
    meta['exception_types'] = sorted({match.group(1) for match in re.finditer(
        r'(?m)^(?:[a-zA-Z_][a-zA-Z_0-9]*\.)*([a-zA-Z_][a-zA-Z_0-9]*):', text)
        if match.group(1) in ERRORS})
    frames = []
    for match in re.finditer(r'(?m)^  File "([^"\r\n]+)", line ([0-9]{1,7}),', text):
        name = match.group(1).replace('\\', '/').rsplit('/', 1)[-1].split('::', 1)[0]
        if name in FRAMES:
            frames.append(dict(file=name, line=int(match.group(2))))
    meta['traceback_frames'] = frames[-24:]
    meta['traceback_present'] = 'Traceback (most recent call last):' in text
    return meta


def events(reader, path):
    meta, raw = reader.read(path, tail=True)
    if raw is None:
        return meta
    # A partial first line cannot be a complete original event.
    lines = raw.splitlines(keepends=True)
    if meta['offset'] and lines:
        lines = lines[1:]
    last = None
    for line in lines:
        if not line.endswith(b'\n'):
            continue
        try:
            value = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if isinstance(value, dict) and isinstance(value.get('counts'), dict):
            last = counters(value['counts'])
    meta['last_complete_event_counts'] = last
    meta['interpretation'] = 'RECORDED_COUNTER_SNAPSHOT_NOT_TERMINAL_TOTAL'
    return meta


def directories(path, pattern):
    if not safe_path(path):
        return {'state': 'LINK_SKIPPED'}, []
    try:
        selected = []
        with os.scandir(path) as entries:
            for index, entry in enumerate(entries):
                if index >= DIRECTORY_CAP:
                    return {'state': 'DIRECTORY_BOUND_EXCEEDED'}, sorted(selected)
                if re.fullmatch(pattern, entry.name) and entry.is_dir(follow_symlinks=False) and safe_path(Path(entry.path)):
                    selected.append(entry.name)
        return {'state': 'ENUMERATED', 'selected_directories': len(selected)}, sorted(selected)
    except FileNotFoundError:
        return {'state': 'MISSING'}, []
    except OSError:
        return {'state': 'UNREADABLE'}, []


def collect(base, output):
    base, output = Path(base).absolute(), Path(output).absolute()
    if output == base or output.is_relative_to(base):
        raise ValueError('Diagnostic output must be outside original evidence root')
    if not safe_path(output):
        raise ValueError('Output link refused')
    reader = Reader()
    result = dict(schema='act-worker-diagnostics005.v1',
        scientific_counts='UNKNOWN_WITHOUT_ORIGINAL_ACCEPTANCE', release_verified=False,
        interpretation='DIAGNOSTIC_RECEIPTS_ONLY_NO_REPLAY_NO_ADMISSION',
        worker_log=log(reader, base / 'worker_process/stdout.log'),
        receipts={name: receipt(reader, base / name) for name in
            ('WORKER_EXIT.json', 'FINAL.json', 'work/qualification/OPEN.json',
             'work/qualification/RESULT.json', 'work/evaluation/CONTRACT.json',
             'work/evaluation/CONTINUATION.json', 'work/evaluation/RESTORE_VERIFIED.json')})
    for key, folder, pattern, names in (
        ('loads', 'work/loads', r'[0-9a-f]{32}', ('ERROR.json', 'RESULT.json')),
        ('episodes', 'work/evaluation/episodes', r'[0-9a-f]{64}', ('OPEN.json', 'COMMIT.json', 'ERROR.json', 'RESULT.json'))):
        status, children = directories(base / folder, pattern)
        rows = {}
        for name in children:
            child = base / folder / name
            rows[name] = {file: receipt(reader, child / file) for file in names}
            rows[name]['EVENTS.jsonl'] = events(reader, child / 'EVENTS.jsonl')
        result[key] = dict(enumeration=status, rows=rows,
            interpretation='PRESENCE_AND_REPORTED_VALUES_ONLY_NOT_VALIDATED_LEDGER_COUNTS')
    result['bytes_sampled'] = TOTAL_CAP - reader.remaining
    result['limits'] = dict(per_file=FILE_CAP, total=TOTAL_CAP, directory_entries=DIRECTORY_CAP)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'WORKER_DIAGNOSTICS.json').open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return result


def after(original_entry, payload, started, output):
    """Optional future-notebook finally hook; caller must separately freeze scope."""
    try:
        return original_entry(payload, started)
    finally:
        try:
            collect(payload['config']['worker_base'], output)
        except Exception:
            print('ACT_WORKER_DIAGNOSTIC_EXPORT_FAILED')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    collect(args.base, args.output)
