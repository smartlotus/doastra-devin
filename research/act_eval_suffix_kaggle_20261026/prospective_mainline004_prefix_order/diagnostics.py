"""Bounded, content-allowlisted diagnostics for a NEW notebook only.

No provider calls, credentials, source bodies, raw logs or inferred science counts.
Load this file as a separate hash-pinned notebook input, then call
run(original_entry, payload, started, '/kaggle/working/act_mainline003').
The original entry and frozen source packet remain byte-for-byte unchanged.
"""
import argparse
import json
from pathlib import Path
import re
import stat

LIMIT = 65536
ERRORS = frozenset(('ValueError', 'RuntimeError', 'TimeoutError', 'FileNotFoundError',
    'PermissionError', 'CalledProcessError', 'ModuleNotFoundError', 'ImportError',
    'OSError', 'ConnectionError', 'ReadTimeout', 'HTTPError', 'ScopedStop',
    'AssertionError', 'MemoryError', 'NoSpaceLeftError', 'KeyboardInterrupt'))
FRAMES = frozenset(('bootstrap.py', 'restore_environment.py', 'range_inputs.py',
    'access_boundary.py', 'runtime.py', 'outer_launcher.py', 'job_launcher.py',
    'restore_model.py', 'download.py', 'drive_transport.py', 'preload.py',
    'restore.py', 'deployment.py', 'ledger.py', 'runner.py', 'adapter.py'))
LOGS = (('home', 'setup.private.log'), ('home', 'worker.private.log'),
    ('base', 'outer_stdout.log'), ('base', 'bootstrap_stdout.log'),
    ('base', 'joint_environment/install.log'))
RECEIPTS = ('BOOTSTRAP_ERROR.json', 'BOOTSTRAP_READY.json',
    'joint_environment/RESTORED.json', 'OUTER_EXIT.json', 'JOB_EXIT.json',
    'WORKER_EXIT.json', 'FINAL.json', 'DEPLOYMENT_BINDING.json')
MARKERS = {'disk_full': 'No space left on device', 'pip_hash_mismatch':
    'DO NOT MATCH THE HASHES', 'pip_no_distribution': 'No matching distribution found',
    'pip_dependency_conflict': 'ResolutionImpossible', 'connection_timed_out':
    'Connection timed out', 'traceback_present': 'Traceback (most recent call last):'}


def bounded(path, tail=False):
    """No symlink traversal, fixed-size read, no directory scans."""
    path = Path(path)
    if any(p.is_symlink() for p in (path, *path.parents)):
        return {'state': 'SYMLINK_SKIPPED'}, None
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            return {'state': 'NONREGULAR_SKIPPED'}, None
        if not tail and info.st_size > LIMIT:
            return {'state': 'OVERSIZE_SKIPPED', 'bytes': info.st_size}, None
        with path.open('rb') as f:
            if tail:
                f.seek(max(0, info.st_size - LIMIT))
            raw = f.read(LIMIT)
        return {'state': 'READ', 'bytes': info.st_size,
                'sample_bytes': len(raw), 'truncated': info.st_size > len(raw)}, raw
    except FileNotFoundError:
        return {'state': 'MISSING'}, None
    except OSError:
        return {'state': 'UNREADABLE'}, None


def receipt(path):
    result, raw = bounded(path)
    if raw is None:
        return result
    try:
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError()
    except (ValueError, UnicodeError):
        result['parse'] = 'INVALID_JSON'
        return result
    result['parse'] = 'OBJECT'
    # Never copy context, paths, exception messages or arbitrary string fields.
    if isinstance(value.get('error_type'), str) and value['error_type'] in ERRORS:
        result['error_type'] = value['error_type']
    for key in ('stop_requested', 'process_exit_verified', 'stdout_closed'):
        if type(value.get(key)) is bool:
            result[key] = value[key]
    if type(value.get('exit_code')) is int and -255 <= value['exit_code'] <= 255:
        result['exit_code'] = value['exit_code']
    return result


def log_summary(path):
    result, raw = bounded(path, tail=True)
    if raw is None:
        return result
    text = raw.decode('utf8', errors='replace')
    result['markers'] = [key for key, literal in MARKERS.items() if literal in text]
    result['exception_types'] = sorted({m.group(1) for m in re.finditer(
        r'(?m)^(?:[a-zA-Z_][a-zA-Z_0-9]*\.)*([a-zA-Z_][a-zA-Z_0-9]*):', text)
        if m.group(1) in ERRORS})
    frames = []
    for match in re.finditer(r'(?m)^  File "([^"\r\n]+)", line ([0-9]{1,7}),', text):
        name = match.group(1).replace('\\', '/').rsplit('/', 1)[-1].split('::', 1)[0]
        if name in FRAMES:
            frames.append({'file': name, 'line': int(match.group(2))})
    result['traceback_frames'] = frames[-24:]
    return result


def collect(home, base, output):
    roots = {'home': Path(home), 'base': Path(base)}
    result = {'schema': 'act-bootstrap-diagnostics003.v1',
        'scientific_counts': 'UNKNOWN_WITHOUT_ORIGINAL_RECEIPTS',
        'release_verified': False,
        'interpretation': 'Presence and tail samples only; no execution or absence proof',
        'receipts': {name: receipt(roots['base'] / name) for name in RECEIPTS},
        'logs': {root + '/' + name: log_summary(roots[root] / name) for root, name in LOGS}}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'BOOTSTRAP_DIAGNOSTICS.json').open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    return result


def run(original_entry, payload, started, output):
    """Notebook-side finally survives child failure; does not launch a retry."""
    try:
        return original_entry(payload, started)
    finally:
        try:
            collect(payload['home'], payload['config']['worker_base'], output)
        except Exception:
            # Preserve the original return/exception; never print exception values.
            print('ACT_DIAGNOSTIC_EXPORT_FAILED')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--home', required=True)
    parser.add_argument('--base', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    collect(args.home, args.base, args.output)
