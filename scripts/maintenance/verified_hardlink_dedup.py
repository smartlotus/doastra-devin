"""Seven-file, explicitly authorized 2026-10-26 evidence-preserving dedup.

No directory cleanup, discovery, downloads, source deletion, or general target CLI.
Hardlinks share future writes: these frozen inputs must remain immutable.
"""
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'reports/single_conversation_workflow_20261026/STORAGE_RECLAIM_001.json'
JOURNAL = REPORT.with_suffix('.journal.jsonl')
MODEL = 'g_005000_ec3a114e548d4c44b53844b2cd0af732.pt'
BASE = '.runtime/kaggle_adapter_20261024'
MX = '.runtime/mx_kaggle_20261025/data_dataset001'
TARGETS = [(f'{MX}/packet/dataset.tar.bin',
            f'{MX}/readback-29def60cd3884e1f8566c19d91d54964/dataset.tar.bin',
            'b14f6875a5e195cdf6546db0f694883d021f6fa6bf1f65ec55a8d96c2ed6d5cd')]
TARGETS += [(f'{BASE}/act_time_packet_bound024/inputs/model/{MODEL}',
             f'{BASE}/act_time_packet_bound{i:03d}/inputs/model/{MODEL}',
             'a3fb2404c5999b38a1037d178088b7a827085522323598d9b71508f1c15e0a08')
            for i in range(18, 24)]


def now():
    return datetime.now(timezone.utc).isoformat()


def checked_path(root, path):
    root = root.resolve()
    path = Path(path).absolute()
    path.relative_to(root)
    path.resolve().relative_to(root)
    for item in [path, *path.parents]:
        if item.exists():
            info = item.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 1024:
                raise ValueError(f'Reparse/symlink forbidden: {item}')
        if item == root:
            break
    if path.exists() and not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f'Not a regular file: {path}')
    return path


def identity(path):
    info = path.stat()
    return dict(device=info.st_dev, inode=info.st_ino, bytes=info.st_size,
                links=info.st_nlink, mtime_ns=info.st_mtime_ns)


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            result.update(block)
    return result.hexdigest()


def verified(path, expected):
    before = identity(path)
    if sha(path) != expected or identity(path) != before:
        raise ValueError(f'Hash or stable identity mismatch: {path}')
    return before


def append(journal, event):
    with journal.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(observed_utc=now(), **event), sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def transaction(root, source, target, expected, journal):
    """Recover only this exact transaction; always retain an independent original until verified."""
    source = checked_path(root, source)
    target = checked_path(root, target)
    backup = checked_path(root, target.with_name(target.name + '.dedup-original-20261026'))
    source_before = verified(source, expected)
    key = str(target)
    events = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    intents = [e for e in events if e.get('target') == key and e.get('event') == 'intent']
    if backup.exists():
        if not intents or intents[-1]['sha256'] != expected or intents[-1]['source'] != str(source):
            raise ValueError('Unowned backup; refusing mutation')
        original = intents[-1]['original']
        current = verified(backup, expected)
        if any(current[k] != original[k] for k in ('device', 'inode', 'bytes', 'mtime_ns')):
            raise ValueError('Backup differs from durable original identity')
    elif target.exists() and os.path.samefile(source, target):
        verified(target, expected)
        return dict(target=key, source=str(source), status='ALREADY_LINKED', sha256=expected,
                    after=identity(target), released_original_bytes=0)
    else:
        original = verified(target, expected)
        if original['device'] != source_before['device']:
            raise ValueError('Source and target must share a filesystem')
        if original['links'] != 1:
            raise ValueError('Only audited independent copies may be replaced')
        append(journal, dict(event='intent', source=str(source), target=key, backup=str(backup),
                             sha256=expected, original=original, retained_source=source_before))
        if backup.exists():
            raise FileExistsError(backup)
        target.rename(backup)
        append(journal, dict(event='original_renamed', target=key))
    try:
        if not target.exists():
            os.link(source, target)
        elif not os.path.samefile(source, target):
            raise ValueError('Occupied public target; no overwrite permitted')
        checked_path(root, target)
        verified(source, expected)
        verified(target, expected)
        if not os.path.samefile(source, target):
            raise ValueError('Hardlink identity mismatch')
        verified(backup, expected)
        append(journal, dict(event='linked_verified', target=key, after=identity(target)))
        # Only the exact verified sibling transaction backup is removed.
        checked_path(root, backup).unlink()
        append(journal, dict(event='committed', target=key, released_original_bytes=original['bytes']))
        return dict(target=key, source=str(source), status='DEDUPLICATED', sha256=expected,
                    before=original, after=identity(target), released_original_bytes=original['bytes'])
    except BaseException as error:
        restored = False
        if backup.exists():
            if target.exists() and os.path.samefile(target, source):
                target.unlink()  # This transaction's new link, never the retained source.
            if not target.exists():
                backup.rename(target)
                restored = True
        append(journal, dict(event='failed', target=key, error_type=type(error).__name__, original_restored=restored))
        raise


def process_check():
    command = "Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(python|pythonw|pwsh|powershell)(\\.exe)?$' } | Select-Object ProcessId,CreationDate,Name,CommandLine | ConvertTo-Json -Compress"
    run = subprocess.run(['powershell.exe', '-NoProfile', '-Command', command],
                         capture_output=True, text=True, check=True, timeout=30)
    rows = json.loads(run.stdout or '[]')
    if isinstance(rows, dict):
        rows = [rows]
    matches = []
    for row in rows:
        if row['ProcessId'] in (os.getpid(), os.getppid()):
            continue
        text = (row.get('CommandLine') or '').lower()
        if any(marker in text for marker in ('act_time', 'mx_kaggle', 'act_eval',
                                              'verified_hardlink_dedup.py', 'b1-campaign')):
            matches.append(row)
    if matches:
        raise RuntimeError('Relevant task processes active: ' + json.dumps(matches))
    return dict(observed_utc=now(), relevant_processes=[], inspected_processes=len(rows))


def ntfs_check(root):
    filesystem = ctypes.create_unicode_buffer(256)
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    if not api.GetVolumeInformationW(str(root.anchor), None, 0, None, None, None, filesystem, 256):
        raise ctypes.WinError(ctypes.get_last_error())
    if filesystem.value != 'NTFS':
        raise ValueError('Audited cleanup requires NTFS')
    return filesystem.value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if os.name != 'nt':
        raise RuntimeError('This scoped operational CLI requires Windows')
    ntfs = ntfs_check(ROOT)
    processes = process_check()
    for source, target, expected in TARGETS:
        verified(checked_path(ROOT / '.runtime', ROOT / source), expected)
        dest = checked_path(ROOT / '.runtime', ROOT / target)
        if dest.exists():
            verified(dest, expected)
    if not args.execute:
        print(json.dumps(dict(status='PREFLIGHT_PASS', targets=len(TARGETS), filesystem=ntfs)))
        return
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    # The lock file persists; only the OS byte lock is released on exit/crash.
    import msvcrt
    with JOURNAL.with_suffix('.lock').open('a+b') as lock:
        lock.seek(0)
        if lock.read(1) == b'':
            lock.write(b'0'); lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        before = shutil.disk_usage(ROOT).free
        operations = []
        try:
            for source, target, expected in TARGETS:
                process_check()
                operations.append(transaction(ROOT / '.runtime', ROOT / source, ROOT / target, expected, JOURNAL))
                print(json.dumps(dict(target=target, free_bytes=shutil.disk_usage(ROOT).free)), flush=True)
            for source, target, expected in TARGETS:
                verified(ROOT / target, expected)
                if not os.path.samefile(ROOT / source, ROOT / target):
                    raise ValueError('Final identity mismatch')
            after = shutil.disk_usage(ROOT).free
            result = dict(status='SEVEN_PATHS_PRESERVED_AND_HASH_VERIFIED', observed_utc=now(),
                          authorization='User explicitly authorized exact audited project hardlink cleanup on 2026-10-26',
                          scope='MX readback plus ACT bound018..023 checkpoint copies only',
                          filesystem=ntfs, process_preflight=processes, free_before_bytes=before,
                          free_after_bytes=after, observed_free_delta_bytes=after-before,
                          operations=operations, journal=str(JOURNAL),
                          limitation='Disk free delta includes concurrent unrelated disk activity; hardlinks share future writes; frozen inputs must remain immutable.')
            report = REPORT if not REPORT.exists() else REPORT.with_name('STORAGE_RECLAIM_RECHECK_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.json')
            with report.open('x', encoding='utf-8') as stream:
                json.dump(result, stream, indent=2);stream.flush();os.fsync(stream.fileno())
            print(json.dumps(dict(report=str(report), free_bytes=after, freed_bytes=after-before)), flush=True)
        finally:
            lock.seek(0);msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
