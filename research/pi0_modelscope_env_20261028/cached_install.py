"""Cache a reviewed wheel report before an explicit offline, isolated installation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time
import zipfile
from urllib.parse import urlsplit, unquote

try:
    from .resumable_download import download, _sha256, _write_json
    from .environment import run
except ImportError:
    from resumable_download import download, _sha256, _write_json
    from environment import run

FLOOR = 3 * 1024**3
INSTALL_MARGIN = 1 * 1024**3


def reviewed_rows(report):
    rows, names, filenames = [], set(), set()
    items = report.get('install', [])
    if not 1 <= len(items) <= 150:
        raise ValueError('Require 1..150 reviewed wheels')
    for item in items:
        name = re.sub(r'[-_.]+', '-', item['metadata']['name']).lower()
        version = item['metadata']['version']
        info = item['download_info']
        url = info['url']; parsed = urlsplit(url)
        sha = info.get('archive_info', {}).get('hashes', {}).get('sha256', '')
        filename = unquote(parsed.path.rsplit('/', 1)[-1])
        if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password
                or parsed.query or parsed.fragment or not re.fullmatch(r'[A-Za-z0-9_.+\-]+\.whl', filename)
                or not re.fullmatch('[a-fA-F0-9]{64}', sha)):
            raise ValueError('Require credential-free, SHA-pinned HTTPS wheel URL')
        parts = filename[:-4].split('-')
        if len(parts) not in (5, 6) or re.sub(r'[-_.]+', '-', parts[0]).lower() != name or parts[1] != version:
            raise ValueError('Wheel filename differs from reviewed package/version')
        if name in names or filename.lower() in filenames:
            raise ValueError('Duplicate package or wheel filename')
        names.add(name); filenames.add(filename.lower())
        size = info.get('size')
        if size is not None and (type(size) is not int or size <= 0):
            raise ValueError('Invalid reviewed byte size')
        expanded_size = item.get('expanded_size')
        if expanded_size is not None and (type(expanded_size) is not int or expanded_size < 0):
            raise ValueError('Invalid reviewed expanded_size')
        rows.append(dict(name=name, version=version, url=url, filename=filename,
                         sha256=sha.lower(), size=size, expanded_size=expanded_size))
    return rows


def space_preflight(report, *, free_bytes=None, reserve_bytes=FLOOR,
                    margin_bytes=INSTALL_MARGIN):
    """Calculate installation admission before downloading any wheel.

    ``expanded_size`` is optional because ordinary pip reports do not carry it.
    When one is missing the result is deliberately ``UNKNOWN``; archive bytes
    are not a safe proxy for the extracted ROCm payload.  This makes the
    previous long-download/late-disk-failure mode visible to the caller.
    """
    rows = reviewed_rows(report)
    if report.get('local_wheels'):
        raise ValueError('Preflight must include local wheel expansion; use exact cached installation admission')
    if type(reserve_bytes) is not int or reserve_bytes < FLOOR:
        raise ValueError('reserve_bytes must include the 3GiB floor')
    if type(margin_bytes) is not int or margin_bytes < 0:
        raise ValueError('margin_bytes must be a non-negative integer')
    missing = [row['filename'] for row in rows if row['expanded_size'] is None]
    archive_bytes = sum(row['size'] or 0 for row in rows)
    expanded_bytes = sum(row['expanded_size'] or 0 for row in rows)
    required = None if missing else reserve_bytes + margin_bytes + 2 * expanded_bytes
    result = dict(schema='pi0.amd.install_space_preflight.v1',
                  status='UNKNOWN' if missing else 'PASS',
                  wheel_count=len(rows), archive_bytes=archive_bytes,
                  expanded_bytes=expanded_bytes if not missing else None,
                  missing_expanded_size=missing, required_free_bytes=required,
                  reserve_bytes=reserve_bytes, margin_bytes=margin_bytes)
    if free_bytes is not None:
        if type(free_bytes) is not int or free_bytes < 0:
            raise ValueError('free_bytes must be a non-negative integer')
        result['free_bytes'] = free_bytes
        result['disk_admission'] = ('UNKNOWN' if required is None
                                    else 'PASS' if free_bytes >= required else 'BLOCKED')
    return result


def reviewed_local_rows(report, cache_dir):
    """Local build artifacts must already be staged and hash-verified in cache."""
    remote = reviewed_rows(report)
    names = {r['name'] for r in remote}
    files = {r['filename'].lower() for r in remote}
    result = []
    root = Path(cache_dir).resolve()
    for row in report.get('local_wheels', []):
        name = re.sub(r'[-_.]+', '-', row['name']).lower()
        filename = row['filename']
        if not re.fullmatch(r'[A-Za-z0-9_.+\-]+\.whl', filename):
            raise ValueError('Invalid local wheel filename')
        parts = filename[:-4].split('-')
        if len(parts) not in (5, 6) or re.sub(r'[-_.]+', '-', parts[0]).lower() != name or parts[1] != row['version']:
            raise ValueError('Local wheel name/version mismatch')
        if name in names or filename.lower() in files:
            raise ValueError('Duplicate local/remote wheel')
        if type(row['bytes']) is not int or row['bytes'] <= 0 or not re.fullmatch('[a-f0-9]{64}', row['sha256']):
            raise ValueError('Exact local wheel size and SHA required')
        path = root/filename
        if path.is_symlink() or path.resolve().parent != root:
            raise ValueError('Local wheel escapes cache')
        if path.stat().st_size != row['bytes'] or _sha256(path) != row['sha256']:
            raise ValueError('Local wheel identity mismatch')
        names.add(name); files.add(filename.lower())
        result.append(dict(name=name, version=row['version'], filename=filename,
                           bytes=row['bytes'], sha256=row['sha256']))
    return result


def materialize(report, cache_dir, *, max_seconds=600, max_bytes=16*1024**3):
    rows = reviewed_rows(report)  # Entire plan validated before the first network request.
    if max_seconds <= 0 or max_bytes <= 0:
        raise ValueError('Positive setup budgets required')
    cache_dir = Path(cache_dir).resolve(); cache_dir.mkdir(parents=True, exist_ok=True)
    if (cache_dir/'WHEELHOUSE.json').exists():
        raise FileExistsError('Completed manifest exists; use install only or a new cache directory')
    receipts = reviewed_local_rows(report, cache_dir)  # Fail before any remote request.
    used = sum(row['bytes'] for row in receipts)
    if used >= max_bytes:
        raise ValueError('Local artifacts exhaust wheelhouse byte budget')
    started = time.monotonic()
    for row in rows:
        remaining = max_seconds - (time.monotonic()-started)
        if remaining <= 0 or used >= max_bytes:
            raise TimeoutError('Wheelhouse budget exhausted; verified files and partials retained')
        receipt = download(row['url'], cache_dir/row['filename'], expected_sha256=row['sha256'],
                           expected_size=row['size'], max_seconds=remaining, max_bytes=max_bytes-used)
        used += receipt['bytes']
        receipts.append(dict(name=row['name'], version=row['version'], filename=row['filename'],
                             sha256=row['sha256'], bytes=receipt['bytes']))
    manifest = dict(schema='pi0.amd.wheelhouse.v2', status='READY', wheels=receipts, bytes=used,
                    report_sha256=hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest())
    _write_json(cache_dir/'WHEELHOUSE.json', manifest)
    return manifest


def local_pip_argv(python, cache_dir, wheels):
    """Only verified wheelhouse paths, only a non-inheriting venv, with pip hash enforcement."""
    python = Path(python).absolute()  # Do not resolve the venv interpreter symlink.
    config = python.parent.parent/'pyvenv.cfg'
    values = dict(line.split('=', 1) for line in config.read_text().splitlines() if '=' in line)
    if {k.strip().lower(): v.strip().lower() for k, v in values.items()}.get('include-system-site-packages') != 'false':
        raise ValueError('Isolated venv required')
    if not python.is_file():
        raise FileNotFoundError(python)
    cache_dir = Path(cache_dir).resolve()
    manifest = json.loads((cache_dir/'WHEELHOUSE.json').read_text())
    members = manifest['wheels']
    if wheels != [r['filename'] for r in members] or not wheels or manifest['status'] != 'READY':
        raise ValueError('Install exact completed wheelhouse, no URLs or partial selection')
    lines = []
    for row in members:
        target = cache_dir/row['filename']
        if target.is_symlink() or target.resolve().parent != cache_dir or target.suffix != '.whl':
            raise ValueError('Wheel escapes cache')
        if target.stat().st_size != row['bytes'] or _sha256(target) != row['sha256']:
            raise ValueError('Cached wheel identity changed')
        lines.append(target.as_uri() + ' --hash=sha256:' + row['sha256'])
    requirements = cache_dir/'offline-requirements.txt'
    content = '\n'.join(lines)+'\n'
    if requirements.exists():
        if requirements.read_text(encoding='utf-8') != content:
            raise ValueError('Existing offline requirements differ')
    else:
        with requirements.open('x', encoding='utf-8') as stream:
            stream.write(content)
    return [str(python), '-m', 'pip', '--isolated', 'install', '--no-index',
            '--no-deps', '--require-hashes', '-r', str(requirements)]


def install(cache_dir, venv, *, final_check=True, runner=None):
    """Fresh isolated environment only. Failure retains venv/logs, never retries in place."""
    if sys.platform != 'linux':
        raise RuntimeError('Install is cloud Linux only')
    runner = runner or run
    venv = Path(venv).absolute()
    if venv.exists():
        raise FileExistsError('Fresh venv path required; failed installs are evidence')
    manifest = json.loads((Path(cache_dir)/'WHEELHOUSE.json').read_text())
    expanded = 0
    cache = Path(cache_dir).resolve()
    for row in manifest['wheels']:
        wheel = cache/row['filename']
        if wheel.is_symlink() or wheel.resolve().parent != cache or wheel.stat().st_size != row['bytes'] or _sha256(wheel) != row['sha256']:
            raise ValueError('Wheel identity changed before installation admission')
        with zipfile.ZipFile(wheel) as archive:
            expanded += sum(item.file_size for item in archive.infolist())
    # Installed payload + temporary extraction + a bytecode/venv margin + disk floor.
    reserve = FLOOR + INSTALL_MARGIN + 2*expanded
    if shutil.disk_usage(venv.parent).free < reserve:
        raise OSError('Insufficient installation space: twice wheel expansion + 1GiB margin + 3GiB floor')
    venv.mkdir()  # claim before creating environment; no system-site-packages flag
    runner([sys.executable, '-m', 'venv', str(venv)], timeout=90, log=venv/'create.log')
    python = venv/'bin/python'
    argv = local_pip_argv(python, cache_dir, [r['filename'] for r in manifest['wheels']])
    runner(argv, timeout=600, log=venv/'install.log')
    if final_check:
        runner([python, '-m', 'pip', '--isolated', 'check'], timeout=60, log=venv/'pip-check.log')
    _write_json(venv/'INSTALLED.json', dict(status=('PACKAGES_INSTALLED_NOT_HIP_QUALIFIED' if final_check
                else 'BINARY_STAGE_ONLY_SOURCE_AND_PIP_CHECK_PENDING'),
                wheelhouse_report_sha256=manifest['report_sha256']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, help='Required for caching; omitted for install-only')
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--venv', type=Path, help='Explicit installation to a fresh isolated Linux venv')
    parser.add_argument('--space-preflight', action='store_true',
                        help='Validate expansion metadata and disk admission without downloading')
    args = parser.parse_args()
    if not args.report and not args.venv:
        parser.error('Need --report (cache), --venv (install), or both')
    if args.space_preflight:
        if not args.report or args.venv:
            parser.error('--space-preflight requires --report and cannot be combined with --venv')
        cache_parent = args.cache_dir if args.cache_dir.exists() else args.cache_dir.parent
        free = shutil.disk_usage(cache_parent).free
        result = space_preflight(json.loads(args.report.read_text()), free_bytes=free)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result['status'] == 'PASS' and result.get('disk_admission') == 'PASS' else 2)
    if args.report:
        print(json.dumps(materialize(json.loads(args.report.read_text()), args.cache_dir), indent=2))
    if args.venv:
        install(args.cache_dir, args.venv)


if __name__ == '__main__':
    main()
