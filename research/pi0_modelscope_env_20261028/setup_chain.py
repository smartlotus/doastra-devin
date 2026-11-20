"""Pinned 103-package setup: read-only plan by default; explicit Linux execution.

No weights, provider calls, global installation, or HIP qualification. STOP is
observed at bounded stage boundaries; timeout kills only the owned stage group.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

try:
    from . import cached_install as binary, offline_source_install as source
except ImportError:
    import cached_install as binary
    import offline_source_install as source

REPORT_SHA = '4e495f1c6889239b9cf8eaee3e53a4b239d8656a5530992172708248e4904f2d'
EVDEV_SHA = 'b8ecd2c0d6065fc4d7edc01e3daca1d4b1cdd7de793c0dc7bea6af99b83934e4'
EVDEV_NAME = 'evdev-1.9.2-cp312-cp312-linux_x86_64.whl'


def plan(report, evdev, repositories):
    """Read and verify local inputs, including real Git object integrity."""
    report, evdev, repositories = Path(report), Path(evdev), Path(repositories)
    if binary._sha256(report) != REPORT_SHA:
        raise ValueError('Fixed remote report SHA differs')
    data = json.loads(report.read_text(encoding='utf-8'))
    rows = binary.reviewed_rows(data)
    if len(rows) != 100 or data.get('local_wheels'):
        raise ValueError('Require exact 100-remote-wheel report')
    if evdev.name != EVDEV_NAME or evdev.is_symlink() or evdev.stat().st_size != 114542 or binary._sha256(evdev) != EVDEV_SHA:
        raise ValueError('Fixed evdev wheel differs')
    git = shutil.which('git')
    if not git:
        raise FileNotFoundError('git')
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull,
               GIT_NO_REPLACE_OBJECTS='1', GIT_ALLOW_PROTOCOL='file')
    for key in list(env):
        if key.startswith('GIT_CONFIG') and key not in ('GIT_CONFIG_NOSYSTEM', 'GIT_CONFIG_GLOBAL'):
            del env[key]
    for name, commit in source.COMMITS.items():
        repo = repositories / (name + '.git')
        actual = subprocess.check_output([git, '-C', str(repo), 'rev-parse', 'HEAD'], env=env, text=True, timeout=15).strip()
        if actual != commit:
            raise ValueError('Fixed source HEAD differs: ' + name)
        subprocess.run([git, '-C', str(repo), 'fsck', '--full'], env=env, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=45)
    data['local_wheels'] = [dict(name='evdev', version='1.9.2', filename=EVDEV_NAME,
                                bytes=114542, sha256=EVDEV_SHA)]
    return data


def stopped(paths):
    if any(Path(p).exists() for p in paths):
        raise InterruptedError('STOP requested; no downstream stage started; attempt retained')


def stage(argv, log, timeout):
    """Bound a whole stage, including its pip/git descendants on Linux."""
    with Path(log).open('x', encoding='utf-8') as stream:
        process = subprocess.Popen(list(map(str, argv)), stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if sys.platform == 'linux':
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            process.wait(timeout=10)
            raise
        if code:
            if sys.platform == 'linux':
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            raise subprocess.CalledProcessError(code, argv)


def child_run(argv, timeout, log):
    """Keep nested pip/venv children inside the supervisor's owned group."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('PIP_')}
    env.update(PYTHONDONTWRITEBYTECODE='1', PIP_CONFIG_FILE=os.devnull,
               PIP_NO_INPUT='1', PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_NO_CACHE_DIR='1')
    with Path(log).open('x', encoding='utf-8') as stream:
        subprocess.run(list(map(str, argv)), env=env, stdout=stream,
                       stderr=subprocess.STDOUT, timeout=timeout, check=True)


def execute(report, evdev, repositories, attempt, *, max_seconds=1800,
            stage_seconds=600, max_bytes=16*1024**3, stop_paths=()):
    if sys.platform != 'linux' or sys.version_info[:2] != (3, 12):
        raise RuntimeError('Execution requires Linux CPython 3.12')
    if (not math.isfinite(max_seconds) or not math.isfinite(stage_seconds)
            or max_seconds <= 0 or stage_seconds <= 0
            or type(max_bytes) is not int or max_bytes <= 114542):
        raise ValueError('Positive, independent setup budgets required')
    attempt = Path(attempt).absolute()
    if attempt.exists():
        raise FileExistsError('Fresh attempt required; never reuse failed venv')
    started = time.monotonic()
    stopped(stop_paths)
    data = plan(report, evdev, repositories)
    stopped(stop_paths)
    if shutil.disk_usage(attempt.parent).free < binary.FLOOR + binary.INSTALL_MARGIN:
        raise OSError('Setup reserve unavailable')
    attempt.mkdir()  # atomic single-writer claim
    try:
        (attempt/'PLAN.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
        cache = attempt/'wheelhouse'; cache.mkdir()
        shutil.copyfile(evdev, cache/EVDEV_NAME)
        script = Path(__file__).resolve()
        for phase in ('cache', 'binary', 'source'):
            stopped(stop_paths)
            remaining = max_seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError('Total setup budget exhausted')
            stage([sys.executable, '-B', script, '--execute', '--phase', phase, '--attempt', attempt,
                   '--repositories', Path(repositories).resolve(), '--max-bytes', max_bytes,
                   '--stage-seconds', min(stage_seconds, remaining)],
                  attempt/(phase+'.log'), min(stage_seconds, remaining))
            stopped(stop_paths)
        if time.monotonic() - started >= max_seconds:
            raise TimeoutError('Total setup budget exhausted before receipt')
        receipt = dict(status='103_PACKAGE_SETUP_PIP_CHECK_PASSED_NOT_HIP_QUALIFIED',
                       remote_wheels=100, local_wheels=1, sources=source.COMMITS,
                       report_sha256=REPORT_SHA, elapsed_seconds=time.monotonic()-started)
        binary._write_json(attempt/'SETUP.json', receipt)
        return receipt
    except BaseException as error:
        binary._write_json(attempt/'FAILED.json', dict(error_type=type(error).__name__,
                           error=str(error), elapsed_seconds=time.monotonic()-started,
                           status='RETAINED_NO_RETRY_IN_PLACE'))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, default=Path('setup_assets'),
                   help='Portable assets root; defaults to ./setup_assets')
    p.add_argument('--report', type=Path)
    p.add_argument('--evdev', type=Path)
    p.add_argument('--repositories', type=Path)
    p.add_argument('--attempt', type=Path)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--max-seconds', type=float, default=1800)
    p.add_argument('--stage-seconds', type=float, default=600)
    p.add_argument('--max-bytes', type=int, default=16*1024**3)
    p.add_argument('--stop-path', type=Path, action='append', default=[])
    p.add_argument('--phase', choices=('cache', 'binary', 'source'), help=argparse.SUPPRESS)
    a = p.parse_args()
    if (not math.isfinite(a.max_seconds) or not math.isfinite(a.stage_seconds)
            or a.max_seconds <= 0 or a.stage_seconds <= 0 or a.max_bytes <= 114542):
        p.error('Finite positive setup and phase budgets required')
    a.report = a.report or a.assets/'remote_wheels.json'
    a.evdev = a.evdev or a.assets/'wheels'/EVDEV_NAME
    a.repositories = a.repositories or a.assets/'repositories'
    if a.phase:
        if not a.execute:
            p.error('Internal phases require explicit --execute')
        if not a.attempt:
            p.error('Phase needs --attempt')
        if sys.platform != 'linux' or sys.version_info[:2] != (3, 12):
            raise RuntimeError('Internal execution requires Linux CPython 3.12')
        cache = a.attempt/'wheelhouse'
        if a.phase == 'cache':
            binary.materialize(json.loads((a.attempt/'PLAN.json').read_text()), cache,
                               max_seconds=a.stage_seconds, max_bytes=a.max_bytes)
        elif a.phase == 'binary':
            binary.install(cache, a.attempt/'venv', final_check=False, runner=child_run)
        else:
            source.install(a.attempt/'venv/bin/python', a.repositories, a.attempt/'source', create_sessions=False)
        return
    if not a.report or not a.evdev:
        p.error('--report and --evdev required')
    if a.execute:
        if not a.attempt:
            p.error('--execute requires a fresh --attempt')
        result = execute(a.report, a.evdev, a.repositories, a.attempt,
                         max_seconds=a.max_seconds, stage_seconds=a.stage_seconds,
                         max_bytes=a.max_bytes, stop_paths=[Path.cwd()/'STOP', a.attempt/'STOP', *a.stop_path])
    else:
        data = plan(a.report, a.evdev, a.repositories)
        result = dict(status='VERIFIED_PLAN_ONLY_NO_INSTALL_NO_NETWORK', remote_wheels=100,
                      local_wheels=len(data['local_wheels']), sources=source.COMMITS,
                      order=['cache_101', 'install_binary_101_without_pip_check',
                             'install_fixed_sources_2', 'source_provenance', 'final_pip_check'],
                      setup_seconds=a.max_seconds, per_stage_seconds=a.stage_seconds)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
