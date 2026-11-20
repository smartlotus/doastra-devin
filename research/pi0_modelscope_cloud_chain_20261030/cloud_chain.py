"""One-shot AMD cloud chain: verified wheelhouse -> pinned install -> HIP preflight -> bind -> qualification run.

Written for the ModelScope DSW instance where the pinned wheels, official Base bytes,
common96 data and both VCS repositories already live on the NAS. It never re-downloads a
file whose bytes already match the reviewed SHA, and it never widens the frozen allowance:
the session start epoch is supplied by the caller from the instance's own allocation time,
and the qualification run is refused (recorded, not hidden) when the remaining window
cannot fit it.

No work happens on import.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ENV_PACKAGE = 'research/pi0_modelscope_env_20261028'
AMD_PACKAGE = 'research/pi0_modelscope_amd_20261028'
RUNNER_PACKAGE = 'research/pi0_modelscope_runner_20261028'
SLOW_WHEELS = ('torch', 'torchvision', 'triton-rocm')
ALLOWANCE_SECONDS = 7200.0
CLOSEOUT_SECONDS = 1200.0
MIN_RUN_WINDOW = 600.0
# Operating estimates for the wall time of each pinned phase on this image, used only to
# decide whether an honest window for the run still exists. The hard timeout per phase is
# the separate, larger stage cap; neither value widens the frozen allowance.
PHASE_ESTIMATE = {'cache': 900.0, 'binary': 1500.0, 'source': 600.0}


def phase_may_start(remaining: float, phase: str) -> bool:
    """Gate a pinned phase on its operating estimate, never on its timeout cap."""
    return remaining >= PHASE_ESTIMATE[phase] + MIN_RUN_WINDOW


def sha256(path: Path, block: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(block), b''):
            digest.update(chunk)
    return digest.hexdigest()


def matches(path: Path, row: dict) -> bool:
    """True only for a real file whose exact bytes equal the reviewed size and SHA."""
    return (path.is_file() and not path.is_symlink() and path.stat().st_size == row['size']
            and sha256(path) == row['sha256'])


class Progress:
    """Append-visible status on the NAS so a dropped browser session loses nothing."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def __call__(self, state: str, **fields) -> dict:
        value = dict(state=state, epoch=round(time.time(), 2), **fields)
        temporary = self.path.with_name(self.path.name + '.tmp')
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        os.replace(temporary, self.path)
        print(json.dumps(value, sort_keys=True), flush=True)
        return value


def window(session_start: float, now: float | None = None) -> dict:
    """Frozen allowance: two hours from the earliest observed allocation, 1200 s for closeout."""
    now = time.time() if now is None else now
    deadline = session_start + ALLOWANCE_SECONDS
    worker_last = deadline - CLOSEOUT_SECONDS
    return dict(session_start=session_start, overall_deadline=deadline, worker_last=worker_last,
                remaining=round(worker_last - now, 1),
                fits_run=(worker_last - now) >= MIN_RUN_WINDOW)


def seed(report: dict, rows: list[dict], wheelhouse: Path, sources: list[Path],
         progress: Progress) -> dict:
    """Copy only bytes that already match the reviewed identity; everything else stays for materialize."""
    wheelhouse.mkdir(parents=True, exist_ok=True)
    placed, deferred = [], []
    for row in rows:
        target = wheelhouse / row['filename']
        if matches(target, row):
            placed.append(dict(name=row['name'], state='already'))
            continue
        found = next((base / row['filename'] for base in sources if matches(base / row['filename'], row)), None)
        if found is None:
            deferred.append(row['name'])
            continue
        started = time.monotonic()
        staging = target.with_name(target.name + '.copying')
        shutil.copyfile(found, staging)
        if not matches(staging, row):
            raise IOError('Copied bytes differ from the reviewed identity: ' + row['filename'])
        os.replace(staging, target)
        placed.append(dict(name=row['name'], state='seeded', bytes=row['size'],
                           seconds=round(time.monotonic() - started, 1)))
        progress('seeding', placed=len(placed), deferred=deferred)
    return dict(placed=placed, deferred=deferred)


def run_process(argv: list[str], log: Path, cap: float) -> dict:
    started = time.monotonic()
    with Path(log).open('w', encoding='utf-8') as stream:
        process = subprocess.Popen([str(x) for x in argv], stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=cap)
        except subprocess.TimeoutExpired:
            try:
                if hasattr(os, 'killpg'):
                    os.killpg(process.pid, 9)
                else:
                    process.kill()
            except OSError:
                pass
            process.wait(timeout=30)
            raise
    return dict(returncode=code, seconds=round(time.monotonic() - started, 1))


def execute(root: Path, attempt: Path, session_start: float, updates: int, python: str = sys.executable) -> dict:
    """Run the whole chain and return the terminal receipt. Raises on any failed admission."""
    root, attempt = Path(root).absolute(), Path(attempt).absolute()
    progress = Progress(root / 'CLOUD_CHAIN.json')
    environment = root / 'pi0_proj_r2' / ENV_PACKAGE
    sys.path.insert(0, str(environment))
    import cached_install
    import setup_chain

    started = time.monotonic()
    if attempt.exists():
        raise FileExistsError('Fresh attempt required; the previous attempt is evidence')
    if shutil.disk_usage(attempt.parent).free < cached_install.FLOOR + cached_install.INSTALL_MARGIN:
        raise OSError('Attempt filesystem cannot hold the install reserve')

    report_path = root / 'pi0_r2' / 'setup_assets' / 'remote_wheels.json'
    evdev = root / 'pi0_r2' / 'setup_assets' / 'wheels' / setup_chain.EVDEV_NAME
    repositories = root / 'pi0_sources_r2'
    progress('admission', attempt=str(attempt))
    plan = setup_chain.plan(report_path, evdev, repositories)
    rows = cached_install.reviewed_rows(plan)

    sources = [root / 'pi0_wheels', root / 'pi0_cache_r2']
    missing_slow = [row['name'] for row in rows
                    if row['name'] in SLOW_WHEELS
                    and not any(matches(base / row['filename'], row) for base in sources)]
    if missing_slow:
        progress('abort_slow_wheels_absent', missing=missing_slow,
                 meaning='the multi-gigabyte ROCm artifacts are not on the NAS; transport them first')
        raise RuntimeError('Slow ROCm wheels absent: ' + ','.join(missing_slow))

    attempt.mkdir()
    (attempt / 'PLAN.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    wheelhouse = attempt / 'wheelhouse'
    wheelhouse.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(evdev, wheelhouse / setup_chain.EVDEV_NAME)
    seeded = seed(plan, rows, wheelhouse, sources, progress)
    progress('seeded', placed=len(seeded['placed']), deferred=seeded['deferred'])

    phases = []
    for phase in ('cache', 'binary', 'source'):
        remaining = window(session_start)['remaining']
        cap = 1500.0 if phase == 'cache' else 1800.0
        if not phase_may_start(remaining, phase):
            progress('refused_before_phase', phase=phase, remaining=round(remaining, 1),
                     meaning='continuing would leave no honest window for the qualification run')
            raise TimeoutError('Frozen allowance cannot cover phase ' + phase)
        phases.append(run_process(
            [python, '-B', str(environment / 'setup_chain.py'), '--execute', '--phase', phase,
             '--attempt', str(attempt), '--repositories', str(repositories.resolve()),
             '--max-bytes', str(16 * 1024 ** 3), '--stage-seconds', str(cap)],
            attempt / ('PHASE-' + phase + '.log'), cap + 120))
        progress('phase_done', phase=phase, returncode=phases[-1]['returncode'])
        if phases[-1]['returncode']:
            raise subprocess.CalledProcessError(phases[-1]['returncode'], phase)

    venv_python = attempt / 'venv' / 'bin' / 'python'
    check = subprocess.run([str(venv_python), '-B', '-m', 'pip', '--isolated', 'check'],
                           capture_output=True, text=True, timeout=180)
    if check.returncode:
        progress('pip_check_failed', out=check.stdout[-500:], err=check.stderr[-500:])
        raise RuntimeError('pip check failed in the installed environment')

    env_run = root / 'pi0_env_cloud_001'
    if env_run.exists():
        env_run = root / ('pi0_env_cloud_' + str(int(time.time())))
    pre = run_process([venv_python, '-B', str(root / 'pi0_proj_r2' / AMD_PACKAGE / 'prepare.py'),
                       '--run', str(env_run)], root / 'CLOUD_PREFLIGHT.log', 900)
    status = json.loads((env_run / 'RESULT.json').read_text(encoding='utf-8'))['status'] if (env_run / 'RESULT.json').exists() else 'NONE'
    progress('preflight', returncode=pre['returncode'], status=status)
    if status != 'SMALL_TENSOR_PASS_NOT_PI0':
        raise RuntimeError('HIP small-tensor preflight did not pass: ' + status)

    clock = window(session_start)
    if not clock['fits_run']:
        progress('refused_before_run', **clock,
                 meaning='environment and preflight are complete; the frozen allowance cannot fit the run')
        raise TimeoutError('Qualification run does not fit the honest window')

    binding = root / 'CLOUD_BINDING.json'
    wall = int(clock['worker_last'] - time.time())
    project = root / 'pi0_proj_r2'
    run_process([venv_python, '-B', str(project / RUNNER_PACKAGE / 'runner.py'), 'bind',
                 '--project', str(project), '--assets', str(root / 'pi0_assets_r2'),
                 '--data', str(root / 'pi0_data_r2'), '--environment', str(env_run),
                 '--output', str(binding), '--updates', str(updates), '--wall-seconds', str(wall)],
                root / 'CLOUD_BIND.log', 1800)
    progress('bound', binding=str(binding), wall_seconds=wall)

    run_dir = root / 'pi0_qual_cloud_001'
    if run_dir.exists():
        run_dir = root / ('pi0_qual_cloud_' + str(int(time.time())))
    terminal = run_process([venv_python, '-B', str(project / RUNNER_PACKAGE / 'runner.py'), 'run',
                            '--binding', str(binding), '--run', str(run_dir),
                            '--session-start-epoch', str(session_start),
                            '--overall-deadline-epoch', str(session_start + ALLOWANCE_SECONDS)],
                           root / 'CLOUD_RUN.log', max(60.0, clock['worker_last'] - time.time()) + 600)
    receipt = dict(status='QUALIFICATION_CHAIN_FINISHED', updates=updates, run_dir=str(run_dir),
                   returncode=terminal['returncode'], env_run=str(env_run), binding=str(binding),
                   seeded=len(seeded['placed']), deferred=seeded['deferred'], phases=phases,
                   elapsed_seconds=round(time.monotonic() - started, 1), **clock)
    progress('finished', **receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/mnt/workspace'))
    parser.add_argument('--attempt', type=Path, default=Path('/opt/pi0_attempt_cloud_001'))
    parser.add_argument('--session-start-epoch', type=float, required=True,
                        help='earliest observed allocation time of this instance; never reset on reconnect')
    parser.add_argument('--updates', type=int, default=10)
    parser.add_argument('--dry-run', action='store_true', help='verify inputs and window arithmetic only')
    arguments = parser.parse_args()
    clock = window(arguments.session_start_epoch)
    if arguments.dry_run:
        print(json.dumps(dict(status='CLOUD_CHAIN_PLAN_ONLY', **clock), indent=2))
        return 0 if clock['fits_run'] else 2
    try:
        receipt = execute(arguments.root, arguments.attempt, arguments.session_start_epoch, arguments.updates)
    except BaseException as error:  # terminal state must reach the NAS, not just stderr
        Progress(arguments.root / 'CLOUD_CHAIN.json')('chain_failed',
            error_type=type(error).__name__, error=str(error)[:400], **clock)
        raise
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
