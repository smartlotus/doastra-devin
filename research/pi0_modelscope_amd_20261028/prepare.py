"""Bounded AMD environment qualification; no model, install or network calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time

FLOOR = 3 * 1024**3
HERE = Path(__file__).resolve().parent


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, default=str)
        f.write('\n')


def fresh_run(path):
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError('Run directory already exists; never overwrite or resume')
    if not path.parent.is_dir():
        raise ValueError('Run parent must already exist')
    if shutil.disk_usage(path.parent).free < FLOOR:
        raise OSError('Free disk below 3 GiB floor')
    path.mkdir(exist_ok=False)
    return path


def command(argv, directory, label, timeout):
    """Full output to exclusive files, bounded wall time; Linux process-group kill."""
    directory = Path(directory)
    if shutil.disk_usage(directory).free < FLOOR:
        raise OSError('Free disk below 3 GiB floor')
    started = time.monotonic()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    with (directory / (label + '.stdout')).open('xb') as out, (directory / (label + '.stderr')).open('xb') as err:
        p = subprocess.Popen(argv, cwd=directory, stdout=out, stderr=err, env=env,
                             start_new_session=(os.name == 'posix'))
        timed_out = False
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            if os.name == 'posix':
                os.killpg(p.pid, signal.SIGKILL)
            else:
                p.kill()  # Windows used only for child-only CPU fixtures.
            p.wait(timeout=10)
    receipt = dict(argv=argv, returncode=p.returncode, timeout=timed_out,
                   elapsed_seconds=time.monotonic()-started)
    write(directory / (label + '.json'), receipt)
    return receipt


def linux_gate():
    if platform.system() != 'Linux':
        raise RuntimeError('Actual probes require Linux; refusing local GPU access')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', required=True, type=Path)
    args = ap.parse_args()
    linux_gate()  # Before torch import or creating a run.
    root = fresh_run(args.run)
    start = time.monotonic()
    source = HERE / 'original_amd_preflight.py'
    expected = (HERE / 'original.sha256').read_text().strip()
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError('Original user preflight bytes changed')
    write(root / 'RUN.json', dict(kind='SMALL_TENSOR_ENVIRONMENT_ONLY_NOT_PI0',
          source_sha256=expected, wall_cap_seconds=720, python=sys.version,
          platform=platform.platform(), disk=shutil.disk_usage(root)._asdict(),
          meminfo=Path('/proc/meminfo').read_text(), installs=0, downloads=0))
    stages = [('original', [sys.executable, '-B', str(source)], 180),
              ('pip_freeze', [sys.executable, '-m', 'pip', 'freeze', '--all'], 60),
              ('pip_check', [sys.executable, '-m', 'pip', 'check'], 60),
              ('hip_tensor', [sys.executable, '-B', str(HERE/'tensor_probe.py')], 180)]
    receipts = {}
    for name, argv, cap in stages:
        remaining = 720 - (time.monotonic()-start)
        if remaining <= 0:
            break
        receipts[name] = command(argv, root, name, min(cap, remaining))
        # Capture full package evidence even when original probe fails; never
        # perform tensor qualification after any failed prerequisite.
        if name == 'pip_check' and any(v['returncode'] != 0 or v['timeout'] for v in receipts.values()):
            break
    passed = len(receipts) == 4 and all(v['returncode'] == 0 and not v['timeout'] for v in receipts.values())
    write(root/'RESULT.json', dict(status='SMALL_TENSOR_PASS_NOT_PI0' if passed else 'QUALIFICATION_FAILED',
          stages=receipts, elapsed_seconds=time.monotonic()-start, pi0_calls=0, installs=0, downloads=0))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
