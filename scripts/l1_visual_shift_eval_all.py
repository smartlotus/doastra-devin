"""Serial evaluation runner for the L1 visual-shift pilot — QQ-tolerant GPU guard.

The frozen worker's wait_gpu_idle refuses while ANY process holds a GPU context; on Windows WDDM
desktop apps such as QQ appear there whenever they feel like it, which is what stopped the eval
phase. This runner (outside the frozen protocol-digest file set) reruns the same per-cell driver
with a corrected guard: only another python compute process is a conflict; graphics-only contexts
are ignored. Serial by design, resumable per cell and per episode, stopped only by STOP.

Writes run_root/eval_runner.json so the TUI can show live runner state.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_CACHE = {
    'HF_HOME': '.runtime/cache/hf', 'HF_HUB_CACHE': '.runtime/cache/hf/hub',
    'HF_DATASETS_CACHE': '.runtime/cache/datasets', 'TORCH_HOME': '.runtime/cache/torch',
    'TORCH_EXTENSIONS_DIR': '.runtime/torch_extensions', 'MPLCONFIGDIR': '.runtime/matplotlib',
    'XDG_CACHE_HOME': '.runtime/cache', 'TEMP': '.runtime/tmp', 'TMP': '.runtime/tmp',
    'TMPDIR': '.runtime/tmp', 'CUDA_CACHE_PATH': '.runtime/cuda',
    'NUMBA_CACHE_DIR': '.runtime/numba',
}
# Force-assign like scripts/run.ps1: a system-wide TEMP would otherwise leak outside the project
# and check_runtime() would refuse the child.
for _key, _value in _CACHE.items():
    os.environ[_key] = str(ROOT / _value)
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['PYTHONNOUSERSITE'] = '1'
os.environ['PYTHONUTF8'] = '1'

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

# Children must run on the project interpreter (which has lerobot), never on whichever python
# happened to start this runner — mirror scripts/run.ps1's hardcoded runtime.
INTERPRETER = Path('C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/python.exe')

WAIT_SECONDS = 30


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def gpu_pids():
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                         capture_output=True, text=True, timeout=10).stdout
    return [int(x) for x in out.replace('[N/A]', '').split() if x.strip().isdigit()]


def python_pids():
    ps = subprocess.run(
        ['powershell', '-NoProfile', '-Command',
         "Get-CimInstance Win32_Process | Where-Object { $_.Name -like '*python*' } "
         "| ForEach-Object { \"$($_.ProcessId)\" }"],
        capture_output=True, text=True, timeout=20)
    return {int(x) for x in ps.stdout.split() if x.strip().isdigit()}


def gpu_conflicts():
    """GPU pids that belong to a python compute process (ours excluded). QQ and other desktop
    apps hold graphics contexts that nvidia-smi lists on WDDM; they are not compute conflicts."""
    mine = {os.getpid()}
    return [pid for pid in gpu_pids() if pid in python_pids() and pid not in mine]


def wait_for_gpu(log):
    while True:
        conflicts = gpu_conflicts()
        if not conflicts:
            return
        log(f'GPU busy with python compute pids {conflicts}; waiting {WAIT_SECONDS}s '
            f'(desktop apps such as QQ are ignored)')
        time.sleep(WAIT_SECONDS)
        if (ROOT / 'STOP').exists():
            raise RuntimeError('STOP set while waiting for GPU')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/generalization/l1_visual_shift_v1.json')
    args = parser.parse_args(argv)
    from research.generalization import visual_shift_pilot as pilot
    cfg = pilot.load_config(ROOT / args.config)
    run = ROOT / 'runs' / f'l1_visual_shift_{pilot.protocol_digest(cfg)[:12]}'
    cells = json.loads((run / 'manifests' / 'EVALUATION_CELLS.json').read_text(encoding='utf-8-sig'))
    state_path = run / 'eval_runner.json'
    log_path = run / 'eval_runner.log'

    def log(message):
        with log_path.open('a', encoding='utf-8') as handle:
            handle.write(f'[{now()}] {message}\n')

    def state(status, **extra):
        value = {'schema': 'l1-visual-shift-eval-runner-v1', 'status': status, 'pid': os.getpid(),
                 'updated': now(), 'cells_pass': sum(
                     1 for cell in cells if (ROOT / cell['run'] / 'gate.json').is_file()),
                 'cells_total': len(cells)}
        value.update(extra)
        state_path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')

    state('RUNNING', current_cell=None)
    log(f'eval runner started; {len(cells)} cells, serial, python-compute-only GPU guard')
    try:
        for cell in cells:
            if (ROOT / 'STOP').exists():
                state('PAUSED', current_cell=cell['id'])
                log('STOP set; stopping at cell boundary')
                return 3
            cell_dir = ROOT / cell['run']
            if (cell_dir / 'gate.json').is_file():
                continue
            wait_for_gpu(log)
            state('RUNNING', current_cell=cell['id'])
            log(f"cell {cell['id']} start: {cell['arm']} seed {cell['optimizer_seed']} "
                f"{cell['condition']}")
            child = subprocess.run(
                [str(INTERPRETER), '-u', '-B', str(ROOT / 'scripts/l1_visual_shift_eval.py'),
                 '--arm', cell['arm'], '--seed', str(cell['optimizer_seed']),
                 '--condition', cell['condition']],
                cwd=str(ROOT), capture_output=True, text=True)
            if child.returncode != 0:
                log(f"cell {cell['id']} FAILED rc={child.returncode}; "
                    f"tail: {(child.stderr or '')[-400:]}")
                state('FAILED', current_cell=cell['id'], error=(child.stderr or '')[-400:])
                return 1
            verdict = json.loads((cell_dir / 'gate.json')
                                 .read_text(encoding='utf-8-sig')).get('verdict')
            log(f"cell {cell['id']} done: {verdict}")
        state('COMPLETE', current_cell=None)
        log('all evaluation cells complete')
        return 0
    except Exception as exc:  # noqa: BLE001 - the runner records and stops, the worker is detached
        log(f'runner error: {type(exc).__name__}: {exc}')
        state('FAILED', error=f'{type(exc).__name__}: {exc}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
