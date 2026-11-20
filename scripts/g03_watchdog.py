"""Worker watchdog for the deployment-efficiency measurement rounds.

Watches exactly one worker identity (a command-line fragment, never a PID or
window title) and its run heartbeat. If the process is alive but the heartbeat
is stale beyond STALE_SECONDS - the observed signature of lid-close/lock
freezing the MuJoCo/GLFW rendering context - the watchdog kills that process
tree and relaunches the same authorized command. Committed receipts make the
resume exact; the budget ledger keeps every charge.

Read-only elsewhere: the watchdog never touches gates, locks, STOP files or
the budget ledger by hand. A single empty process query is not proof of exit
(the CIM query is flaky under load); two consecutive misses are required.
"""
import argparse
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / 'runs' / 'g03_peval_v2_92059f43fbd0'
PYTHON = Path(r'C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe')
STALE_SECONDS = 900
POLL_SECONDS = 60


def log(message, log_path):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}"
    print(line, flush=True)
    with open(log_path, 'a', encoding='utf-8') as stream:
        stream.write(line + '\n')


def worker_pids(pattern):
    """PIDs whose command line identifies this exact task (never PID-only)."""
    script = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
              "ForEach-Object { \"{0}|{1}\" -f $_.ProcessId, $_.CommandLine }")
    out = subprocess.run(['powershell', '-NoProfile', '-Command', script],
                         capture_output=True, text=True, timeout=30)
    pids = []
    for line in out.stdout.splitlines():
        pid, _, cmdline = line.partition('|')
        if pattern in cmdline:
            pids.append(int(pid))
    return pids


def kill_tree(pid):
    subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'],
                   capture_output=True, text=True, timeout=30)


def launch(python, worker_script, launch_args, log_path):
    cmd = [str(python), '-B', worker_script, *launch_args]
    subprocess.Popen(cmd, cwd=str(ROOT),
                     stdout=open(log_path, 'ab'), stderr=subprocess.STDOUT)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default=str(DEFAULT_RUN))
    parser.add_argument('--pattern', default='g03_runner.py quality',
                        help='command-line fragment identifying the watched worker')
    parser.add_argument('--worker-script',
                        default='research/deployment_efficiency/g03_runner.py')
    parser.add_argument('--launch-args', nargs='*', default=['quality'])
    parser.add_argument('--log', default=None)
    args = parser.parse_args(argv)
    run = Path(args.run)
    heartbeat = run / 'heartbeat.json'
    log_path = Path(args.log) if args.log else (
        ROOT / '.runtime' / 'tmp' / ('watchdog_' + Path(args.worker_script).stem + '.log'))
    log(f'watchdog started: run={run} pattern={args.pattern!r} '
        f'worker={args.worker_script} launch_args={args.launch_args}', log_path)
    empty_strikes = 0
    while True:
        time.sleep(POLL_SECONDS)
        try:
            pids = worker_pids(args.pattern)
        except (subprocess.TimeoutExpired, OSError) as exc:
            log(f'process query failed ({type(exc).__name__}); retry next cycle', log_path)
            continue
        if not pids:
            empty_strikes += 1
            if empty_strikes < 2:
                log('process query returned empty once; confirming next cycle', log_path)
                continue
            log('no worker process two cycles in a row; exiting watchdog', log_path)
            return 0
        empty_strikes = 0
        try:
            age = time.time() - heartbeat.stat().st_mtime
        except OSError:
            age = None
        if age is not None and age < STALE_SECONDS:
            continue
        log(f'heartbeat stale ({age if age is not None else "no heartbeat"}s) with '
            f'pids {pids}: killing and relaunching', log_path)
        for pid in pids:
            try:
                kill_tree(pid)
            except (subprocess.TimeoutExpired, OSError) as exc:
                log(f'kill failed for {pid}: {type(exc).__name__}: {exc}', log_path)
        time.sleep(10)
        try:
            still = worker_pids(args.pattern)
        except (subprocess.TimeoutExpired, OSError):
            still = []
            log('post-kill process query failed; assuming relaunch needed', log_path)
        if not still:
            launch(PYTHON, args.worker_script, args.launch_args, log_path)
            log('worker relaunched', log_path)
        else:
            log('worker still alive after kill; will retry next cycle', log_path)


if __name__ == '__main__':
    raise SystemExit(main())
