"""Two bounded CPU ingress conditions, before any MuJoCo import."""
from pathlib import Path
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
import traceback

BASE = Path('/content/doastra_can_r2')
OWNER = '01a15680-b37d-7193-9190-f5410765f9a7'


def exclusive(path, value):
    with path.open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def child(mode, root):
    # This identity precedes all payload verification/imports.
    ticks = Path('/proc/self/stat').read_text().split()[21]
    exclusive(root / 'CHILD_STARTED.json', dict(pid=os.getpid(), proc_start_ticks=ticks,
              epoch=time.time(), interpreter=sys.executable, mode=mode, owner_chat=OWNER))
    print('C0_CHILD_STARTED ' + mode, flush=True)
    if mode == 'early_error':
        print('C0_EXPECTED_EARLY_ERROR', file=sys.stderr, flush=True)
        raise RuntimeError('Deliberate CPU-only early exception; no native import')
    exclusive(root / 'WORK_COMMITTED.json', dict(status='CPU_MARKER_ONLY', mode=mode,
              native_imports=0, compiles=0, physics=0, renders=0, optimizer_updates=0))
    print('C0_CHILD_COMPLETE', flush=True)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == '--child':
        child(sys.argv[2], Path(sys.argv[3]))
        return
    start = time.monotonic()
    BASE.mkdir(exist_ok=True)
    root = BASE / 'c0_v1'
    root.mkdir()  # Existing/closed/UNKNOWN ingress cannot be replayed.
    exclusive(root / 'RESERVATION.json', dict(owner_chat=OWNER, epoch=time.time(),
              worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              log_root=str(root), conditions=['normal', 'early_error'], max_seconds=300,
              max_bytes=16*1024**2, native_imports=0))
    records = []
    try:
        if sys.platform != 'linux':
            raise RuntimeError('The reserved platform is Linux')
        exclusive(BASE / 'RUNTIME_OWNER.json', dict(owner_chat=OWNER,
                  session='doastra-can-r2-cpu-20261020', allocated_for='C0_CPU_ONLY',
                  platform=platform.platform(), python=sys.version, epoch=time.time()))
        for mode in ('normal', 'early_error'):
            unit = root / mode
            unit.mkdir()
            args = [sys.executable, '-B', str(Path(__file__).resolve()), '--child', mode, str(unit)]
            exclusive(unit / 'REQUEST.json', dict(args=args, cwd=str(BASE),
                      epoch=time.time(), stream_paths=['stdout.txt', 'stderr.txt']))
            before = time.monotonic()
            with (unit/'stdout.txt').open('xb') as out, (unit/'stderr.txt').open('xb') as err:
                p = subprocess.Popen(args, cwd=BASE, stdout=out, stderr=err, start_new_session=True)
                # /proc start ticks are stable and disambiguate PID reuse.
                identity = dict(pid=p.pid, proc_start_ticks=Path(f'/proc/{p.pid}/stat').read_text().split()[21])
                exclusive(unit/'PARENT_OBSERVED_CHILD.json', identity)
                try:
                    rc = p.wait(timeout=min(30, max(.001, 300-(time.monotonic()-start))))
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                    raise RuntimeError('C0 timeout; exact child stopped, no retry')
            result = dict(mode=mode, exit_code=rc, child=identity,
                          elapsed_seconds=time.monotonic()-before,
                          stdout_sha256=hashlib.sha256((unit/'stdout.txt').read_bytes()).hexdigest(),
                          stderr_sha256=hashlib.sha256((unit/'stderr.txt').read_bytes()).hexdigest(),
                          child_started=(unit/'CHILD_STARTED.json').is_file(),
                          work_committed=(unit/'WORK_COMMITTED.json').is_file())
            exclusive(unit/'RESULT.json', result)
            records.append(result)
        ok = (records[0]['exit_code'] == 0 and records[0]['work_committed']
              and records[1]['exit_code'] != 0 and not records[1]['work_committed']
              and all(r['child_started'] for r in records))
        final = dict(status='PASS_CAN_CPU_INGRESS_ONLY' if ok else 'FAIL_CPU_INGRESS',
                     conditions=records, elapsed_seconds=time.monotonic()-start,
                     old_wmi_root_cause='UNKNOWN', native_actual_calls=0,
                     native_imports=0, optimizer_updates=0, renders=0,
                     max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception as exc:
        final = dict(status='FAILED_C0_NO_RETRY', error_type=type(exc).__name__,
                     error=str(exc), traceback=traceback.format_exc(),
                     conditions=records, elapsed_seconds=time.monotonic()-start)
    exclusive(root/'FINAL_RESULT.json', final)
    print(json.dumps(final, indent=2), flush=True)
    if final['status'] != 'PASS_CAN_CPU_INGRESS_ONLY':
        raise RuntimeError('C0 did not qualify; no native continuation')


if __name__ == '__main__':
    main()
