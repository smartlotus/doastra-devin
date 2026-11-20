"""Prepared standalone Status/refusal entry. No simulation/model imports."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time
import traceback


def start_ticks(pid):
    # comm is parenthesized and may contain spaces or parentheses.
    fields=Path('/proc/'+str(pid)+'/stat').read_text().rsplit(') ',1)[1].split()
    return int(fields[19])


def record(path, value):
    with path.open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def decide(request):
    # These are known closed identities, not a caller-supplied admission flag.
    closed = {'can_r2_c0_v1', 'branch3_runtime_compile_r1'}
    if request.get('task_id') in closed or request.get('task_state') in ('CLOSED','FAILED','UNKNOWN'):
        return 'REJECT_CLOSED_IDENTITY', 23
    if (request.get('task_id') != 'can_r2_file_status_v1'
            or request.get('operation') != 'Status' or request.get('task_state') != 'PREPARED_CPU_ONLY'):
        return 'REJECT_UNSUPPORTED_REQUEST', 24
    return 'CPU_STATUS_ONLY_NATIVE_NOT_ADMITTED', 0


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--request',required=True);ap.add_argument('--output',required=True)
    a=ap.parse_args();out=Path(a.output).resolve()
    # Restrict writes before creating an attempt. No existing directory is reused.
    out.relative_to(Path('/content/doastra_can_r2/file_entry_v1'))
    out.mkdir(parents=True)
    identity=dict(pid=os.getpid(),proc_start_ticks=start_ticks(os.getpid()),
                  epoch=time.time(),executable=sys.executable,source=str(Path(__file__).resolve()))
    record(out/'STARTED.json',identity)
    try:
        request_path=Path(a.request).resolve()
        request_path.relative_to(Path('/content/doastra_can_r2/file_entry_v1'))
        if request_path.stat().st_size>4096:raise RuntimeError('Request exceeds fixed input cap')
        raw=request_path.read_bytes();req=json.loads(raw)
        record(out/'REQUEST_READ.json',dict(path=str(request_path),sha256=hashlib.sha256(raw).hexdigest()))
        status,code=decide(req)
        print(status,flush=True)
        if code:print('CPU refusal before downstream work',file=sys.stderr,flush=True)
        record(out/'RESULT.json',dict(status=status,exit_code=code,identity=identity,
               native_imports=0,compiles=0,physics=0,renders=0,optimizer_updates=0,
               finished_epoch=time.time()))
    except BaseException as exc:
        record(out/'ERROR.json',dict(type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),identity=identity))
        raise
    raise SystemExit(code)


if __name__=='__main__':main()
