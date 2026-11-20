"""Shared launch/seal admission; no model construction or scientific state edits."""
from pathlib import Path
import json
import subprocess
import time
from .storage import sha
from research.smolvla_repair_20261018 import core as c


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))


def verify_seal(plan):
    seal_path=Path(plan)/'SOURCE_FREEZE.json';seal=read(seal_path)
    drift={path:expected for path,expected in seal.items() if sha(path)!=expected}
    if not drift:return
    revision=read(Path(plan)/'MANUAL_CONTROL_REVISION.json')
    if not revision.get('pass') or revision['parent_seal_sha256']!=sha(seal_path) or revision['superseded_files_sha256']!=drift:
        raise RuntimeError('Unqualified source seal drift')
    for path,expected in revision['bound_files_sha256'].items():
        if sha(path)!=expected:raise RuntimeError('Manual-control source drift: '+path)


def verify_manual_state(state,resume,owner_alive=False):
    if owner_alive:raise RuntimeError('This run already has a live worker; open Monitor instead')
    expected='PAUSED' if resume else 'PREPARED'
    if state.get('status')!=expected:
        raise RuntimeError(f"Need clean {expected}; actual {state.get('status')}. Completed/failed runs cannot be restarted.")
    if state.get('pending') is not None or state.get('session_open'):
        raise RuntimeError('Pending work/session is not clean; inspect existing owner and log')


def _gpu_snapshot():
    """Return one unambiguous GPU sample, or a readable preflight error.

    Resource checks are also used on CPU-only development hosts.  A missing
    driver/CLI must be reported as a failed admission with evidence, rather
    than escaping as an opaque FileNotFoundError from the launcher.
    """
    try:
        output=subprocess.check_output(
            ['nvidia-smi','--query-gpu=memory.free,utilization.gpu',
             '--format=csv,noheader,nounits'], text=True, timeout=10)
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        return None, None, f'GPU probe unavailable ({type(exc).__name__}: {exc})'
    rows=[row.strip() for row in output.splitlines() if row.strip()]
    if len(rows)!=1:
        return None, None, f'GPU probe returned {len(rows)} devices; expected exactly one'
    fields=[field.strip() for field in rows[0].split(',')]
    if len(fields)!=2:
        return None, None, f'GPU probe output is malformed: {rows[0]!r}'
    try:
        return int(fields[0]), int(fields[1]), None
    except ValueError:
        return None, None, f'GPU probe output is non-numeric: {rows[0]!r}'


def inspect_resources(contract):
    import psutil
    disk=psutil.disk_usage(str(c.ROOT));memory=psutil.virtual_memory()
    gpu,util,gpu_error=_gpu_snapshot()
    required=contract['caps']['output_bytes']+contract['caps']['free_floor_bytes']
    errors=[]
    if disk.free<required:errors.append(f'Disk free {disk.free/2**30:.2f}GiB < reserved {required/2**30:.2f}GiB')
    if memory.available<contract['caps']['host_available_min_bytes']:
        errors.append(f'RAM available {memory.available/2**30:.2f}GiB < minimum {contract["caps"]["host_available_min_bytes"]/2**30:.2f}GiB; close unused apps')
    if gpu_error:
        errors.append(gpu_error)
    elif gpu<contract['caps']['VRAM_free_min_MiB']:
        errors.append(f'GPU free {gpu}MiB < {contract["caps"]["VRAM_free_min_MiB"]}MiB')
    lock=c.ROOT/'.runtime/campaign.lock'
    if lock.exists():
        token=read(lock)
        try:
            proc=psutil.Process(token['pid'])
            if abs(proc.create_time()-token['created'])<.01:errors.append(f'Another GPU/render campaign owns PID{proc.pid}: {token.get("run")}')
        except psutil.NoSuchProcess:pass
    for p in psutil.process_iter(['pid','name','cmdline']):
        if p.pid==psutil.Process().pid or 'python' not in (p.info['name'] or '').lower():continue
        args=p.info['cmdline'] or []
        if '-m' in args and args.index('-m')+1<len(args):
            module=args[args.index('-m')+1]
            if module.startswith('research.') and module not in ('research.smolvla_compact.ops',):
                errors.append(f'Active research process PID{p.pid}: {module}')
    return {'checked_unix':time.time(),'free_disk_bytes':disk.free,'required_disk_bytes':required,
            'available_ram_bytes':memory.available,'gpu_free_MiB':gpu,'gpu_util_percent':util,'errors':errors,'pass':not errors}
