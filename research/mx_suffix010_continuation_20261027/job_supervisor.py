"""Fresh finite MX remaining18 job, using original owned-anchor and MX IO.

No defaults for scientific/runtime budgets or endpoint. Root freezes a complete
JSON spec and supplies its SHA. No resume or provider allocation is implemented.
"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time


def read(path):
    return json.loads(Path(path).read_bytes())


def helpers():
    from research.mx_suffix010_continuation_20261027.persistence import sha, write_once
    return sha, write_once


def reference(ref):
    sha, _ = helpers()
    p = Path(ref['path']).resolve()
    if sha(p) != ref['sha256']:
        raise ValueError('Frozen reference changed: ' + str(p))
    return p


def validate(path, digest):
    sha, _ = helpers()
    if sha(path) != digest:
        raise ValueError('Root-frozen complete spec required')
    cfg = read(path)
    if cfg['schema'] != 'mx.remaining18.supervisor001' or cfg['automatic_replay'] is not False:
        raise ValueError('Fresh remaining18 spec required')
    source = Path(cfg['source_root']).resolve()
    Path(__file__).resolve().relative_to(source)
    manifest_path = reference(cfg['source_manifest'])
    if manifest_path != source / 'MX_EXECUTION_PACKET.json':
        raise ValueError('Original source manifest path differs')
    for name, ref in read(manifest_path)['files'].items():
        p = (source / name).resolve()
        p.relative_to(source)
        if sha(p) != ref['sha256'] or p.stat().st_size != ref['bytes']:
            raise ValueError('Original source member changed: ' + name)
    for ref in cfg['runtime_sources']:
        reference(ref)
    must_bind = [Path(__file__).resolve(), Path(__file__).with_name('persistence.py').resolve()]
    must_bind += [(source / 'research/mx_kaggle_20261026/private_exchange001/launch010_suffix001' / name).resolve()
                  for name in ('runtime.py', 'accounting.py')]
    bound = {reference(ref) for ref in cfg['runtime_sources']}
    for member in bound: member.relative_to(source)
    if not set(must_bind) <= bound:
        raise ValueError('All successor runtime files must be pinned in root spec')
    for key in ('assessment', 'proposal', 'job', 'contract'):
        reference(cfg[key])
    a, p, job = (read(cfg[k]['path']) for k in ('assessment', 'proposal', 'job'))
    if len(a['completed_units']) != 6 or len(p['units']) != 18:
        raise ValueError('Exactly six retained and eighteen new cases required')
    from research.mx_kaggle_20261026.private_exchange001.launch010_suffix001.accounting import ledger_factory
    import inspect
    actual_accounting = Path(inspect.getfile(ledger_factory)).resolve()
    if actual_accounting != source / 'research/mx_kaggle_20261026/private_exchange001/launch010_suffix001/accounting.py':
        raise ValueError('Ambient suffix accounting dependency refused')
    ledger_factory(object, a, p)  # Validate scope/cost/caps without creating any ledger.
    if cfg['contract']['sha256'] != a['contract_sha256'] or job['contract_sha256'] != a['contract_sha256']:
        raise ValueError('Original scientific contract required')
    if job['endpoint'] != p['endpoint'] or not cfg['boot_id'] or not cfg['logical_base']:
        raise ValueError('New endpoint/boot/mailbox binding required')
    for key in ('wall_seconds', 'publication_seconds', 'stop_grace_seconds', 'close_grace_seconds'):
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Explicit finite root runtime bounds required')
    if cfg['wall_seconds'] <= cfg['publication_seconds'] + cfg['stop_grace_seconds'] + cfg['close_grace_seconds'] + 10:
        raise ValueError('Runtime cannot cover closeout and publication')
    science = cfg['wall_seconds'] - cfg['publication_seconds'] - cfg['close_grace_seconds'] - 10
    if p['wall_seconds'] > science or cfg['stop_grace_seconds'] < job['worst_case_safe_boundary_seconds']:
        raise ValueError('Suffix wall or safe-boundary grace incompatible')
    for key in ('min_free_bytes', 'checkpoint_reserve_bytes', 'max_output_bytes'):
        if type(job['storage'][key]) is not int or job['storage'][key] <= 0:
            raise ValueError('Explicit storage reserve required')
    for key in ('initial', 'checkpoint', 'episode', 'save'):
        if type(job['next_unit_validity_seconds'][key]) not in (int, float) or not 120 <= job['next_unit_validity_seconds'][key] <= 3500:
            raise ValueError('Measured boundary validity required')
    for key in ('exchange_timeout_seconds', 'save_reserve_seconds'):
        if type(job[key]) not in (int, float) or not math.isfinite(job[key]) or job[key] <= 0:
            raise ValueError('Finite access exchange and saving reserve required')
    from research.mx_kaggle_20261026.private_exchange001.mailbox import PARENT
    if job['namespace']['parent_id'] != PARENT or job['namespace']['line'] != 'mx01':
        raise ValueError('Original MX namespace required')
    if sha(job['transport_path']) != job['transport_sha256'] or job['transport_sha256'] != '442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1':
        raise ValueError('Original qualified transport required')
    if Path(job['run_root']).resolve() != Path(cfg['run_root']).resolve():
        raise ValueError('Single run root required')
    # Credentials/exchange and source may not be captured as public run files.
    run = Path(cfg['run_root']).resolve()
    for key in ('access_path', 'exchange_base'):
        try: Path(job[key]).resolve().relative_to(run)
        except ValueError: pass
        else: raise ValueError('Credentials/exchange must stay outside public run')
    for key in ('source_root', 'training', 'prefix_evidence', 'publication_root'):
        target = Path(cfg[key]).resolve()
        if target == run or run in target.parents or target in run.parents:
            raise ValueError('Run and source/publication/training paths must be disjoint')
    from research.mx_kaggle_20261026.private_exchange001.launch010_suffix001.runtime import verify_prefix
    if Path(inspect.getfile(verify_prefix)).resolve() != source / 'research/mx_kaggle_20261026/private_exchange001/launch010_suffix001/runtime.py':
        raise ValueError('Ambient suffix runtime dependency refused')
    verify_prefix(cfg['prefix_evidence'], a)
    finals = {arm: read(reference(cfg['training_finals'][arm])) for arm in ('C0', 'C1')}
    for arm, final in finals.items():
        if Path(cfg['training_finals'][arm]['path']).resolve() != Path(cfg['training']).resolve() / arm / 'FINAL.json':
            raise ValueError('Training final path differs')
        if final['step'] != 250 or sha(final['checkpoint']) != final['provider']['sha256']:
            raise ValueError('Exact trained final250 checkpoint required')
    if finals['C0']['theta0'] != finals['C1']['theta0']:
        raise ValueError('Different training initial states')
    # Consume original preparation receipts, environment identity, original
    # mounted inputs and STOP rules rather than inventing a new ready flag.
    from research.mx_kaggle_20261025 import scientific_entry
    command = scientific_entry.command(cfg['preparation'], cfg['environment_plan_sha256'],
                                       cfg['job']['path'], cfg['job']['sha256'])
    if Path(command['cwd']).resolve() != source:
        raise ValueError('Prepared package differs from original source root')
    return cfg, a, p, job


def transport(cfg, job, private):
    spec = importlib.util.spec_from_file_location('mx_original_drive_transport', job['transport_path'])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    auth = module.ShortAuth(job['access_path'])
    store = module.Store(module.DriveAPI(auth), private=private)
    store.bind_namespace(job['namespace'], 'mx01')
    from research.mx_kaggle_20261026.private_exchange001.binding import MailboxBoundaryAccess
    from research.mx_kaggle_20261026.private_exchange001.mailbox import MXDriveContents
    access = MailboxBoundaryAccess(job, Path(cfg['run_root']), auth, store,
        mailbox=MXDriveContents(store, cfg['logical_base'], cfg['boot_id']))
    return store, access


def storage_guard(run, limits):
    def storage(reserve=0):
        if type(reserve) is not int or reserve < 0:
            raise ValueError('Nonnegative byte reservation required')
        used = sum(p.stat().st_size for p in Path(run).rglob('*') if p.is_file())
        reserve += limits['checkpoint_reserve_bytes']
        if used + reserve > limits['max_output_bytes'] or shutil.disk_usage(run).free < limits['min_free_bytes'] + reserve:
            raise RuntimeError('Insufficient complete-generation storage reserve')
    return storage


def worker(config, digest):
    cfg, a, p, job = validate(config, digest)
    from research.mx_kaggle_20261025 import scientific_entry, environment, mounted_inputs
    _, package, python, _ = scientific_entry.binding(cfg['preparation'], cfg['environment_plan_sha256'],
                                                     cfg['job']['path'], cfg['job']['sha256'])
    environment.require_runtime()
    if Path(os.path.abspath(sys.executable)) != python or Path(sys.prefix).resolve() != python.parent.parent:
        raise ValueError('Original prepared locked venv required')
    if any(os.environ.get(k) != v for k, v in environment.CHILD_ENV.items()):
        raise ValueError('Original child environment overrides required')
    mounted_inputs.bind(package, cfg['environment_plan_sha256'])
    from research.mx_kaggle_20261025.bounded import identity
    owner = read(Path(cfg['run_root']) / 'control/SUPERVISOR_OWNER.json')
    if identity(owner['identity']['pid']) != owner['identity'] or owner['config_sha256'] != digest:
        raise ValueError('Live owning supervisor identity required')
    if owner['linux_boot_id'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip():
        raise ValueError('Supervisor boot identity differs')
    owner_path = Path(cfg['run_root']) / 'control/OWNER.json'
    wait_until = time.monotonic() + 5
    while not owner_path.exists() and time.monotonic() < wait_until:
        time.sleep(.01)
    anchor = read(owner_path)
    if identity(os.getppid()) != anchor:
        raise ValueError('Exact retained anchor parent required')
    from mx_io_common import bounded
    remaining = owner['science_deadline'] - time.monotonic()
    if remaining <= 0: raise TimeoutError('Science deadline exhausted')
    _, write = helpers()
    run = Path(cfg['run_root'])
    with bounded(remaining):
        store, access = transport(cfg, job, Path(job['access_path']).parent / 'suffix_worker_publication')
        storage = storage_guard(run, job['storage'])
        from research.mx_suffix010_continuation_20261027.persistence import execute
        sha, _ = helpers()
        def publish(path, label):
            storage()
            return store.put(path, 'mx01', 'MX-SUFFIX-' + cfg['boot_id'] + '-' + label, sha(path), Path(path).stat().st_size)
        # Renewable access is established before model construction; original
        # native.run handles STOP before each remaining case and after save.
        access.boundary('initial', 'SUFFIX-INIT')
        result = execute(cfg['source_root'], a, p, cfg['source_root'], cfg['contract']['path'],
            run / 'evaluation', cfg['training'], publish, storage, boundary=access.boundary)
        write(run / 'WORKER_RETURN.json', {'result': result})
    return result


def owned_run(argv, control, *, cwd, env, stop, science_seconds, stop_grace, close_grace, relay=None):
    """Retain original subreaper anchor, cooperate at STOP, then exact closeout."""
    if sys.platform != 'linux': raise RuntimeError('Linux process identity required')
    for value in (science_seconds, stop_grace, close_grace):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Finite positive process bounds required')
    if science_seconds <= stop_grace:
        raise ValueError('No active science window remains')
    from research.mx_kaggle_20261025 import bounded as owned
    _, write = helpers()
    control, stop = Path(control), Path(stop)
    if stop.exists(): raise RuntimeError('STOP before child dispatch')
    control.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    write(control / 'COMMAND.json', {'argv': argv, 'cwd': str(cwd),
        'anchor_deadline': started + science_seconds + close_grace + 10})
    child = None
    owner = None
    forced = False
    stop_seen = False
    timed_out = False
    orphaned = False
    failure = None
    close_error = None
    group_closed = False
    with (control / 'CHILD.log').open('xb') as log:
        child = subprocess.Popen([sys.executable, '-B', str(Path(owned.__file__).resolve()), '--anchor', str(control)],
            cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            owner = owned.identity(child.pid)
            if owner is None: raise RuntimeError('Anchor identity unavailable')
            write(control / 'OWNER.json', owner)
            stop_deadline = None
            while not (control / 'EXECUTED.json').exists():
                if relay is not None: relay(control / 'CHILD.log')
                if child.poll() is not None: raise RuntimeError('Anchor exited before worker receipt')
                now = time.monotonic()
                timed_out = now >= started + science_seconds - stop_grace
                if stop.exists() or timed_out:
                    stop_seen = True
                    if not stop.exists():
                        try:
                            with stop.open('x', encoding='utf8') as stream:
                                stream.write('Finite MX suffix science window reached\n')
                        except FileExistsError: pass
                    if stop_deadline is None: stop_deadline = min(now + stop_grace, started + science_seconds)
                    if now >= stop_deadline: break
                time.sleep(.05)
        except BaseException as exc:
            failure = type(exc).__name__
        finally:
            try:
                if owner is None and child.poll() is None:
                    # Popen still retains this unreaped live child: its PID cannot
                    # have been reused. Obtain fresh /proc identity independently
                    # of the failed first identity helper; never infer start ticks.
                    current = owned.process(child.pid)
                    if current and current['group'] == child.pid and current['session'] == child.pid:
                        owner = {k: current[k] for k in ('pid', 'group', 'session', 'start_ticks')}
                        write(control / 'OWNER_FALLBACK.json', owner)
                        if not (control / 'OWNER.json').exists(): write(control / 'OWNER.json', owner)
                if owner is None:
                    raise RuntimeError('UNKNOWN_ANCHOR_IDENTITY_NO_SIGNAL_NO_SNAPSHOT')
                if not (control / 'OWNER.json').exists(): write(control / 'OWNER.json', owner)
                orphaned = (control / 'EXECUTED.json').exists() and any(pid != child.pid for pid in owned.members(child.pid))
                forced = owned.close_group(child, owner, control, close_grace)
                live = owned.members(child.pid)
                if live: raise RuntimeError('Owned descendants still live')
                log.flush(); os.fsync(log.fileno())
                write(control / 'GROUP_CLOSED.json', {'owner': owner, 'forced': forced,
                    'anchor_returncode': child.returncode, 'live_group_members': live})
                group_closed = True
            except BaseException as exc:
                close_error = type(exc).__name__
                write(control / 'CLOSEOUT_UNKNOWN.json', {'error_type': close_error,
                    'owner': owner, 'pid': child.pid, 'snapshot_allowed': False})
    if relay is not None:
        try: relay(control / 'CHILD.log')
        except BaseException as exc: failure = failure or type(exc).__name__
    executed = read(control / 'EXECUTED.json') if (control / 'EXECUTED.json').exists() else None
    result = {'executed': executed, 'group_closed': group_closed,
              'error_type': failure, 'closeout_error_type': close_error,
              'forced': forced, 'stopped': stop_seen or stop.exists(), 'timed_out': timed_out,
              'orphaned_descendants': orphaned,
              'elapsed_seconds': time.monotonic() - started, 'automatic_replay': False}
    write(control / 'EXIT.json', result)
    return result


def terminal_archive(run, target, min_free):
    from research.mx_kaggle_20261026.private_exchange001.runtime import archive_run
    sha, _ = helpers()
    inventory = {p.relative_to(run).as_posix(): sha(p) for p in Path(run).rglob('*')
                 if p.is_file() and 'private' not in p.relative_to(run).parts}
    result = archive_run(run, target, min_free)
    with tarfile.open(target) as saved:
        if set(saved.getnames()) != {'run/' + name for name in inventory}:
            raise ValueError('Terminal archive member mismatch')
        import hashlib
        for name, digest in inventory.items():
            stream = saved.extractfile('run/' + name)
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b''): h.update(block)
            if h.hexdigest() != digest or sha(Path(run) / name) != digest:
                raise ValueError('Terminal evidence changed during archive')
    return result


def publish_terminal(cfg, job, archive, out):
    store, access = transport(cfg, job, Path(job['access_path']).parent / 'suffix_terminal_publication')
    class Boundary:
        inflight = False
        sequence = 0
        def ensure(self):
            if self.inflight: raise ValueError('Renewal during publication forbidden')
            self.sequence += 1
            access.boundary('save', 'SUFFIX-FINAL-' + str(self.sequence), save_only=True)
    from research.act_time_mix_20261021.formal_v1.output_transport import publish
    return publish(archive, out / 'parts', store, Boundary(), 'MX-SUFFIX-' + cfg['boot_id'] + '-FINAL')


def finalize_closed(cfg, job, deadline, final):
    """Execution failure never bypasses persistence of a proven closed run."""
    run, out = Path(cfg['run_root']), Path(cfg['publication_root'])
    control = run / 'control'
    _, write = helpers()
    try:
        if (control / 'CLOSEOUT_UNKNOWN.json').exists():
            raise RuntimeError('Explicit unknown closeout forbids snapshot')
        closed = read(control / 'GROUP_CLOSED.json')
        from research.mx_kaggle_20261025.bounded import members
        if (closed['owner'] != read(control / 'OWNER.json') or closed['live_group_members'] != []
                or members(closed['owner']['pid'])):
            raise RuntimeError('Closure receipt or actual membership differs')
    except BaseException as exc:
        final.update(status='UNKNOWN_CLOSURE_NO_SNAPSHOT', closeout_error_type=type(exc).__name__)
        return final
    try:
        write(run / 'EXECUTION_DISPOSITION.json', {'execution_status': final['execution_status'],
            'error_type': final.get('error_type'), 'child_exit': final.get('child_exit'),
            'group_closed': True})
        remaining = deadline - time.monotonic()
        if remaining <= 0: raise TimeoutError('No publication window remains')
        from mx_io_common import bounded
        with bounded(remaining):
            archive = out / 'FULL_RUN.tar'
            final['archive'] = terminal_archive(run, archive, job['storage']['min_free_bytes'])
            final['provider'] = publish_terminal(cfg, job, archive, out)
            prefix = 'FAILED_' if final['execution_status'] != 'COMPLETED' else ''
            final.update(status=prefix + 'CLOSED_ARCHIVE_PERSISTED_REQUIRES_ROOT_ACCEPTANCE',
                         terminal_provider_commit=True)
    except BaseException as exc:
        final['publication_error_type'] = type(exc).__name__
    return final


def supervise(config, digest):
    cfg, a, p, job = validate(config, digest)
    if sys.platform != 'linux': raise RuntimeError('Linux supervisor required')
    from research.mx_kaggle_20261025.bounded import identity
    from research.mx_kaggle_20261026.private_exchange001.runtime import relay_log
    sha, write = helpers()
    run, out = Path(cfg['run_root']), Path(cfg['publication_root'])
    run.mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + cfg['wall_seconds']
    control = run / 'control'; control.mkdir()
    science_seconds = cfg['wall_seconds'] - cfg['publication_seconds'] - cfg['close_grace_seconds'] - 10
    write(control / 'SUPERVISOR_OWNER.json', {'identity': identity(os.getpid()), 'config_sha256': digest,
                                           'linux_boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                                           'science_deadline': time.monotonic() + science_seconds})
    evaluation = run / 'evaluation'; evaluation.mkdir()
    for unit in a['completed_units']:
        for suffix in ('.npz', '.RESULT.json'):
            shutil.copyfile(Path(cfg['prefix_evidence']) / (unit + suffix), evaluation / (unit + suffix))
    write(run / 'IDENTITY.json', {'endpoint': p['endpoint'], 'contract_sha256': a['contract_sha256']})
    for key in ('assessment', 'proposal', 'job'):
        # job may contain access paths but no credential values. Actual secrets
        # are outside run and must never be added to the public archive.
        shutil.copyfile(cfg[key]['path'], run / (key.upper() + '.json'))
    shutil.copyfile(config, run / 'ROOT_SPEC.json')
    cursor, seen = 0, set()
    def relay(path):
        nonlocal cursor
        cursor = relay_log(path, cursor, seen)
    from research.mx_kaggle_20261025 import scientific_entry
    prepared = scientific_entry.command(cfg['preparation'], cfg['environment_plan_sha256'],
                                        cfg['job']['path'], cfg['job']['sha256'])
    env = dict(prepared['env'], PYTHONDONTWRITEBYTECODE='1')
    argv = [prepared['argv'][0], '-B', str(Path(__file__).resolve()), 'worker', '--config', str(Path(config).resolve()), '--sha256', digest]
    final = {'status': 'INCOMPLETE', 'terminal_provider_commit': False,
             'provider_release_verified': False, 'original009_raw_ledger_restored': False,
             'execution_status': 'FAILED_OR_INCOMPLETE'}
    try:
        closure = owned_run(argv, control, cwd=cfg['source_root'], env=env, stop=run / 'STOP',
            science_seconds=science_seconds, stop_grace=cfg['stop_grace_seconds'],
            close_grace=cfg['close_grace_seconds'], relay=relay)
        final['child_exit'] = closure
        if closure['error_type']: final['error_type'] = closure['error_type']
        if (closure['group_closed'] and not any(closure[k] for k in
                ('error_type', 'closeout_error_type', 'forced', 'stopped', 'timed_out', 'orphaned_descendants'))
                and closure['executed'] and closure['executed']['returncode'] == 0):
            final['execution_status'] = 'COMPLETED'
    except BaseException as exc:
        final['error_type'] = type(exc).__name__
    finally:
        # Even an exception raised after close_group must reach this path.
        finalize_closed(cfg, job, deadline, final)
    write(out / 'RESULT.json', final)
    print(json.dumps({'mx_terminal_status': final['status'], 'terminal_provider_commit': final['terminal_provider_commit']}), flush=True)
    return final


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['validate', 'worker', 'supervise'])
    parser.add_argument('--config', required=True)
    parser.add_argument('--sha256', required=True)
    args = parser.parse_args()
    if args.command == 'validate': validate(args.config, args.sha256)
    elif args.command == 'worker': worker(args.config, args.sha256)
    else:
        result = supervise(args.config, args.sha256)
        raise SystemExit(0 if result['terminal_provider_commit'] and result['execution_status'] == 'COMPLETED' else 2)
