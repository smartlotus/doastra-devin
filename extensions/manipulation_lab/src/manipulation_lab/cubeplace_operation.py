"""CubePlace adapter to the existing operator lock, process and log lifecycle."""
import os
import time
import uuid

from .storage import ROOT, inside, read_json, write_json, digest, file_hash
from .runtime import Blocked


def worker_environment():
    env = dict(os.environ)
    env.update(PYTHONPATH=str(ROOT / 'src'), PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               PYTHONUTF8='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               OMP_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    for key, relative in {'TEMP': 'tmp', 'TMP': 'tmp', 'TMPDIR': 'tmp',
                          'HF_HOME': 'hf', 'HF_HUB_CACHE': 'hf/hub', 'HF_DATASETS_CACHE': 'datasets',
                          'TORCH_HOME': 'torch', 'TORCH_EXTENSIONS_DIR': 'torch_extensions',
                          'XDG_CACHE_HOME': 'cache', 'MPLCONFIGDIR': 'matplotlib',
                          'CUDA_CACHE_PATH': 'cuda', 'NUMBA_CACHE_DIR': 'numba'}.items():
        path = ROOT / '.runtime' / relative
        probe = path
        while probe != ROOT:
            if probe.is_symlink() or (hasattr(probe, 'is_junction') and probe.is_junction()):
                raise Blocked('Refusing redirected CubePlace cache path')
            probe = probe.parent
        path = inside(path)
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    return env


def verify_request(operation):
    from .operator import fingerprint
    from .cubeplace_schedule import schedule
    operation = inside(operation)
    request = read_json(operation / 'request.json')
    if request['kind'] != 'cubeplace_memory' or request['source'] != fingerprint():
        raise Blocked('CubePlace operation source identity changed')
    if request['plan'] != schedule(request['plan']['stage']) or digest(request['plan']) != request['plan_hash']:
        raise Blocked('CubePlace registered schedule changed')
    return request


def verify_preparation():
    from .operator import fingerprint
    from .cubeplace_schedule import CONFIG_ROOT, schedule
    path = CONFIG_ROOT / 'PREPARATION_ACCEPTANCE.json'
    if not path.exists():
        raise Blocked('Missing preparation acceptance; GPU calibration and full integration remain unverified')
    ticket = read_json(path)
    if ticket.get('schema') != 'cubeplace-preparation-acceptance-v1' or ticket.get('status') != 'PASS':
        raise Blocked('Preparation acceptance is not PASS')
    if ticket.get('source_fingerprint_sha256') != digest(fingerprint()):
        raise Blocked('Preparation acceptance code identity changed')
    for stage in ('development', 'confirmation'):
        if ticket.get('schedule_sha256', {}).get(stage) != digest(schedule(stage)):
            raise Blocked('Preparation acceptance input/resource schedule changed')
    if schedule()['resource_policy'] is None:
        raise Blocked('Measured resource policy is still missing')
    from .cubeplace_resources import validate_policy
    validate_policy(CONFIG_ROOT / 'GPU_ADMISSION_POLICY.json')
    if not ticket.get('verification'):
        raise Blocked('Preparation acceptance lacks verification evidence')
    required = {'cpu_preparation_tests', 'physical_state', 'windows_lifecycle', 'gpu_resource_measurement', 'canonical_buttons'}
    if {r.get('scope') for r in ticket['verification']} != required:
        raise Blocked('Preparation acceptance does not cover all required capabilities')
    for row in ticket['verification']:
        if row.get('exit_code') != 0:
            raise Blocked('Preparation contains a failed verification')
        evidence = inside(row['evidence'])
        if file_hash(evidence) != row['sha256']:
            raise Blocked('Preparation verification evidence changed')
    return ticket


def launch(*, development_operation=None):
    from .operator import ACTIVE, CONTROL, fingerprint, _spawn
    from .cubeplace_schedule import schedule
    import psutil
    verify_preparation()
    if ACTIVE.exists() or (ROOT / '.runtime/worker.lock').exists():
        raise Blocked('Existing control/worker owner must release before launch')
    binding = None
    if development_operation is not None:
        from .cubeplace_confirmation import admission
        binding = admission(development_operation)
    plan = schedule('confirmation' if binding else 'development')
    if any((ROOT / u['run']).exists() for u in plan['units']):
        raise Blocked('Existing CubePlace outputs require exact-operation recovery')
    operation = CONTROL / 'operations' / (time.strftime('%Y%m%d_%H%M%S') + '_cubeplace_' + uuid.uuid4().hex[:8])
    operation.mkdir(parents=True)
    write_json(operation / 'request.json', {'kind': 'cubeplace_memory', 'plan': plan,
               'plan_hash': digest(plan), 'source': fingerprint(), 'requested_at': time.time(),
               'confirmation_binding': binding})
    token = {'operation': str(operation), 'pid': os.getpid(), 'created': psutil.Process().create_time(), 'role': 'dispatch'}
    write_json(ACTIVE, token)
    try:
        return _spawn(operation, python=ROOT / '.venv-train/Scripts/python.exe', env=worker_environment())
    except Exception:
        if ACTIVE.exists() and read_json(ACTIVE) == token:
            ACTIVE.unlink()
        raise


def worker(operation):
    from .operator import ACTIVE
    from .cubeplace_dispatch import dispatch
    import psutil
    operation = inside(operation)
    request = verify_request(operation)
    bound_profile = request['plan'].get('resource_policy')
    profile_path = inside(ROOT / bound_profile['path']) if bound_profile else None
    if bound_profile and file_hash(profile_path) != bound_profile['sha256']:
        raise Blocked('Frozen resource policy changed')
    if not ACTIVE.exists() or read_json(ACTIVE).get('operation') != str(operation):
        raise Blocked('Missing matching operation owner')
    token = {'operation': str(operation), 'pid': os.getpid(), 'created': psutil.Process().create_time(), 'role': 'coordinator'}
    claim = operation / 'coordinator.claim'
    write_json(claim, token)
    write_json(ACTIVE, token, replace=True)
    old_stop = os.environ.get('MANIPULATION_LAB_STOP')
    os.environ['MANIPULATION_LAB_STOP'] = str(operation / 'STOP')
    old_profile = os.environ.get('MANIPULATION_LAB_RESOURCE_PROFILE')
    if bound_profile:
        os.environ['MANIPULATION_LAB_RESOURCE_PROFILE'] = str(profile_path)
    else:
        os.environ.pop('MANIPULATION_LAB_RESOURCE_PROFILE', None)
    state_path = operation / 'state.json'
    state = {'status': 'STARTING', 'updated_at': time.time(), 'operation': str(operation)}
    write_json(state_path, state, replace=True)
    # Conservatively charge the entire active coordinator session, including loading and verification.
    # Paused time between sessions is excluded; a durable heartbeat survives process failure.
    import threading
    budget_path = operation / 'cubeplace_budget.json'
    prior_budget = read_json(budget_path) if budget_path.exists() else {'session_seconds': 0.}
    used_before = prior_budget['session_seconds']
    cap = verify_request(operation)['plan']['active_cap_seconds']
    started = time.monotonic()
    finished = threading.Event()
    meter_errors = []
    def meter():
        while True:
            used = used_before + time.monotonic() - started
            write_json(budget_path, {'session_seconds': used, 'cap_seconds': cap,
                       'updated_at': time.time(), 'basis': 'full active coordinator sessions; paused intervals excluded'}, replace=True)
            if used >= cap and not (operation / 'STOP').exists():
                try:
                    write_json(operation / 'STOP', {'reason': 'registered_stage_budget_exhausted', 'requested_at': time.time()})
                except FileExistsError:
                    pass
            if finished.wait(.5):
                used = used_before + time.monotonic() - started
                write_json(budget_path, {'session_seconds': used, 'cap_seconds': cap,
                           'updated_at': time.time(), 'basis': 'full active coordinator sessions; paused intervals excluded'}, replace=True)
                return
    def guarded_meter():
        try:
            meter()
        except Exception as exc:
            meter_errors.append(f'{type(exc).__name__}: {exc}')
            from .runtime import _signal_stop
            _signal_stop.set()  # All existing unit workers observe this cooperative stop request.
            try:
                if not (operation / 'STOP').exists():
                    write_json(operation / 'STOP', {'reason': 'stage_budget_meter_failed', 'error': meter_errors[-1]})
            except Exception:
                pass  # The in-process stop event remains effective even when storage is unavailable.
    budget_thread = threading.Thread(target=guarded_meter, daemon=True)
    budget_thread.start()
    try:
        result = dispatch(operation, resume=(operation / 'cubeplace_schedule.json').exists())
        if meter_errors:
            raise Blocked('Stage budget meter failed: ' + meter_errors[0])
        snapshot = read_json(operation / 'progress.json')
        state.update(status=snapshot['status'], result=result, updated_at=time.time())
        write_json(state_path, state, replace=True)
        return state
    except Exception as exc:
        state.update(status='FAILED', error=f'{type(exc).__name__}: {exc}', updated_at=time.time())
        write_json(state_path, state, replace=True)
        raise
    finally:
        finished.set()
        budget_thread.join()
        if meter_errors:
            state.update(status='FAILED', error='Stage budget meter failed: ' + meter_errors[0], updated_at=time.time())
            write_json(state_path, state, replace=True)
        if old_stop is None:
            os.environ.pop('MANIPULATION_LAB_STOP', None)
        else:
            os.environ['MANIPULATION_LAB_STOP'] = old_stop
        if old_profile is None:
            os.environ.pop('MANIPULATION_LAB_RESOURCE_PROFILE', None)
        else:
            os.environ['MANIPULATION_LAB_RESOURCE_PROFILE'] = old_profile
        if ACTIVE.exists() and read_json(ACTIVE) == token:
            ACTIVE.unlink()
        if claim.exists() and read_json(claim) == token:
            claim.unlink()
        if meter_errors:
            raise Blocked('Stage budget meter failed: ' + meter_errors[0])


def resume(operation):
    from .operator import ACTIVE, _spawn
    from .runtime import owner_alive, archive_dead_worker_lock
    import psutil
    operation = inside(operation)
    request = verify_request(operation)
    if (operation / 'cubeplace_budget.json').exists():
        budget = read_json(operation / 'cubeplace_budget.json')
        if budget['session_seconds'] >= request['plan']['active_cap_seconds']:
            raise Blocked('Registered full-session stage budget exhausted')
    for name in ('process.json', 'coordinator.claim'):
        path = operation / name
        if path.exists() and owner_alive(read_json(path)):
            raise Blocked('CubePlace coordinator still alive; wait for pause completion')
    if (operation / 'progress.json').exists():
        snapshot = read_json(operation / 'progress.json')
        if snapshot['status'] == 'COMPLETE':
            from .cubeplace_dispatch import verify_unit
            for unit in request['plan']['units']:
                verify_unit(unit)
            return {'operation': str(operation), 'status': 'COMPLETE', 'spawned': False}
        if snapshot['status'] == 'BUDGET_EXHAUSTED':
            raise Blocked('Registered stage budget exhausted; recovery cannot enlarge it')
    worker_lock = ROOT / '.runtime/worker.lock'
    if worker_lock.exists():
        token = read_json(worker_lock)
        allowed = {str((ROOT / u['run']).resolve()) for u in request['plan']['units']}
        if token.get('run') not in allowed or owner_alive(token):
            raise Blocked('Worker lock is live or belongs to another task')
        archive_dead_worker_lock(token['run'])
    if ACTIVE.exists():
        token = read_json(ACTIVE)
        if token.get('operation') != str(operation) or owner_alive(token):
            raise Blocked('Another/live operation owns the coordinator lock')
        ACTIVE.rename(operation / f'dead_active_{time.time_ns()}.json')
    claim = operation / 'coordinator.claim'
    if claim.exists():
        claim.rename(operation / f'dead_claim_{time.time_ns()}.json')
    preserve_interrupted_commits(operation, request['plan'])
    token = {'operation': str(operation), 'pid': os.getpid(), 'created': psutil.Process().create_time(), 'role': 'dispatch'}
    write_json(ACTIVE, token)
    if (operation / 'STOP').exists():
        (operation / 'STOP').unlink()
    try:
        return _spawn(operation, python=ROOT / '.venv-train/Scripts/python.exe', env=worker_environment())
    except Exception:
        if ACTIVE.exists() and read_json(ACTIVE) == token:
            ACTIVE.unlink()
        raise


def preserve_interrupted_commits(operation, plan):
    """Called only after live-owner checks; retain uncommitted directories for diagnosis."""
    operation = inside(operation)
    preserved = []
    for unit in plan['units']:
        run = inside(ROOT / unit['run'])
        for name in ('units', 'checkpoints', 'episodes'):
            parent = run / name
            if parent.is_symlink() or (hasattr(parent, 'is_junction') and parent.is_junction()):
                raise Blocked('Refusing redirected interrupted-commit directory')
            if not parent.exists():
                continue
            for pending in sorted(parent.glob('.pending*')):
                if pending.is_symlink() or (hasattr(pending, 'is_junction') and pending.is_junction()):
                    raise Blocked('Refusing redirected interrupted commit')
                if not pending.is_dir():
                    continue
                source = inside(pending)
                destination = inside(operation / 'interrupted_commits' / f"{unit['id']}_{name}_{time.time_ns()}_{pending.name}")
                if destination.exists():
                    raise Blocked('Interrupted-commit archive destination exists')
                destination.parent.mkdir(parents=True, exist_ok=True)
                source.rename(destination)
                preserved.append({'source': str(source), 'preserved_at': str(destination)})
    if preserved:
        write_json(operation / f'interrupted_commits_{time.time_ns()}.json', preserved)
    return preserved
