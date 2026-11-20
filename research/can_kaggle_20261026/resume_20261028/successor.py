"""Explicit new reset diagnostic identity; pure packaging and root-owned dispatch.

No old R4 launcher is imported or called. Runtime control, admission, persistence
and resource release remain supplied by Root's existing controller.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

from research.can_kaggle_20261026.resume_20261028.prepare import (
    ROOT, REPORT, PACKET, PACKET_SHA, bound, read, sha)

JOB = 'CAN_RESET_SUCCESSOR_20261028_001'
STATUS = 'FROZEN_CAN_RESET_SUCCESSOR_20261028_001'
PREFIX = 'research/can_kaggle_20261026/resume_20261028'
OLD_CORE = 'extensions/can_r2/min_path_core_v4.py'
CORE = PREFIX + '/native_core.py'
WORKER = PREFIX + '/worker.py'
OLD_LAUNCHERS = {'extensions/can_r2/min_path_worker_v4.py',
                 'extensions/can_r2/min_path_supervisor_v4.py',
                 'extensions/can_r2/min_path_restore_v4.py', OLD_CORE}
RUNTIME_KEYS = {'status', 'job', 'owner', 'owner_chat', 'created_epoch', 'authority',
    'runtime_revision', 'source_files', 'runtime_sources', 'local_sources',
    'candidate_sha256', 'resource_grant_sha256', 'activation_mechanism',
    'sdk_response_capture_policy', 'transport_revision', 'successor_binding',
    'endpoint', 'allocation_epoch', 'actual_expiry_epoch', 'observed_boundaries',
    'provider_lease_status', 'stop_new_native_epoch', 'restore_deadline_epoch',
    'sync_deadline_epoch', 'release_trigger_epoch', 'hard_deadline_epoch',
    'hard_deadline_kind', 'buffer_role'}


def validate(parent, contract):
    if contract.get('job') != JOB or contract.get('status') != STATUS:
        raise ValueError('New successor identity required; old R4 is closed')
    changed = {k for k in set(parent) | set(contract) if parent.get(k) != contract.get(k)}
    if changed - RUNTIME_KEYS:
        raise ValueError('Scientific semantics changed: ' + repr(sorted(changed - RUNTIME_KEYS)))
    binding = contract['successor_binding']
    if binding['parent_sha256'] != '913c8494d02fedf84d3cf5d4f3e942fcb697cd56e4ca1bd1570bae1f7365df3d' or binding['reopens_parent'] is not False:
        raise ValueError('Original closure must remain intact')
    if binding['attempt_limit'] != 1 or binding['native_seconds_cap'] != 605:
        raise ValueError('Finite successor bounds changed')
    if any(p in contract['source_files'] for p in OLD_LAUNCHERS):
        raise ValueError('Old launcher/core not executable in successor source set')
    return True


def build(destination):
    """Emit small standalone source/input packet; no environment copying."""
    destination = Path(destination).resolve()
    if not destination.is_relative_to(REPORT.resolve()) or destination == REPORT.resolve():
        raise ValueError('Assigned fresh report child only')
    if destination.exists():
        raise FileExistsError('Existing successor preparation is immutable')
    packet = read(bound(PACKET, PACKET_SHA))
    parent = read(bound(packet['parent_frozen_contract']['path'], packet['parent_frozen_contract']['sha256']))
    sources = {}
    for rel, digest in packet['source_files'].items():
        raw = bound(rel, digest).read_bytes()
        if rel not in OLD_LAUNCHERS:
            sources[rel] = raw
    original = bound(OLD_CORE, packet['source_files'][OLD_CORE]).read_text()
    old_gate = "    if c['status']!='FROZEN_CAN_MIN_PATH_DIAG_R4' or c['job']!='CAN_MIN_PATH_DIAG_R4' or c['controls']!=1 or c['teacher_controls'] or c['free_replay_controls']:raise ValueError('Only prerequisite C is admitted')"
    if original.count(old_gate) != 1:
        raise ValueError('Original core gate changed')
    new_gate = "    from research.can_kaggle_20261026.resume_20261028.successor import validate\n    validate(json.loads((base/'PARENT_REFERENCE.json').read_text()),c)"
    sources[CORE] = original.replace(old_gate, new_gate).encode()
    for name in ('successor.py', 'worker.py', 'prepare.py'):
        sources[PREFIX + '/' + name] = (ROOT / PREFIX / name).read_bytes()
    c = copy.deepcopy(parent)
    c.update(status=STATUS, job=JOB, owner='ROOT_SINGLE_WRITER', owner_chat='ROOT_SINGLE_WRITER',
        authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; explicit Root successor assignment 2026-10-28',
        runtime_revision='ISOLATED_RESET_SUCCESSOR_PREPARED_NOT_DISPATCHED',
        source_files={k: hashlib.sha256(v).hexdigest() for k, v in sources.items()},
        runtime_sources={}, local_sources={}, candidate_sha256=None, resource_grant_sha256=None,
        activation_mechanism='Root admission callback + fresh successor directory + original controller owned child',
        successor_binding=dict(parent_sha256=packet['parent_frozen_contract']['sha256'],
            reopens_parent=False, attempt_limit=1, native_seconds_cap=605,
            source_derivation='Original core bytes except explicit whole-contract validator; no in-memory patch',
            native_executed=False))
    validate(parent, c)
    destination.mkdir(parents=True)
    for rel, raw in sources.items():
        p = destination / 'source' / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
    for name, value in [('PARENT_REFERENCE.json', parent), ('CONTRACT_CANDIDATE.json', c)]:
        (destination / name).write_text(json.dumps(value, indent=2) + '\n')
    # Preserve exact parent bytes, rather than reserialization, for validation.
    (destination / 'PARENT_REFERENCE.json').write_bytes((ROOT / packet['parent_frozen_contract']['path']).read_bytes())
    for name, row in packet['public_auxiliary'].items():
        (destination / name).write_bytes(bound(row['path'], row['sha256']).read_bytes())
    prepared = REPORT / 'prepared001/inputs'
    for name, row in packet['input_refs']['exact_input_files'].items():
        if sha(prepared / name) != row['sha256']:
            raise ValueError('Prepared input differs')
        p = destination / 'inputs' / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((prepared / name).read_bytes())
    return dict(status='SUCCESSOR_SOURCE_PREPARED_NOT_LAUNCH_READY', job=JOB,
                files=len(sources), candidate_sha256=sha(destination/'CONTRACT_CANDIDATE.json'))


def recheck_after_admission(base, contract_sha, deadline):
    """Admission may perform I/O; preserve the original window and STOP."""
    base = Path(base)
    if sha(base/'NATIVE_CONTRACT.json') != contract_sha:
        raise ValueError('Contract changed during admission')
    for name in ('DISPATCH_RESERVED.json', 'OWNER_EXIT.json', 'STOP', 'run', 'native_OWNER.json'):
        if (base/name).exists():
            raise ValueError('Stopped, closed or used during admission')
    if not math.isfinite(deadline) or time.time() >= deadline:
        raise TimeoutError('Admission exhausted native window')


def dispatch(base, python, *, admit, run_owned):
    """Root-only integration API. Callbacks must be real existing controllers.

    admit receives all immutable bindings and must verify actual endpoint,
    restored runtime, fresh storage probe, STOP delivery, persistence and release.
    run_owned must enforce deadline/STOP, own PID/start-time, collect child exit
    and finalize original raw evidence. This module never invents those receipts.
    """
    base = Path(base).resolve()
    if base.name != 'can_reset_successor_20261028_001' or base.parent != Path('/kaggle/working'):
        raise ValueError('Explicit fresh successor VM path required')
    for name in ('DISPATCH_RESERVED.json', 'OWNER_EXIT.json', 'STOP', 'run', 'native_OWNER.json'):
        if (base / name).exists():
            raise ValueError('Used, stopped or closed successor; no replay')
    c = read(base / 'NATIVE_CONTRACT.json')
    if sha(base / 'PARENT_REFERENCE.json') != c['successor_binding']['parent_sha256']:
        raise ValueError('Parent reference bytes differ')
    validate(read(base / 'PARENT_REFERENCE.json'), c)
    for rel, digest in c['source_files'].items():
        if sha(base / 'source' / rel) != digest:
            raise ValueError('Source drift')
    now = time.time()
    deadlines = [c.get(k) for k in ('stop_new_native_epoch', 'sync_deadline_epoch', 'release_trigger_epoch', 'hard_deadline_epoch')]
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in deadlines) or not now < deadlines[0] <= deadlines[1] <= deadlines[2] < deadlines[3]:
        raise ValueError('Actual finite runtime boundaries required')
    if not c.get('resource_grant_sha256') or c.get('resource_grant_sha256') == read(base/'PARENT_REFERENCE.json')['resource_grant_sha256']:
        raise ValueError('New actual resource grant required')
    for name in ('ENVIRONMENT_RESTORED.json', 'STORAGE_PROBE.json'):
        if not (base / name).is_file():
            raise ValueError('Actual same-VM receipt missing: ' + name)
    contract_sha = sha(base/'NATIVE_CONTRACT.json')
    if admit(base=base, contract=c, contract_sha256=contract_sha) is not True:
        raise ValueError('Root controller has not admitted this successor')
    deadline = min(deadlines[0], now + 605)
    recheck_after_admission(base, contract_sha, deadline)
    with (base/'DISPATCH_RESERVED.json').open('x') as f:
        json.dump(dict(job=JOB, contract_sha256=contract_sha, deadline_epoch=deadline, replay=False), f)
        f.flush(); os.fsync(f.fileno())
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               PYTHONPATH=str(base/'source'), CAN_NATIVE_CONTRACT_SHA256=contract_sha,
               PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa',
               PYTHONHASHSEED=str(c['engineering_seed'] % (2**32)))
    return run_owned(argv=[str(python), '-B', str(base/'source'/WORKER), str(base)],
                     base=base, env=env, deadline_epoch=deadline,
                     no_progress_seconds=605, collect_and_finalize=True)


if __name__ == '__main__':
    print(json.dumps(build(REPORT/'successor001'), indent=2))
