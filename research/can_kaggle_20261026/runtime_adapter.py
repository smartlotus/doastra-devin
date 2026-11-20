"""Can-specific Kaggle runtime wiring; public owner retains admission/release.

No credentials are loaded here. PublicDrive in the unchanged supervisor consumes
the existing private CAN_ACCESS_TOKEN_FILE. No provider client is constructed.
run_admitted requires the public owner's actual admission callback; this module
does not infer permission from historical zero native calls or a package PASS.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from prepare import ROOT, BASE, PACKET, inspect, read, safe, sha

SUPERVISOR = 'extensions/can_r2/min_path_supervisor_v4.py'
RETIREMENT = BASE + 'can_min_path_diag_v4/ROUTE_RETIREMENT.json'
OLD_CLOSE = BASE + 'can_windows_r4_host_20261022/OWNER_ATTEMPT001_CLOSEOUT.json'
OLD_CONTROLLER = BASE + 'can_windows_r4_host_20261022/attempt_can_windows_r4_001/CONTROLLER_FINAL.json'


def module(path):
    spec = importlib.util.spec_from_file_location('can_shared_' + Path(path).stem, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def history(root=ROOT):
    retired, closed, controller = (read(Path(root) / p) for p in (RETIREMENT, OLD_CLOSE, OLD_CONTROLLER))
    if retired['no_more_native'] is not True or closed['no_replay_or_new_attempt'] is not True:
        raise ValueError('Historical closure changed; root must reconcile original evidence')
    if closed['release'] != controller['release'] or closed['release']['status'] != 'RELEASE_CONFIRMED':
        raise ValueError('Exact closed native endpoint differs')
    return dict(old_routes_runnable=False, old_tickets=[retired['old_ticket'], closed['ticket']],
                owner_inferred_native_calls=closed['Can_native_calls'],
                owner_inference_basis='No source upload or scientific dispatch in frozen call order',
                original_generic_counter=controller['actual_optimizer_updates'],
                original_unknown=closed['kernel_start_or_private_directory_completion'],
                consumed_lease_seconds=closed['allocation_to_official_absence_seconds'],
                training_qualification_remaining_updates=0,
                input_sha256={p: sha(Path(root) / p) for p in (RETIREMENT, OLD_CLOSE, OLD_CONTROLLER)})


def probe_python(executable):
    """Actual stdlib-only probe; does not import torch, mujoco or robosuite."""
    code = ('import json,platform,sys;print(json.dumps(dict(system=platform.system(),'
            'python=list(sys.version_info[:3]),machine=platform.machine(),'
            'libc=list(platform.libc_ver()),executable=sys.executable)))')
    result = subprocess.run([str(executable), '-B', '-c', code], capture_output=True,
                            text=True, check=True, timeout=20)
    return json.loads(result.stdout)


def environment_errors(probe):
    expected = dict(system='Linux', python=[3, 13, 16], machine='x86_64', libc=['glibc', '2.39'])
    return [key + ': expected ' + repr(value) + ', observed ' + repr(probe.get(key))
            for key, value in expected.items() if probe.get(key) != value]


def allowed_destination(destination):
    target = Path(destination).absolute()
    if target.is_symlink():
        raise ValueError('Runtime destination cannot be a symlink')
    resolved = target.resolve()
    roots = [(ROOT / 'reports/can_kaggle_20261026').resolve()]
    if sys.platform == 'linux':
        roots.append(Path('/kaggle/working').resolve())
    if not any(resolved != r and resolved.is_relative_to(r) for r in roots):
        raise ValueError('Only dedicated Can development or Kaggle working child allowed')
    return resolved


def runtime_contract(parent, packet, bound):
    """Permit only the original packet's declared runtime metadata changes."""
    permitted = set(packet['mutable_host_metadata_keys']) | set(packet['runtime_binding']['late_bound_fields'])
    if not set(parent) <= set(bound) or not (set(bound) - set(parent)) <= permitted:
        raise ValueError('Runtime contract keys differ')
    changed = {k for k in parent if parent[k] != bound[k]}
    if not changed <= permitted:
        raise ValueError('Science or undeclared runtime keys changed: ' + repr(sorted(changed - permitted)))
    if bound['status'] != 'FROZEN_CAN_MIN_PATH_DIAG_R4' or bound['job'] != 'CAN_MIN_PATH_DIAG_R4':
        raise ValueError('Original native scientific identity required')
    if bound.get('runtime_revision') in (None, parent.get('runtime_revision'), 'CAN-WIN-DIAG-R4-HOST'):
        raise ValueError('Explicit new Kaggle runtime revision required; old route closed')
    if bound['resource_grant_sha256'] == parent['resource_grant_sha256']:
        raise ValueError('Old consumed public grant cannot be reused')
    return bound


def materialize(destination, bound, root=ROOT):
    """Prepare only; original sources unchanged; no install/model/native calls."""
    packet, _, _ = inspect(root)
    parent = read(Path(root) / packet['parent_frozen_contract']['path'])
    runtime_contract(parent, packet, bound)
    destination = allowed_destination(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for rel, digest in packet['source_files'].items():
        raw = safe(root, rel).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Source changed before materialization')
        target = safe(destination / 'source', rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream: stream.write(raw)
    for name, item in packet['public_auxiliary'].items():
        raw = safe(root, item['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise ValueError('Auxiliary changed')
        with safe(destination, name).open('xb') as stream: stream.write(raw)
    with (destination / 'NATIVE_CONTRACT.json').open('x') as stream:
        json.dump(bound, stream, indent=2)
    # Reuse the original source packer; its required archive is persisted by
    # the unchanged supervisor before restore/native work.
    packer_path = Path(root) / packet['exact_existing_packer']['path']
    if sha(packer_path) != packet['exact_existing_packer']['sha256']:
        raise ValueError('Original packer changed')
    module(packer_path).build_archive(bound, (destination / 'NATIVE_CONTRACT.json').read_bytes(),
                                    destination / 'SOURCE_PACKAGE.tar.gz')
    return destination


def invocation(base, executable, access_path):
    """Relocate base argument; do not rewrite /content strings in frozen assets."""
    base = allowed_destination(base)
    c = read(base / 'NATIVE_CONTRACT.json')
    for rel, digest in c['source_files'].items():
        if sha(safe(base / 'source', rel)) != digest:
            raise ValueError('Staged source differs')
    access = Path(access_path).resolve()
    if access.is_relative_to(base):
        raise ValueError('Private short access must remain outside run/output tree')
    argv = [str(executable), '-B', str(base / 'source' / SUPERVISOR), str(base)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               PYTHONPATH=str(base / 'source'), CAN_ACCESS_TOKEN_FILE=str(access),
               CAN_NATIVE_CONTRACT_SHA256=sha(base / 'NATIVE_CONTRACT.json'))
    return argv, env


def request_stop(base, expected_contract_sha):
    base = allowed_destination(base)
    if sha(base / 'NATIVE_CONTRACT.json') != expected_contract_sha:
        raise ValueError('STOP target contract differs')
    if (base / 'OWNER_EXIT.json').exists():
        return dict(status='ALREADY_CLOSED_NO_MUTATION')
    try:
        with (base / 'STOP').open('x') as f: f.write('Can scoped safe-boundary STOP\n')
    except FileExistsError:
        pass
    return dict(status='STOP_REQUESTED_NOT_YET_CONFIRMED', kill_sent=False)


def consume_exit(base, returncode):
    base = Path(base)
    owner = read(base / 'OWNER_EXIT.json') if (base / 'OWNER_EXIT.json').exists() else None
    persisted = read(base / 'PERSISTENCE_RESULT.json') if (base / 'PERSISTENCE_RESULT.json').exists() else None
    outcome = read(base / 'SUPERVISOR_RESULT.json') if (base / 'SUPERVISOR_RESULT.json').exists() else None
    closed = bool(owner and owner.get('no_more_native') is True and owner.get('unfinished_children') == [])
    saved = bool(closed and owner.get('final_sync') is True and persisted and
                 persisted.get('status') == 'PROVIDER_FULL_READBACK_COMPLETE')
    return dict(returncode=returncode, native_children_closed=closed, persistence_confirmed=saved,
                outcome=outcome, scientific_acceptance=False, provider_release_confirmed=False,
                action='PUBLIC_OWNER_COLLECT_AND_RELEASE_EXACT_SESSION', replay_allowed=False)


def run_admitted(base, executable, access_path, policy, public_admission=None,
                 runner=subprocess.run):
    """Called only by the root's existing provider controller after admission.

    public_admission must read-only validate its current transaction, new successor eligibility,
source/contract binding, private access delivery and exact release route. It is
intentionally not implemented here; no invented ticket can stand in for it.
"""
    base = allowed_destination(base)
    if public_admission is None:
        raise RuntimeError('SHARED_KAGGLE_ADMISSION_AND_PRIVATE_ACCESS_NOT_CONNECTED')
    errors = module(ROOT / 'research/kaggle_adapter_20261024/resource_policy.py').validate_policy(policy)
    if errors: raise ValueError('Shared resource policy: ' + '; '.join(errors))
    errors = environment_errors(probe_python(executable))
    if errors: raise ValueError('Exact native environment: ' + '; '.join(errors))
    packet, _, _ = inspect()
    contract = read(base / 'NATIVE_CONTRACT.json')
    runtime_contract(read(ROOT / packet['parent_frozen_contract']['path']), packet, contract)
    boundaries = [contract.get(k) for k in ('restore_deadline_epoch', 'stop_new_native_epoch',
                  'sync_deadline_epoch', 'release_trigger_epoch', 'hard_deadline_epoch')]
    if (any(type(v) not in (int, float) or not math.isfinite(v) for v in boundaries)
            or not time.time() < min(boundaries)
            or not boundaries[0] <= boundaries[2] <= boundaries[3] < boundaries[4]
            or not boundaries[1] <= boundaries[2]):
        raise ValueError('Actual shared credential/provider boundaries unavailable or expired')
    original_history = history()
    admitted = public_admission(base=base, contract_sha256=sha(base / 'NATIVE_CONTRACT.json'),
                                history=original_history, policy=policy)
    if admitted is not True:
        raise RuntimeError('PUBLIC_OWNER_DID_NOT_ADMIT_SUCCESSOR')
    if (base / 'STOP').exists() or (base / 'OWNER_EXIT.json').exists():
        raise RuntimeError('STOP_OR_CLOSED_RUN_NO_REPLAY')
    argv, env = invocation(base, executable, access_path)
    with (base / 'DISPATCH_RESERVED.json').open('x') as f:
        json.dump(dict(contract_sha256=sha(base / 'NATIVE_CONTRACT.json'), epoch=time.time()), f)
        f.flush(); os.fsync(f.fileno())
    # Original supervisor handles child deadlines, STOP and final persistence.
    # No second watcher, retry loop, kill, provider mutation or credential reader.
    try:
        with (base / 'supervisor.log').open('xb') as log:
            completed = runner(argv, cwd=base, env=env, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True, check=False)
        return consume_exit(base, completed.returncode)
    except BaseException as exc:
        with (base / 'ADAPTER_FAILURE.json').open('x') as f:
            json.dump(dict(error_type=type(exc).__name__, native_state='UNKNOWN', replay_allowed=False,
                           provider_release_confirmed=False), f)
        raise


def main():
    parser = argparse.ArgumentParser(description='Read-only Can exact environment/history preflight; no launch CLI')
    parser.add_argument('--python', default=sys.executable)
    args = parser.parse_args()
    probe = probe_python(args.python)
    print(json.dumps(dict(history=history(), environment=probe, environment_errors=environment_errors(probe),
                         native_dispatch_allowed=False, shared_admission_connected=False), indent=2))


if __name__ == '__main__': main()
