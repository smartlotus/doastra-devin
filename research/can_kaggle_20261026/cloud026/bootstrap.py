"""Actual cloud bootstrap calling unchanged CPU restore and storage probe.

Root imports execute() from the pinned packet. It supplies authentic DriveAPI,
an actual resource grant and an exact-session release controller; no credentials
are loaded at import, no provider operation is performed by packaging/tests.
"""
import hashlib
import ctypes
import importlib.metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import time
import threading
import uuid

from research.can_kaggle_20261026.controller021 import owned_controller as owned
from research.can_kaggle_20261026.resume_20261028 import successor
from research.can_kaggle_20261026.cloud025.controller import bind
from extensions.can_r2.min_path_drive_v2 import PublicDrive, PROVIDER_TIER
from research.can_kaggle_20261026.lifecycle023.lifecycle import _fork, _exited, _stop_tree

BASE = Path('/kaggle/working/can_reset_successor_20261028_001')
PREFIX = 'research/can_kaggle_20261026/runtime011_cloud'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def checked(path, row):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
        raise ValueError('Pinned bytes differ: '+str(path))
    return path


def fresh_storage_probe(base,contract,contract_sha256):
    """Original bind/put/full-readback path, with a fresh successor generation."""
    client = PublicDrive(base,contract)
    namespace = client.bind(contract['restore_deadline_epoch'])
    nonce = uuid.uuid4().hex
    payload = dict(job=successor.JOB,contract_sha256=contract_sha256,
                   endpoint=contract['endpoint'],nonce=nonce)
    path = Path(base)/'STORAGE_PROBE_PAYLOAD026.json'
    owned.save(path,payload)
    receipt = client.put(path,'can026-probe-'+nonce,contract['restore_deadline_epoch'])
    if (receipt.get('tier') != PROVIDER_TIER or receipt.get('provider_readback') is not True
            or receipt.get('sha256') != sha(path) or receipt.get('bytes') != path.stat().st_size
            or receipt.get('parent_id') != client.parent_id):
        raise ValueError('Actual fresh provider probe readback required')
    proof = dict(status='CURRENT_VM_PROVIDER_STORAGE_PROBE_PASS',namespace=namespace,
                 receipt=receipt,contract_sha256=contract_sha256,endpoint=contract['endpoint'],
                 bytes=path.stat().st_size,sha256=sha(path),nonce=nonce)
    owned.save(Path(base)/'STORAGE_PROBE.json',proof)
    return proof


def bounded_probe(base,contract,digest):
    """Reuse lifecycle023 process helpers so blocked network cannot hold setup."""
    end = time.monotonic()+contract['restore_deadline_epoch']-time.time()
    identity = _fork(lambda: fresh_storage_probe(base,contract,digest),base/'PROBE_PROCESS026.json')
    try:
        while not _exited(identity):
            if time.monotonic() >= end-5 or (base/'STOP').exists():
                raise TimeoutError('Probe exceeded original setup boundary/STOP')
            time.sleep(.05)
        if owned.descendants(os.getpid()):
            raise RuntimeError('Probe left descendants; no admission')
        result = read(base/'PROBE_PROCESS026.json')
        if not result['ok']:
            raise RuntimeError('Provider probe failed: '+result['error_type'])
        return result['value']
    finally:
        _stop_tree(identity,end)


def validate_grant(grant, contract, digest):
    if contract.get('resource_grant_sha256') != digest:
        raise ValueError('Resource grant hash differs')
    if (grant.get('job') != successor.JOB or grant.get('endpoint') != contract.get('endpoint')
            or not grant.get('endpoint') or grant.get('max_allocations') != 1
            or grant.get('native_seconds_cap') != 605):
        raise ValueError('Exact new successor resource grant required')
    expiry = grant.get('expires_at_epoch')
    if type(expiry) not in (int,float) or not math.isfinite(expiry) or expiry < contract['hard_deadline_epoch']:
        raise ValueError('Actual resource expiry must cover existing hard boundary')


def validate_release(receipt, contract, digest, *, request=False, binding=None):
    # VM can bind an external owner and request closeout, never observe its own
    # future destruction. Final release proof belongs to that external owner.
    status = 'EXACT_SESSION_CLOSEOUT_REQUEST_ACCEPTED' if request else 'EXACT_SESSION_EXTERNAL_OWNER_BOUND'
    if (not isinstance(receipt,dict) or receipt.get('status') != status
            or receipt.get('endpoint') != contract['endpoint']
            or receipt.get('contract_sha256') != digest
            or receipt.get('release_trigger_epoch') != contract['release_trigger_epoch']
            or receipt.get('hard_deadline_epoch') != contract['hard_deadline_epoch']
            or not isinstance(receipt.get('evidence_reference'),str)
            or not receipt['evidence_reference']
            or any(not isinstance(receipt.get(k),str) or not receipt[k]
                   for k in ('external_owner_id','submission_id','submission_version'))):
        raise ValueError('Root exact-session external owner/request binding missing')
    if request and binding is not None:
        if any(receipt[k] != binding[k] for k in ('external_owner_id','submission_id','submission_version')):
            raise ValueError('Closeout request changed original submission identity')


def verify_restored(base, restore_base, contract, provider_python):
    """Recheck actual restored bytes; derive a same-VM receipt, never invent PASS."""
    base, restore_base = Path(base), Path(restore_base)
    acceptance_path = restore_base/'reports/ACCEPTANCE.json'
    acceptance = read(acceptance_path)
    complete = read(restore_base/'reports/COMPLETE.json')
    if (acceptance.get('status') != 'LOCAL_CPU_RESTORE_PASS_NO_SCIENCE_ADMISSION'
            or complete.get('status') != 'CPU_RESTORE_ONLY_NOT_NATIVE_QUALIFICATION'
            or complete.get('acceptance_sha256') != sha(acceptance_path)):
        raise ValueError('Actual original restore acceptance required')
    work = restore_base/'restore/work'
    lock = read(work/'environment/run/WHEEL_LOCK.json')
    site = work/'venv/lib/python3.13/site-packages'
    packages = {d.metadata['Name'].lower().replace('_','-'):d.version
                for d in importlib.metadata.distributions(path=[str(site)])}
    if packages != lock['installed'] or packages != acceptance['packages']:
        raise ValueError('Installed packages differ from original lock')
    for rel,digest in contract['installed_source_files'].items():
        if sha(site/rel) != digest:
            raise ValueError('Installed source differs')
    assets = read(base/'source'/PREFIX/'ASSETS.json')
    mapping = acceptance['library_map']
    if len(mapping) != 18 or set(mapping) != set(assets['libraries']):
        raise ValueError('Exact 18 library mappings required')
    for name,row in assets['libraries'].items():
        checked(mapping[name],row)
    for name,row in contract['input_files'].items():
        checked(work/'inputs'/name,row)
        checked(base/'inputs'/name,row)
    python = work/'venv/bin/python'
    if not python.is_file() or not Path(provider_python).is_file():
        raise ValueError('Actual native/provider interpreters required')
    result = dict(status='FRESH_VM_ENVIRONMENT_RESTORED_NO_NATIVE_QUALIFICATION',
        provider_python_executable=str(provider_python),library_map=mapping,
        archive_sha256=assets['archive']['sha256'],packages=packages,
        source_files_verified=len(contract['installed_source_files']),
        input_files_verified=len(contract['input_files']),native_calls=0,model_calls=0,
        acceptance_sha256=sha(acceptance_path),epoch=time.time())
    owned.save(base/'ENVIRONMENT_RESTORED.json',result)
    return python


def execute(*, packet, packet_sha256, contract_path, contract_sha256,
            grant_path, grant_sha256, restore_config_path, restore_config_sha256,
            api, release_controller, exit_deadline_epoch):
    """Root-only real execution. Release controller binds a real external owner.

    prepare(**base, contract, contract_sha256) -> external owner binding;
    request_closeout(**base, contract, contract_sha256, outcome) -> accepted
    request (NOT release proof). Methods obey original absolute bounds. The
    external Root owner later records exact-submission termination/release.
    This entry refuses before allocation work if either method is absent.
    """
    if sys.platform != 'linux' or BASE.exists():
        raise ValueError('Fresh exact Linux successor path required; no replay')
    if threading.active_count() != 1 or owned.descendants(os.getpid()):
        raise ValueError('Dedicated single-threaded bootstrap owner required')
    if not callable(getattr(release_controller,'prepare',None)) or not callable(getattr(release_controller,'request_closeout',None)):
        raise ValueError('Actual Root release controller required')
    packet = Path(packet).resolve(strict=True)
    if sha(packet/'PACKET.json') != packet_sha256 or sha(contract_path) != contract_sha256:
        raise ValueError('Root packet/contract anchor differs')
    inventory = read(packet/'PACKET.json')['files']
    for name,row in inventory.items():
        rel = PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts or ':' in name or '\\' in name:
            raise ValueError('Unsafe packet path')
        path = (packet/name).resolve(); path.relative_to(packet)
        checked(path,row)
    contract = read(contract_path)
    parent = read(packet/'PARENT_REFERENCE.json')
    successor.validate(parent,contract)
    candidate = read(packet/'CONTRACT_CANDIDATE.json')
    if contract['source_files'] != candidate['source_files']:
        raise ValueError('Packet source identity differs from new frozen contract')
    if sha(grant_path) != grant_sha256:
        raise ValueError('Root grant anchor differs')
    validate_grant(read(grant_path),contract,grant_sha256)
    keys = ('restore_deadline_epoch','stop_new_native_epoch','sync_deadline_epoch',
            'release_trigger_epoch','hard_deadline_epoch')
    times = [contract[k] for k in keys]
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in times):
        raise ValueError('Finite original windows required')
    if not time.time() < times[0] < times[1] < exit_deadline_epoch < times[2] < times[3] < times[4]:
        raise ValueError('Original absolute preparation/native/closeout windows required')
    config_path = Path(restore_config_path).resolve(strict=True)
    if not config_path.is_relative_to('/kaggle/input') or sha(config_path) != restore_config_sha256:
        raise ValueError('Root pinned mounted restore config required')
    config = read(config_path)
    restore_base = Path(config['output'])
    if restore_base != Path('/kaggle/working/can_cloud026_environment') or restore_base.exists():
        raise ValueError('Fresh exact CPU restore output required')
    BASE.mkdir()
    libc = ctypes.CDLL(None,use_errno=True)
    if libc.prctl(36,1,0,0,0):
        raise OSError(ctypes.get_errno(),'Cannot establish bootstrap subreaper')
    outcome = dict(status='BOOTSTRAP_STARTED',native_executed=False)
    release_attempted = False
    release_binding = None
    phase = 'COPY_PACKET'
    try:
        for name in inventory:
            if name == 'CONTRACT_CANDIDATE.json':
                continue
            dst = BASE/name; dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(packet/name,dst)
        shutil.copyfile(contract_path,BASE/'NATIVE_CONTRACT.json')
        phase = 'RELEASE_PREPARE'
        release_attempted = True
        owned.save(BASE/'RELEASE_PREPARE_INTENT.json',dict(contract_sha256=contract_sha256,
            endpoint=contract['endpoint'],status='UNKNOWN_UNTIL_RECEIPT'))
        receipt = release_controller.prepare(base=BASE,contract=contract,contract_sha256=contract_sha256)
        validate_release(receipt,contract,contract_sha256)
        release_binding = receipt
        owned.save(BASE/'EXTERNAL_RELEASE_OWNER.json',receipt)
        phase = 'STORAGE_PROBE'
        probe = bounded_probe(BASE,contract,contract_sha256)
        evidence = BASE/'restore_supervisor026'; evidence.mkdir()
        now,mono = time.time(),time.monotonic()
        env = {k:v for k,v in os.environ.items() if not k.startswith('PYTHON')
               and k not in ('LD_PRELOAD','LD_LIBRARY_PATH')}
        env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
        # Original restore limit is 2400 s, additionally clipped to the original
        # provider boundary. It is never a new provider lease or native budget.
        restore_end = min(mono+2400,mono+times[0]-now)
        if restore_end <= mono+5:
            raise TimeoutError('No original restore window remains')
        phase = 'ORIGINAL_CPU_RESTORE'
        result = owned.supervise([sys.executable,'-B',str(BASE/'source'/PREFIX/'worker.py'),
            '--config',str(config_path),'--config-sha256',restore_config_sha256],
            BASE,evidence,restore_end-5,restore_end,
            lambda: (BASE/'STOP').exists(),cwd=BASE,env=env,no_progress_seconds=2400)
        if result['returncode'] != 0 or not result['owned_exit_confirmed']:
            raise RuntimeError('Original environment restore failed')
        phase = 'VERIFY_RESTORED_BYTES'
        python = verify_restored(BASE,restore_base,contract,Path(sys.executable).resolve())
        drive = PublicDrive(BASE,contract)

        def admit(*, base, contract, contract_sha256):
            validate_grant(read(grant_path),contract,sha(grant_path))
            validate_release(read(BASE/'EXTERNAL_RELEASE_OWNER.json'),contract,contract_sha256)
            proof = read(base/'STORAGE_PROBE.json')
            if proof != probe or proof['receipt'].get('parent_id') != drive.parent_id:
                raise ValueError('Same-VM storage probe differs')
            if sha(base/'NATIVE_CONTRACT.json') != contract_sha256:
                raise ValueError('Contract changed before admission')
            # lifecycle023 independently polls actual remote STOP before spawn.
            return True

        callback = bind(base=BASE,api=api,drive=drive,exit_deadline_epoch=exit_deadline_epoch,
                        archive=BASE/'raw026.tar')
        inherited = {k:v for k,v in os.environ.items() if k.startswith('PYTHON')
                     or k in ('LD_PRELOAD','LD_LIBRARY_PATH')}
        for key in inherited:
            os.environ.pop(key,None)
        os.environ['LD_LIBRARY_PATH'] = str(restore_base/'lib')+':'+str(restore_base/'runtime/usr/lib/x86_64-linux-gnu')
        try:
            phase = 'SUCCESSOR_DISPATCH'
            outcome = successor.dispatch(BASE,python,admit=admit,run_owned=callback)
        finally:
            os.environ.pop('LD_LIBRARY_PATH',None)
            os.environ.update(inherited)
        return outcome
    except BaseException as exc:
        outcome = dict(status='BOOTSTRAP_FAILED',phase=phase,error_type=type(exc).__name__,
                       native_execution='POSSIBLE' if phase == 'SUCCESSOR_DISPATCH' else 'NOT_STARTED',
                       resource_release='UNKNOWN' if release_attempted else 'NOT_REQUESTED')
        owned.save(BASE/'BOOTSTRAP_FAILURE026.json',outcome)
        raise
    finally:
        if release_attempted:
            try:
                requested = release_controller.request_closeout(base=BASE,contract=contract,
                    contract_sha256=contract_sha256,outcome=outcome)
                validate_release(requested,contract,contract_sha256,request=True,binding=release_binding)
                owned.save(BASE/'CLOSEOUT_REQUEST026.json',requested)
                outcome['resource_release_status'] = 'RESOURCE_RELEASE_PENDING'
                outcome['resource_release_verified'] = False
                owned.save(BASE/'RESOURCE_RELEASE_PENDING026.json',dict(
                    status='RESOURCE_RELEASE_PENDING',request=requested,
                    resource_release_verified=False))
            except BaseException as exc:
                owned.save(BASE/'RELEASE_UNKNOWN026.json',dict(status='UNKNOWN_NO_REPLAY',
                    error_type=type(exc).__name__,endpoint=contract['endpoint'],
                    contract_sha256=contract_sha256))
                raise
