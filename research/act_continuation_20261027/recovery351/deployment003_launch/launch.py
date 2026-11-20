"""Root-only publication/freeze/submit entry for ACT recovery351.

No command here is a scientific admission.  Publication creates private datasets,
reconciliation reads back exact bytes, quota is a time-quota observation, and the
single SaveKernel send is bounded by the existing transport helper.  Nothing is
retried after an uncertain write.
"""
import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha
from research.pusht_formal_eval_20261024.ledger import durable_new, file_sha
from research.b1_remaining_kaggle_20261025.paired_evaluation001.cpu_dispatch001.transport import metadata, indexed_files

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = ROOT / '.runtime/act_continuation_20261027/recovery351/deployment003/package001'
PACKET = PACKAGE / 'RECOVERY351_PACKET.tar'
COLD = PACKAGE / 'cold_boot.py'
PACKET_NAME = 'RECOVERY351_PACKET.tar.bin'
STATE = ROOT / 'reports/act_continuation_20261027/recovery351/deployment003/launch002'
PRIVATE = ROOT / '.runtime/act_continuation_20261027/recovery351/deployment003/launch002'
RUNTIME = 'lotus30/act-exact-runtime-cpu001-input/1'
TRAINING = 'lotus30/doastra-original-cp313-environment-20261024-v2/1'
INPUT_DS = 'lotus30/act-recovery351-input002'
GRANT_DS = 'lotus30/act-recovery351-grant001'
KERNEL = 'lotus30/act-recovery351-native-20261027'
CAP = 37810
# Direct HTTPS to Google is blocked on this host; the live Clash mixed port is the
# only verified provider route. The VM reaches Google directly, so this is host-only.
PROVIDER_PROXY = 'http://127.0.0.1:7897'


def host_env():
    return dict(os.environ, HTTPS_PROXY=PROVIDER_PROXY, HTTP_PROXY=PROVIDER_PROXY,
                NO_PROXY='localhost,127.0.0.1',
                ACT_PRODUCER_ROUTE='EXISTING_LOOPBACK_PROXY')
HOST_DIR = PRIVATE / 'host001'
HOST_CLAIMS = ROOT / '.runtime/act_eval_suffix_kaggle_20261026/prospective_mainline001/host_claims'


def require(value, message):
    if not value:
        raise ValueError(message)


def save(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError('Refusing overwrite: ' + str(path))
    durable_new(path, value)


def row(path):
    path = Path(path)
    return dict(bytes=path.stat().st_size, sha256=file_sha(path))


def stream_row(path):
    path = Path(path)
    return dict(bytes=path.stat().st_size, sha256=sha(path))


def plan():
    value = read(STATE / 'PLAN.json')
    require(value['schema'] == 'act-recovery351-launch001.v1', 'Plan schema')
    require(value['kernel'] == KERNEL and value['cap_seconds'] == CAP, 'Plan identity')
    return value


def prepare(state=STATE, private=PRIVATE):
    if state.exists() or private.exists():
        raise FileExistsError('Fresh state/private required')
    package = read(PACKAGE / 'PACKAGE.json')
    packet = stream_row(PACKET)
    cold = stream_row(COLD)
    require(packet['bytes'] == package['packet']['bytes'] and
            packet['sha256'] == package['packet']['sha256'] and
            cold['bytes'] == package['boot']['bytes'] and
            cold['sha256'] == package['boot']['sha256'], 'Package identity differs')
    require(packet['bytes'] == 199987200, 'Packet size differs')
    state.mkdir(parents=True)
    private.mkdir(parents=True)
    inp = private / 'input'
    inp.mkdir()
    os.link(PACKET, inp / PACKET_NAME)
    shutil.copyfile(COLD, inp / 'cold_boot.py')
    save(inp / 'dataset-metadata.json', dict(id=INPUT_DS, title=INPUT_DS.split('/')[1],
                                              licenses=[dict(name='other')]))
    grant = private / 'grant'
    grant.mkdir(mode=0o700)
    upload = grant / 'upload'
    upload.mkdir(mode=0o700)
    save(upload / 'dataset-metadata.json', dict(id=GRANT_DS, title=GRANT_DS.split('/')[1],
                                                 licenses=[dict(name='other')]))
    value = dict(schema='act-recovery351-launch001.v1', packet=packet, cold=cold,
                 models=package['plan']['model_provider_refs'], source_entries=len(package['plan']['source']),
                 input_dataset=INPUT_DS, grant_dataset=GRANT_DS, kernel=KERNEL, cap_seconds=CAP,
                 inputs=[RUNTIME, TRAINING, INPUT_DS + '/1', GRANT_DS + '/1'],
                 exact_runtime_payload=package['plan']['exact_runtime_payload'],
                 state=str(state.relative_to(ROOT)), private=str(private.relative_to(ROOT)),
                 provider_calls=0, automatic_replay=False)
    save(state / 'PLAN.json', value)
    return dict(status='PREPARED_NO_PROVIDER_CALL', packet=packet, cold=cold)


def _create_folder(api, folder, ref, op):
    require(not op.exists(), 'Existing publication intent; reconcile only')
    op.mkdir(mode=0o700)
    files = {p.name: row(p) for p in folder.iterdir() if p.name != 'dataset-metadata.json'}
    save(op / 'INTENT.json', dict(ref=ref, private=True, version=1, files=files,
                                  automatic_replay=False))
    original = api.with_retry
    def once(func, *args, **kwargs):
        return original(func, max_retries=1) if getattr(func, '__name__', '') == 'create_dataset' else original(func, *args, **kwargs)
    prior = tempfile.tempdir
    (op / 'temporary').mkdir(mode=0o700)
    tempfile.tempdir = str(op / 'temporary')
    api.with_retry = once
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            raw = api.dataset_create_new(str(folder), public=False, quiet=True,
                                         convert_to_csv=False, dir_mode='skip').to_dict()
        save(op / 'RESPONSE.json', raw)
    except BaseException as error:
        save(op / 'ERROR.json', dict(status='UNKNOWN_NO_REPLAY', error_type=type(error).__name__))
        raise
    finally:
        api.with_retry = original
        tempfile.tempdir = prior
    return dict(status='CREATE_RETURNED_READBACK_REQUIRED', ref=ref)


def publish_input(api):
    value = plan()
    return _create_folder(api, PRIVATE / 'input', value['input_dataset'], STATE / 'input_publish')


def publish_grant(api):
    value = plan()
    require((STATE / 'GRANT_IDENTITY.json').is_file(), 'Fresh grant not staged')
    return _create_folder(api, PRIVATE / 'grant/upload', value['grant_dataset'], STATE / 'grant_publish')


def _download(api, ref, name, expected):
    attempt = PRIVATE / 'downloads' / uuid.uuid4().hex
    attempt.mkdir(parents=True)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            api.dataset_download_file(ref + '/1', name, path=str(attempt), quiet=True,
                                      force=False, unzip=False)
        source = attempt / name
        if source.exists():
            actual = row(source)
        else:
            envelope = attempt / (name + '.zip')
            require(envelope.is_file(), 'Provider download missing: ' + name)
            import hashlib
            with zipfile.ZipFile(envelope) as archive:
                require(archive.namelist() == [name] and
                        archive.getinfo(name).file_size == expected['bytes'],
                        'Download envelope differs')
                digest = hashlib.sha256()
                size = 0
                with archive.open(name) as stream:
                    for block in iter(lambda: stream.read(1024 ** 2), b''):
                        digest.update(block)
                        size += len(block)
                actual = dict(bytes=size, sha256=digest.hexdigest())
        require(actual == expected, 'Downloaded bytes differ: ' + name)
        return actual
    finally:
        shutil.rmtree(attempt, ignore_errors=True)


def _reconcile(api, folder, ref, op, readback):
    require(op.exists(), 'Publication intent missing')
    intent = read(op / 'INTENT.json')
    require(metadata(api, ref) == dict(private=True, version=1), 'Private exact v1 required')
    if indexed_files(api, ref + '/1') != {k: v['bytes'] for k, v in intent['files'].items()}:
        return dict(status='INDEX_PENDING')
    readback.mkdir(exist_ok=True)
    for name, expected in intent['files'].items():
        _download(api, ref, name, dict(expected))
    require(metadata(api, ref) == dict(private=True, version=1), 'Dataset changed')
    result = dict(status='PRIVATE_VERSION1_FULL_BYTES_VERIFIED', ref=ref + '/1',
                  files=intent['files'], method='STREAMED_PROVIDER_BYTES_SHA256_FULL')
    save(op / 'READBACK.json', result)
    return result


def reconcile_input(api):
    value = plan()
    return _reconcile(api, PRIVATE / 'input', value['input_dataset'],
                      STATE / 'input_publish', PRIVATE / 'input_readback')


def reconcile_grant(api):
    value = plan()
    return _reconcile(api, PRIVATE / 'grant/upload', value['grant_dataset'],
                      STATE / 'grant_publish', PRIVATE / 'grant_readback')


def stage_grant(audit_path=STATE / 'GRANT_ACCESS_AUDIT.json'):
    value = plan()
    require(not (STATE / 'GRANT_IDENTITY.json').exists(), 'Grant already staged')
    audit_path = Path(audit_path).resolve()
    audit_path.relative_to(ROOT)
    from scripts.colab_maintenance_20261021.storage.mainline_access_v4 import export_mainline
    audit = export_mainline(audit_path=audit_path, minimum=3500, force_refresh=True)
    require(audit.get('status') == 'MAINLINE_ACCESS_V2_READY' and
            audit.get('force_refresh_requested') is True and
            audit.get('OAuth_refresh_POSTs') == 1 and
            audit.get('provider_metadata_GET') is True, 'Fresh mainline access not confirmed')
    source = Path(audit['access_path'])
    require(source.is_file() and row(source) == dict(bytes=audit['access_bytes'],
            sha256=audit['access_sha256']), 'Canonical access readback differs')
    access = read(source)
    require(set(access) == {'access_token', 'expires_at_epoch', 'scopes'}, 'Short grant shape')
    require(access['expires_at_epoch'] > time.time() + 2700, 'Short grant lifetime insufficient')
    target = PRIVATE / 'grant/upload/access.json'
    require(not target.exists(), 'Grant target exists')
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(source.read_bytes())
    identity = dict(file=row(target), expires_at_epoch=access['expires_at_epoch'])
    save(STATE / 'GRANT_IDENTITY.json', identity)
    return dict(status='PRIVATE_SHORT_GRANT_STAGED', **identity)


def quota(path=STATE / 'QUOTA001.json'):
    from research.kaggle_adapter_20261024.account import authenticated_api
    api = authenticated_api()
    with api.build_kaggle_client() as client:
        q = client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
    seconds = {k: getattr(q, k).total_seconds() for k in
               ('time_used', 'time_reserved', 'total_time_allowed')}
    remaining = seconds['total_time_allowed'] - seconds['time_used'] - seconds['time_reserved']
    require(remaining >= CAP + 600, 'Insufficient remaining GPU quota')
    result = dict(status='ACT_RECOVERY351_TIME_QUOTA_VERIFIED_ADMISSION_PENDING',
                  provider_verified=False, time_quota_verified=True,
                  provider_admission='PROVIDER_ADMISSION_PENDING',
                  concurrent_slot='UNKNOWN_PROVIDER_DECIDES', observed_epoch=time.time(),
                  chosen_cap_seconds=CAP, quota_seconds=seconds,
                  remaining_seconds=remaining, allocated=False, automatic_replay=False)
    save(path, result)
    return result


def _notebook(value, assignment, nonce):
    packet_path = '/kaggle/input/datasets/' + value['input_dataset'] + '/' + PACKET_NAME
    boot_path = '/kaggle/input/datasets/' + value['input_dataset'] + '/cold_boot.py'
    grant_path = '/kaggle/input/datasets/' + value['grant_dataset'] + '/access.json'
    runtime_path = '/kaggle/input/datasets/' + RUNTIME.rsplit('/', 1)[0]
    training_path = '/kaggle/input/datasets/' + TRAINING.rsplit('/', 1)[0]
    home = '/tmp/act_recovery351_' + nonce.replace('-', '')
    output = '/kaggle/working/act_recovery351_' + nonce.replace('-', '')
    code = (
        'import hashlib, json, os, subprocess, sys\n'
        'from pathlib import Path\n'
        'assignment = ' + repr(assignment) + '\n'
        'assignment_path = "/tmp/act_recovery351_assignment_' + nonce.replace('-', '') + '.json"\n'
        'Path(assignment_path).write_text(json.dumps(assignment, sort_keys=True))\n'
        'def sha(path):\n'
        '    h = hashlib.sha256()\n'
        '    with open(path, "rb") as stream:\n'
        '        for block in iter(lambda: stream.read(1024 ** 2), b""):\n'
        '            h.update(block)\n'
        '    return h.hexdigest()\n'
        'packet = ' + repr(packet_path) + '\n'
        'boot = ' + repr(boot_path) + '\n'
        'assert sha(packet) == ' + repr(value['packet']['sha256']) + '\n'
        'assert sha(boot) == ' + repr(value['cold']['sha256']) + '\n'
        'os.environ.update(ACT_RECOVERY351_PACKET=packet,\n'
        '    ACT_RECOVERY351_ACTUAL_ASSIGNMENT=assignment_path,\n'
        '    ACT_RECOVERY351_SHORT_GRANT=' + repr(grant_path) + ',\n'
        '    ACT_RECOVERY351_RUNTIME_MOUNT=' + repr(runtime_path) + ',\n'
        '    ACT_RECOVERY351_TRAINING_MOUNT=' + repr(training_path) + ',\n'
        '    ACT_RECOVERY351_FRESH_HOME=' + repr(home) + ',\n'
        '    ACT_RECOVERY351_OUTPUT=' + repr(output) + ')\n'
        'code = subprocess.run([sys.executable, boot, "--packet", packet,\n'
        '    "--packet-sha256", ' + repr(value['packet']['sha256']) + ',\n'
        '    "--assignment", assignment_path, "--grant", ' + repr(grant_path) + ',\n'
        '    "--runtime-mount", ' + repr(runtime_path) + ',\n'
        '    "--training-mount", ' + repr(training_path) + ',\n'
        '    "--home", ' + repr(home) + ', "--output", ' + repr(output) + '], check=False).returncode\n'
        '# Preserve the VM-side decision logs on every exit so a STOP is attributable.\n'
        'import shutil\n'
        'home = Path(' + repr(home) + '); out = Path(' + repr(output) + ')\n'
        'names = ["RECOVERY351_SETUP.json", "RECOVERY351_SCOPE.json", "RECOVERY351_CONFIG.json",\n'
        '         "RESTORE.log", "setup.private.log", "outer_stdout.log", "worker.private.log", "RUNTIME.private.log",\n'
        '         "DEPLOYMENT_STARTED.json", "ASSIGNMENT.json", "PACKET_ORIGIN.json"]\n'
        'for name in names:\n'
        '    p = home / name if name in ("setup.private.log", "worker.private.log", "RUNTIME.private.log") else home / "cold" / name\n'
        '    try:\n'
        '        if p.is_file():\n'
        '            data = p.read_bytes()\n'
        '            (out / ("vm_" + name.replace("/", "__"))).write_bytes(data[-8000000:])\n'
        '    except Exception:\n'
        '        pass\n'
        'try:\n'
        '    terminal = home / "cold" / "recovery351_terminal"\n'
        '    if terminal.is_dir():\n'
        '        for p in sorted(terminal.iterdir()):\n'
        '            if p.is_file():\n'
        '                (out / ("vm_terminal__" + p.name)).write_bytes(p.read_bytes()[-8000000:])\n'
        'except Exception:\n'
        '    pass\n'
        'try:\n'
        '    (out / "vm_STOP.json").write_text(json.dumps(dict(exists=(home / "cold" / "STOP").exists())))\n'
        'except Exception:\n'
        '    pass\n'
        'if code:\n'
        '    raise SystemExit(code)\n'
    )
    return dict(nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(name='python3', display_name='Python 3',
                                              language='python')),
                cells=[dict(cell_type='code', execution_count=None, metadata={},
                            outputs=[], source=code.splitlines(keepends=True))])


def freeze(quota_path=STATE / 'QUOTA001.json', gpu=True):
    value = plan()
    q = read(quota_path)
    require(q.get('status') == 'ACT_RECOVERY351_TIME_QUOTA_VERIFIED_ADMISSION_PENDING' and
            q.get('time_quota_verified') is True and q.get('provider_verified') is False and
            q.get('chosen_cap_seconds') == CAP and time.time() - q['observed_epoch'] <= 300,
            'Fresh actual time quota required')
    require(q['remaining_seconds'] >= CAP + 600, 'Quota margin disappeared')
    input_rb = read(STATE / 'input_publish/READBACK.json')
    grant_rb = read(STATE / 'grant_publish/READBACK.json')
    require(input_rb['status'] == grant_rb['status'] == 'PRIVATE_VERSION1_FULL_BYTES_VERIFIED',
            'Full-byte readback required')
    require(input_rb['ref'] == value['input_dataset'] + '/1' and
            grant_rb['ref'] == value['grant_dataset'] + '/1', 'Readback ref differs')
    grant = read(STATE / 'GRANT_IDENTITY.json')
    require(grant['expires_at_epoch'] > time.time() + 2400, 'Grant consumed')
    nonce = str(uuid.uuid4())
    assignment = dict(status='ROOT_VERIFIED_ACT_RECOVERY351_ACTUAL_ASSIGNMENT',
                      task_id='ACT-RECOVERY351-20261027',
                      source_packet_sha256=value['packet']['sha256'],
                      resource_admitted=True, replacement=False,
                      provider_observation_sha256=file_sha(quota_path),
                      endpoint=KERNEL + '/version/1', notebook_uuid=nonce)
    save(STATE / 'ASSIGNMENT.json', assignment)
    notebook = _notebook(value, assignment, nonce)
    durable_new(STATE / 'notebook.ipynb', notebook)
    frozen = dict(ref=KERNEL, notebook_sha256=file_sha(STATE / 'notebook.ipynb'),
                  assignment_sha256=file_sha(STATE / 'ASSIGNMENT.json'),
                  packet=value['packet'], cold=value['cold'],
                  input_readback_sha256=file_sha(STATE / 'input_publish/READBACK.json'),
                  grant_readback_sha256=file_sha(STATE / 'grant_publish/READBACK.json'),
                  grant_identity=grant, quota_sha256=file_sha(quota_path),
                  quota_path=str(Path(quota_path).resolve().relative_to(ROOT)),
                  inputs=value['inputs'], cap_seconds=CAP, private=True, gpu=gpu,
                  internet=True, retry=False,
                  provider_admission='PROVIDER_ADMISSION_PENDING', allocated=False,
                  automatic_replay=False)
    save(STATE / 'FROZEN.json', frozen)
    return dict(status='FROZEN_NOT_SUBMITTED', ref=KERNEL,
                notebook_sha256=frozen['notebook_sha256'])


def host_prepare():
    value = plan()
    frozen = read(STATE / 'FROZEN.json')
    assignment = read(STATE / 'ASSIGNMENT.json')
    require(frozen['ref'] == KERNEL and
            file_sha(STATE / 'notebook.ipynb') == frozen['notebook_sha256'],
            'Frozen notebook differs')
    require(assignment['endpoint'] == KERNEL + '/version/1' and
            assignment['source_packet_sha256'] == value['packet']['sha256'],
            'Assignment identity differs')
    require(not HOST_DIR.exists(), 'Fresh host directory required')
    HOST_DIR.mkdir(parents=True)
    from research.act_continuation_20261027.recovery351.deployment003 import cold_boot, relay
    cold = HOST_DIR / 'cold'
    cold_boot.unpack(PACKET, cold, value['packet']['sha256'])
    guard = HOST_DIR / 'guard.json'
    shutil.copyfile(PRIVATE / 'grant/upload/access.json', guard)
    os.chmod(guard, 0o600)
    access = read(guard)
    require(set(access) == {'access_token', 'expires_at_epoch', 'scopes'} and
            access['expires_at_epoch'] > time.time() + 2400, 'Fresh host guard required')
    context = {k: assignment[k] for k in
               ('task_id', 'endpoint', 'notebook_uuid', 'source_packet_sha256')}
    nonce = assignment['notebook_uuid']
    host = dict(schema='act-recovery351-relay003', context=context, cold=str(cold),
                worker_base='/tmp/act_recovery351_' + nonce.replace('-', '') + '/cold',
                wall_seconds=37800, provider_cap_seconds=37810, eligible_episodes=351,
                preserved_measured=31, preserved_unknown=2, qualification_queries=4,
                prior_qualification_queries=12, retry=False,
                source_packet_sha256=value['packet']['sha256'],
                config_sha256=file_sha(cold / 'CONFIG.json'))
    save(HOST_DIR / 'HOST_CONFIG.json', host)
    ns = relay.functions(str(cold))
    ns['validate'](host)
    claim = HOST_CLAIMS / (nonce + '.json')
    require(not claim.exists(), 'Existing host claim; reconcile only')
    return dict(status='HOST_CONFIG_READY_NO_HOST_PROCESS', cold=str(cold),
                worker_base=host['worker_base'], guard=str(guard), claim=str(claim))


def host_launch():
    # A venv redirector re-execs the base interpreter, so the supervisor's exact
    # parent-pid binding cannot hold; host processes must start from the base python.
    require(sys.prefix == sys.base_prefix,
            'Host launch requires the base interpreter, not a venv redirector')
    host = read(HOST_DIR / 'HOST_CONFIG.json')
    nonce = host['context']['notebook_uuid']
    claim = HOST_CLAIMS / (nonce + '.json')
    require(not claim.exists(), 'Existing host claim; reconcile only')
    log_path = HOST_DIR / 'HOST.log'
    log = log_path.open('ab')
    flags = 0
    if os.name == 'nt':
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    proc = subprocess.Popen(
        [sys.executable, '-B', '-m',
         'research.act_continuation_20261027.recovery351.deployment003.relay',
         'host', '--config', str(HOST_DIR / 'HOST_CONFIG.json'),
         '--private', str(HOST_DIR / 'private'), '--guard', str(HOST_DIR / 'guard.json')],
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=flags, close_fds=True,
        env=host_env())
    log.close()
    for _ in range(90):
        if claim.exists() or proc.poll() is not None:
            break
        time.sleep(1)
    require(claim.exists() and proc.poll() is None,
            'Host supervisor did not claim/start; inspect ' + str(log_path))
    time.sleep(2)
    require(not claim.with_suffix('.result.json').exists(),
            'Host child exited early; inspect claim result/log')
    save(HOST_DIR / 'HOST_LAUNCH.json', dict(supervisor_pid=proc.pid,
        claim=str(claim.relative_to(ROOT)), started_epoch=time.time(),
        automatic_replay=False))
    return dict(status='HOST_SUPERVISOR_STARTED', supervisor_pid=proc.pid,
                claim=str(claim), log=str(log_path))


def host_observe():
    host = read(HOST_DIR / 'HOST_CONFIG.json')
    claim = HOST_CLAIMS / (host['context']['notebook_uuid'] + '.json')
    result_path = claim.with_suffix('.result.json')
    stdout_path = claim.with_suffix('.stdout.private')
    stderr_path = claim.with_suffix('.stderr.private')
    return dict(claim_present=claim.exists(),
                claim=read(claim) if claim.exists() else None,
                result=read(result_path) if result_path.exists() else None,
                stdout_bytes=stdout_path.stat().st_size if stdout_path.exists() else None,
                stderr_bytes=stderr_path.stat().st_size if stderr_path.exists() else None)


def _request(frozen, gpu=True):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    req = ApiSaveKernelRequest()
    req.slug = frozen['ref']
    req.new_title = frozen['ref'].split('/')[1]
    req.text = (STATE / 'notebook.ipynb').read_bytes().decode()
    req.language = 'python'
    req.kernel_type = 'notebook'
    req.is_private = True
    req.enable_gpu = gpu
    req.enable_tpu = False
    req.enable_internet = True
    if gpu:
        req.machine_shape = 'NvidiaTeslaT4'
    req.session_timeout_seconds = CAP
    req.dataset_data_sources = frozen['inputs']
    req.kernel_data_sources = []
    req.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    return req


def submit(api, gpu=True):
    value = plan()
    frozen = read(STATE / 'FROZEN.json')
    require(frozen['ref'] == KERNEL and frozen['cap_seconds'] == CAP, 'Frozen identity')
    require(file_sha(STATE / 'notebook.ipynb') == frozen['notebook_sha256'] and
            file_sha(STATE / 'ASSIGNMENT.json') == frozen['assignment_sha256'],
            'Frozen bytes changed')
    require((HOST_DIR / 'HOST_CONFIG.json').is_file() and
            (HOST_DIR / 'HOST_LAUNCH.json').is_file(), 'Local host not launched')
    host = read(HOST_DIR / 'HOST_CONFIG.json')
    assignment = read(STATE / 'ASSIGNMENT.json')
    require(host['context']['notebook_uuid'] == assignment['notebook_uuid'] and
            host['context']['endpoint'] == assignment['endpoint'] and
            host['context']['source_packet_sha256'] == assignment['source_packet_sha256'],
            'Host context differs from assignment')
    claim = HOST_CLAIMS / (assignment['notebook_uuid'] + '.json')
    require(claim.exists() and not claim.with_suffix('.result.json').exists(),
            'Local host not alive')
    q = read(ROOT / frozen['quota_path'])
    require(q['chosen_cap_seconds'] == CAP, 'Frozen cap differs')
    if gpu:
        with api.build_kaggle_client() as client:
            live = client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
        seconds = {k: getattr(live, k).total_seconds() for k in
                   ('time_used', 'time_reserved', 'total_time_allowed')}
        remaining = seconds['total_time_allowed'] - seconds['time_used'] - seconds['time_reserved']
        require(remaining >= CAP + 600, 'Insufficient live GPU quota')
    else:
        require(q['remaining_seconds'] >= CAP + 600, 'Diagnostic session budget insufficient')
    require(read(STATE / 'GRANT_IDENTITY.json')['expires_at_epoch'] > time.time() + 2400,
            'Grant stale before submit')
    for ref in frozen['inputs']:
        require(metadata(api, ref.rsplit('/', 1)[0]) == dict(private=True, version=1),
                'Private input identity changed: ' + ref)
    require(indexed_files(api, RUNTIME) ==
            {k: v['bytes'] for k, v in value['exact_runtime_payload']['runtime_files'].items()},
            'Original exact runtime index changed')
    training = indexed_files(api, TRAINING)
    require({'manifest.json', 'linux_requirements.lock'} <= set(training), 'Training manifest missing')
    for item in value['exact_runtime_payload']['requests_wheels']:
        require(training.get('wheels/' + item['filename']) == item['bytes'],
                'Training wheel index changed')
    require(indexed_files(api, INPUT_DS + '/1') ==
            {k: v['bytes'] for k, v in read(STATE / 'input_publish/INTENT.json')['files'].items()},
            'Packet dataset index changed')
    require(indexed_files(api, GRANT_DS + '/1') ==
            {k: v['bytes'] for k, v in read(STATE / 'grant_publish/INTENT.json')['files'].items()},
            'Grant dataset index changed')
    token = None
    for _ in range(12):
        response = api.kernels_list_with_response(mine=True, user='lotus30', page_size=100,
                                                  page_token=token)
        require(response is not None, 'Own kernel inventory unavailable')
        require(not any(x.ref.removeprefix('/code/') == KERNEL for x in response.kernels or []),
                'Existing target; no resubmit')
        token = response.next_page_token
        if not token:
            break
    else:
        raise ValueError('Own kernel inventory incomplete')
    req = _request(frozen, gpu=gpu)
    op = STATE / 'save'
    op.mkdir(exist_ok=False)
    save(op / 'INTENT.json', dict(frozen_sha256=file_sha(STATE / 'FROZEN.json'), ref=KERNEL,
                                  automatic_replay=False,
                                  provider_admission='PROVIDER_ADMISSION_PENDING',
                                  allocated=False))
    save(op / 'REQUEST.json', req.to_dict())
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    try:
        with api.build_kaggle_client() as client, single_save_transport(client):
            raw = client.kernels.kernels_api_client.save_kernel(req).to_dict()
        save(op / 'RESPONSE.json', raw)
    except BaseException as error:
        save(op / 'ERROR.json', dict(status='UNKNOWN_NO_REPLAY', error_type=type(error).__name__))
        raise
    require(type(raw.get('kernelId')) is int and raw.get('versionNumber') == 1 and
            raw.get('ref', '').removeprefix('/code/') == KERNEL,
            'Actual save identity unexpected; reconcile only')
    save(op / 'SUBMISSION.json', dict(kernel_id=raw['kernelId'], version=1, ref=KERNEL))
    return dict(status='SAVE_RETURNED_ALLOCATION_NOT_INFERRED', ref=KERNEL,
                provider_admission='AWAIT_ORIGINAL_SESSION_STATUS',
                kernel_id=raw['kernelId'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'publish-input', 'reconcile-input',
                                       'grant', 'publish-grant', 'reconcile-grant',
                                       'quota', 'freeze', 'host-prepare', 'host-launch',
                                       'host-observe', 'submit'])
    p.add_argument('--quota-path', type=Path, default=STATE / 'QUOTA001.json')
    p.add_argument('--audit-path', type=Path, default=STATE / 'GRANT_ACCESS_AUDIT.json')
    a = p.parse_args()
    if a.command == 'prepare':
        result = prepare()
    elif a.command == 'grant':
        result = stage_grant(a.audit_path)
    elif a.command == 'quota':
        result = quota(a.quota_path)
    elif a.command == 'freeze':
        result = freeze(a.quota_path)
    elif a.command == 'host-prepare':
        result = host_prepare()
    elif a.command == 'host-launch':
        result = host_launch()
    elif a.command == 'host-observe':
        result = host_observe()
    else:
        from research.kaggle_adapter_20261024.account import authenticated_api
        api = authenticated_api()
        result = {'publish-input': publish_input, 'reconcile-input': reconcile_input,
                  'publish-grant': publish_grant, 'reconcile-grant': reconcile_grant,
                  'submit': submit}[a.command](api)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
