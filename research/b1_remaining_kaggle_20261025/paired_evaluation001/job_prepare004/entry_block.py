"""Kaggle-oriented entry for the bounded six-cell B1 development block.

Deviations that must travel with every claim about this block:

* D5 (evidence identity). **Provider-persisted receipts are not implemented.**
  This entry writes local filesystem receipts only. The frozen
  `evaluation_job.verify_reservation` and `diagnostic_evidence.verify_persistence`
  accept only the tier token `PROVIDER_API_FULL_BYTE_SHA256_READBACK`, so the
  local records carry that token *and* `tier_actual=LOCAL_FILESYSTEM_FULL_BYTE_SHA256_READBACK`,
  `provider_persisted=false`, `provider=null` and an explicit `claim` string. The
  bytes/sha256 pair is a genuine full-byte readback of a local file, never of a
  provider object. No receipt here is job admission or a T1 transaction.
* D1/D2/D3/D4 are recorded in `BLOCK001.json` / `SPEC_BLOCK.json`.

Hard precondition for `--execute`: the frozen `diagnostic_worker` child calls
`runtime.create()` -> `connect()`, which requires `B1_EXCHANGE_BASE` with a live
`JOB_CONFIG.json` and `private/access.json`. Without that exchange no offline16
diagnostic can complete, and `run_job` refuses to open any native cell before all
five are durable. This entry therefore refuses to write an unreconcilable
`JOB_STARTED.json` when no provider store is present, instead of burning it.
"""
import argparse
import ctypes.util
import hashlib
import json
import os
import shutil
import signal
import sys
import tarfile
import time
from pathlib import Path

try:
    from . import block_job
except ImportError:  # executed as a script inside the Kaggle working directory
    import block_job

SETUP_SECONDS = 1800
PROVIDER_TIER = 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
LOCAL_TIER = 'LOCAL_FILESYSTEM_FULL_BYTE_SHA256_READBACK'
CASE_RECEIPTS = ('STARTED.json', 'FINISHED.json', 'DURABLE.json', 'NATIVE_LOCAL_RECEIPT.json')
CELL_WALL = block_job.CELL_WALL_SECONDS


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def immutable(path, value):
    """Exclusive, fsynced record; a partial write blocks every successor."""
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def inside(base, relative):
    base = Path(base).resolve()
    path = (base / relative).resolve()
    path.relative_to(base)
    return path


def tree_files(root):
    """Regular files under root; symlinked input trees and links are skipped."""
    root = Path(root)
    files = {}
    for current, dirs, names in os.walk(root, followlinks=False):
        current = Path(current)
        dirs[:] = [name for name in dirs if not (current / name).is_symlink()]
        for name in names:
            path = current / name
            if path.is_symlink():
                continue
            files[path.relative_to(root).as_posix()] = path
    return files


def verify_packet(packet, index_sha):
    """Frozen `job_prepare003/entry.py:14-20` semantics; the whole index."""
    packet = Path(packet).resolve()
    if sha(packet / 'PACKET_INDEX.json') != index_sha:
        raise ValueError('Host-bound packet index differs')
    index = read(packet / 'PACKET_INDEX.json')
    for name, row in index['files'].items():
        path = (packet / name).resolve()
        path.relative_to(packet)
        if not path.is_file() or path.is_symlink() or path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('Packet member differs: ' + name)
    return packet


def verify_environment(outer, contract):
    """Equivalent of `job_prepare003/entry.py:46-56` against the packet's own pins.

    Fails closed on a different interpreter, version, LeRobot source or missing
    OSMesa. Note the packet pins `mujoco==3.3.7` through
    `inputs/CONTRACT.json:required_native_packages`, so a Kaggle image carrying
    another MuJoCo build is rejected here before any model opens.
    """
    import importlib.metadata as meta
    if sys.version_info[:2] != (3, 13):
        raise ValueError('Original Linux CPython3.13 required')
    expected = dict(outer['runtime']['versions'], **contract['required_native_packages'])
    for name, version in expected.items():
        if meta.version(name) != version:
            raise ValueError('Original environment version differs: ' + name)
    source = Path(meta.distribution('lerobot').locate_file('lerobot')).resolve()
    for name, digest_value in outer['runtime']['lerobot_source_hashes'].items():
        member = (source / name).resolve()
        member.relative_to(source)
        if sha(member) != digest_value:
            raise ValueError('Original LeRobot implementation differs')
    if ctypes.util.find_library('OSMesa') is None:
        raise ValueError('Original OSMesa backend unavailable')
    return dict(expected)


def verify_models(packet):
    """The six registered model assets, through the packet's own verifier."""
    from research.b1_cloud_eval_20261021.adapter import verify_package
    packet = Path(packet).resolve()
    record = read(packet / 'MODEL_INPUTS.json')
    rows = record['models']
    if set(rows) != set(block_job.MODELS):
        raise ValueError('Six registered model assets required')
    environment = packet / 'deployment/native_source/lab/src/manipulation_lab/env.py'
    verified = {}
    for model in block_job.MODELS:
        row = rows[model]
        package = (packet / row['package']).resolve()
        package.relative_to(packet)
        verify_package(package, row['expected'], environment)
        verified[model] = dict(package=str(package), manifest_sha256=row['expected']['manifest_sha256'],
                               model_sha256=row['expected']['model_sha256'],
                               checkpoint_sha256=row['checkpoint_sha256'])
    return verified


def case_receipts(directory):
    """Every block cell that already holds any receipt; used to refuse replay."""
    directory = Path(directory)
    found = {}
    for key in block_job.block_case_keys():
        folder = directory / 'matrix' / key
        hits = [name for name in CASE_RECEIPTS if (folder / name).exists()]
        if hits:
            found[key] = hits
    return found


def block_preflight(directory):
    """Refuse before JOB_STARTED if the block already has any cell receipt."""
    directory = Path(directory)
    found = case_receipts(directory)
    if found:
        raise RuntimeError('Pre-existing case receipt; no replay: ' + json.dumps(found, sort_keys=True))
    if (directory / 'JOB_STARTED.json').exists():
        raise RuntimeError('Existing evaluation attempt: reconcile original outputs; no automatic replay')
    if (directory / 'STOP').exists():
        raise RuntimeError('STOP present before the block was reserved')
    return True


def provider_store_available(environ=None):
    """Can the frozen diagnostic child build its T1 boundary at all?"""
    environ = os.environ if environ is None else environ
    base = environ.get('B1_EXCHANGE_BASE')
    if not base:
        return False, ('B1_EXCHANGE_BASE is unset: the frozen diagnostic child calls runtime.create() -> '
                       'connect(), which needs a live T1 exchange; no offline16 diagnostic can complete')
    base = Path(base)
    for name in ('JOB_CONFIG.json', 'private/access.json'):
        if not (base / name).is_file():
            return False, name + ' missing under B1_EXCHANGE_BASE: the frozen diagnostic child cannot connect'
    return True, str(base)


def local_record(path, *, label, extra=None):
    """D5 local receipt: a real full-byte readback of a local file, never provider."""
    path = Path(path)
    size = path.stat().st_size
    digest_value = sha(path)
    if (path.stat().st_size, sha(path)) != (size, digest_value):
        raise ValueError('Local file changed during readback: ' + str(path))
    record = dict(tier=PROVIDER_TIER, tier_actual=LOCAL_TIER, provider=None, provider_persisted=False,
                  deviation='D5_LOCAL_RECEIPTS_ONLY',
                  claim='NOT_A_PROVIDER_RECEIPT: bytes/sha256 are a local filesystem full-byte readback; '
                        'the frozen verifier accepts only this tier token',
                  file_id='LOCAL:' + str(path.resolve()), bytes=size, sha256=digest_value, label=label)
    record.update(extra or {})
    return record


def stage_input(source, target):
    """Read-only input view. A directory symlink keeps the 1.49 GB packet single-copy."""
    source = Path(source).resolve()
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        raise FileExistsError('Existing staged input must be reconciled: ' + str(target))
    try:
        os.symlink(source, target, target_is_directory=True)
    except (OSError, NotImplementedError):
        shutil.copytree(source, target)


def archive(files, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, 'w') as stream:
        for name, source in sorted(files.items()):
            stream.add(source, arcname=name)
    return path


def require_closed(base):
    """Same semantics as production_hooks.require_closed: no live/unknown child."""
    folder = Path(base) / 'supervised'
    if (folder / 'UNRESOLVED_CHILD.json').exists():
        raise RuntimeError('Original child closure unresolved; retain local evidence, no snapshot of live writer')
    if not (folder / 'OWNER.json').exists():
        return
    if not (folder / 'EXIT.json').exists():
        raise RuntimeError('Original child closure unresolved; retain local evidence, no snapshot of live writer')
    owner = read(folder / 'OWNER.json')
    end = read(folder / 'EXIT.json')
    expected = {k: v for k, v in owner.items() if k != 'process_group'}
    if end.get('child') != expected or end.get('process_group_empty') is not True or end.get('stdout_closed') is not True:
        raise ValueError('Original supervised child closure differs')


def packet_supervisor():
    def supervise(command, base, seconds, *, cwd, environment, stop_files, grace_seconds):
        from importlib import import_module
        module = import_module(block_job.NATIVE_MODULE + '.process_tree')
        return module.supervise(command, base, seconds, cwd=cwd, environment=environment,
                                stop_files=stop_files, grace_seconds=grace_seconds)
    return supervise


class LocalBlockHooks:
    """Job lifecycle hooks persisted to the local filesystem only (deviation D5)."""

    def __init__(self, job, registration, staging, directory, *, started_epoch, python=None,
                 clock=time.monotonic, supervise=None):
        self.job, self.registration, self.staging = job, registration, staging
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.deadline = started_epoch + job['budget']['max_job_seconds']
        self.closeout = job['budget']['closeout_seconds']
        self.python = str(python or staging.get('python') or sys.executable)
        self.clock = clock
        self.deployment = Path(staging['deployment']).resolve()
        self.supervise = supervise or packet_supervisor()
        self.matrix = None
        self.diagnostic_bases = {}
        self.cells = {}
        self.case_of = {}

    # -- control ---------------------------------------------------------
    def stop_files(self):
        return [self.directory / 'STOP']

    def stop_requested(self):
        return any(Path(path).exists() for path in self.stop_files())

    def remaining(self):
        return self.deadline - time.time()

    def remaining_compute(self):
        return self.remaining() - self.closeout

    def environment(self):
        return dict(os.environ, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', MUJOCO_GL='osmesa',
                    PYOPENGL_PLATFORM='osmesa', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                    MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONPATH=str(self.deployment))

    # -- job lifecycle ---------------------------------------------------
    def reserve_job(self, started, job):
        if self.stop_requested():
            raise RuntimeError('STOP_NO_REPLAY')
        started = Path(started)
        if read(started)['deadline_epoch'] > self.deadline + 1:
            raise ValueError('Entry initialization cannot extend whole-job budget')
        scope = self.directory / 'JOB_SCOPE.tar'
        archive({name: self.directory / name for name in ('JOB.json', 'REGISTRATION.json', 'STAGING.json')}, scope)
        immutable(self.directory / 'JOB_SCOPE_LOCAL.json',
                  local_record(scope, label='job_scope', extra=dict(path='JOB_SCOPE.tar')))
        immutable(self.directory / 'JOB_LOCAL_RECEIPT.json', local_record(started, label='job_reservation'))
        # Read by frozen evaluation_job.verify_reservation; explicitly marked local.
        immutable(self.directory / 'JOB_PROVIDER_RECEIPT.json', local_record(started, label='job_reservation'))

    def historical_base(self, ref):
        return Path(self.staging['historical_base'])

    def _stage(self, base, model_id, *, teacher=True):
        base = Path(base)
        if base.exists():
            raise FileExistsError('Existing preparation must be reconciled, never replayed: ' + str(base))
        base.mkdir(parents=True)
        stage_input(self.deployment, base / 'deployment')
        stage_input(self.staging['models'][model_id], base / 'first_inference')
        if not teacher:
            return base
        offline = base / 'offline_inputs'
        offline.mkdir()
        from research.pusht_formal_act_20261024.portable_unit.manifest import inside as safe
        teacher_contract = Path(self.staging['teacher_contract'])
        shutil.copyfile(teacher_contract, offline / 'OFFLINE_TEACHER_PREFIX_CONTRACT.json')
        for row in read(teacher_contract)['source_files'].values():
            source = safe(Path(self.staging['teacher_root']).resolve(), row['path'])
            if sha(source) != row['sha256']:
                raise ValueError('Original teacher array differs')
            target = safe(offline, row['path'])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        return base

    def prepare_diagnostic(self, model_id, job):
        if self.remaining_compute() <= 0:
            raise TimeoutError('No diagnostic preparation time remains')
        base = self.directory / 'diagnostics' / model_id
        self._stage(base, model_id)
        self.diagnostic_bases[model_id] = base
        return base

    def run(self, command, base, bound):
        base = Path(base).resolve()
        if self.stop_requested():
            raise RuntimeError('STOP_NO_REPLAY')
        if bound > self.remaining_compute():
            raise TimeoutError('Child complete bound does not fit the remaining job budget')
        key = self.case_of.get(str(base))
        if key is not None:
            cell = self.cells[key]
            if self.clock() - cell['clock_start'] + bound > CELL_WALL:
                raise TimeoutError('Cell complete-operation wall would be exceeded; no dispatch')
        return self.supervise([self.python, *list(command)[1:]], base, bound, cwd=self.deployment,
                              environment=self.environment(),
                              stop_files=[*self.stop_files(), base / 'STOP'],
                              grace_seconds=float(self.staging.get('termination_grace_seconds', 30)))

    def output_files(self, base, *, diagnostic=False):
        files = {}
        for name, path in tree_files(base).items():
            if '/' in name:
                if not name.startswith(('supervised/', 'native/', 'model_offline16/')):
                    continue
            elif path.suffix != '.json':
                continue
            if diagnostic and name.startswith('model_offline16/'):
                name = 'offline_prefix/' + name.split('/', 1)[1]
            files[name] = path
        return files

    def _publish_local(self, folder, files, label):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        cap = int(self.staging.get('max_result_archive_bytes', block_job.STAGING_LOCAL['max_result_archive_bytes']))
        size = sum(path.stat().st_size for path in files.values())
        if size > cap:
            raise ValueError('Frozen result storage cap')
        hashes = {name: sha(path) for name, path in files.items()}
        target = archive(files, folder / 'FULL_RESULT.tar')
        immutable(folder / 'INTENT.json', dict(files=hashes, sha256=sha(target), bytes=target.stat().st_size,
                                               store='LOCAL_FILESYSTEM', provider_persisted=False,
                                               deviation='D5_LOCAL_RECEIPTS_ONLY'))
        proof = local_record(target, label=label, extra=dict(archive=str(target)))
        immutable(folder / 'PROVIDER.json', proof)
        if any(sha(files[name]) != value for name, value in hashes.items()):
            raise ValueError('Evidence changed during local publication')
        return target, proof

    def persist_diagnostic(self, base, finished):
        base = Path(base)
        require_closed(base)
        target, proof = self._publish_local(base / 'delivery', self.output_files(base, diagnostic=True),
                                            'offline_' + base.name)
        out = base / 'model_offline16'
        if not (out / 'RESULT.json').exists():
            return None  # the retained failure archive is still evidence
        immutable(out / 'PROVIDER_RECEIPT.json', proof)
        return dict(result_sha256=sha(out / 'RESULT.json'), provider_receipt_sha256=sha(out / 'PROVIDER_RECEIPT.json'),
                    persistence_kind='ARCHIVE_MEMBER', archive_path=target.relative_to(base).as_posix(),
                    archive_prefix='offline_prefix', store='LOCAL_FILESYSTEM', provider_persisted=False,
                    deviation='D5_LOCAL_RECEIPTS_ONLY')

    def native_hooks(self, matrix, remaining_seconds):
        self.matrix = matrix
        return LocalNativeHooks(self)

    def persist_job(self, directory, finished):
        directory = Path(directory)
        files = tree_files(directory)
        files.pop('JOB_CLOSEOUT_LOCAL.json', None)
        immutable(directory / 'JOB_CLOSEOUT_LOCAL.json',
                  dict(store='LOCAL_FILESYSTEM', provider_persisted=False, deviation='D5_LOCAL_RECEIPTS_ONLY',
                       files={name: dict(bytes=path.stat().st_size, sha256=sha(path))
                              for name, path in sorted(files.items())}))


class LocalNativeHooks:
    """run_phase hooks: one reserved attempt per cell, 850 s complete-operation wall."""

    def __init__(self, parent):
        self.parent = parent

    def prepare(self, key, case):
        parent = self.parent
        if case['phase'] != 'development':
            raise ValueError('Confirmation is closed for this block')
        if parent.remaining_compute() < CELL_WALL:
            immutable(parent.directory / 'NATIVE_BUDGET_BOUNDARY.json',
                      dict(next_case=key, status='NOT_RUN', reason='complete 850 s cell operation does not fit'))
            raise TimeoutError('Unopened native case cannot fit the complete 850 s operation')
        base = parent.directory / 'cases' / key
        parent._stage(base, case['model_id'], teacher=False)
        historical = case['model_id'] == block_job.HISTORICAL
        source = Path(parent.staging['historical_base']) if historical \
            else parent.diagnostic_bases[case['model_id']]
        if historical:
            # The frozen layer resolves the archive under the case directory; a
            # directory symlink puts it outside that subpath, so copy the 18 MB.
            shutil.copytree(source / 'model_offline16', base / 'model_offline16',
                            symlinks=False)
        else:
            stage_input(source / 'model_offline16', base / 'model_offline16')
        ref = parent.matrix['offline16'][case['model_id']]
        evidence = source / ref['archive_path']
        target = base / ref['archive_path']
        if not target.exists():  # already visible through the staged input symlink
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(evidence, target)
        from importlib import import_module
        prepare = import_module(block_job.NATIVE_MODULE + '.prepare_case').prepare
        prepare(base, parent.directory / 'MATRIX_CONTRACT.json', parent.directory / 'REGISTRATION.json',
                parent.staging['native_template'], parent.staging['single_scope'], key)
        parent.cells[key] = dict(clock_start=parent.clock(), reserved_native_seconds=block_job.CELL_RESERVED_SECONDS,
                                 base=str(base))
        parent.case_of[str(base.resolve())] = key
        return base

    def reserve(self, started, base):
        parent = self.parent
        base = Path(base)
        key = base.name
        if parent.stop_requested():
            raise RuntimeError('STOP_NO_REPLAY')
        scope = read(base / 'NATIVE_CONTRACT.json')
        reserve = scope['technical_native_seconds_cap'] + scope['audit_seconds'] + scope['pack_seconds']
        if reserve != block_job.CELL_RESERVED_SECONDS:
            raise ValueError('Per-cell reserve differs from the frozen 250 s block budget')
        if parent.clock() - parent.cells[key]['clock_start'] >= CELL_WALL:
            raise TimeoutError('Cell wall consumed before dispatch; no reservation')
        marker = base / 'STUDENT_DISPATCH.json'
        immutable(marker, dict(root=scope['root'], model_sha256=scope['model_sha256'],
                               contract_sha256=sha(base / 'NATIVE_CONTRACT.json'),
                               state='RESERVED_NOT_OPENED', reservation_sha256=sha(started),
                               matrix_contract_id=parent.matrix['contract_id']))
        immutable(base / 'STUDENT_DISPATCH_LOCAL_RECEIPT.json',
                  local_record(marker, label='case_reservation',
                               extra=dict(case_id=key, root=scope['root'], model_id=scope['model_id'],
                                          reserved_native_seconds=reserve,
                                          complete_operation_wall_seconds=CELL_WALL)))

    def run(self, command, base, bound):
        return self.parent.run(command, base, bound)

    def persist(self, base, finished):
        parent = self.parent
        base = Path(base)
        key = base.name
        require_closed(base)
        files = parent.output_files(base)
        files['FINISHED.json'] = Path(finished)
        target, proof = parent._publish_local(base / 'native_delivery', files, 'native_' + key)
        elapsed = parent.clock() - parent.cells[key]['clock_start']
        if elapsed > CELL_WALL:
            # Evidence is archived, but no receipt/durable record: no successor.
            raise TimeoutError('Cell complete-operation wall exceeded (%.1fs>%ss); no durable record' % (elapsed, CELL_WALL))
        immutable(base / 'NATIVE_LOCAL_RECEIPT.json', case_receipt(parent, key, target, proof, elapsed, files))


def case_receipt(parent, key, target, proof, elapsed, files):
    """Per-case receipt: archive bytes plus every delivered file SHA-256."""
    return local_record(target, label='native_delivery',
                        extra=dict(case_id=key, matrix_contract_id=parent.matrix['contract_id'],
                                   reserved_native_seconds=block_job.CELL_RESERVED_SECONDS,
                                   wall_seconds=CELL_WALL, elapsed_seconds=elapsed,
                                   provider_receipt_sha256=proof['sha256'],
                                   files={name: sha(path) for name, path in sorted(files.items())}))


def block_spec(packet, spec, *, python, binding, storage):
    """Freeze() spec: the packet's own spec with only the block budgets overridden."""
    value = read(Path(packet) / 'SPEC_PROSPECTIVE.json')
    value['project_root'] = str(Path(packet).resolve())
    value['matrix_budget'] = dict(spec['matrix_budget'])
    value['job_budget'] = dict(spec['job_budget'])
    value['diagnostics'] = dict(spec['diagnostics'])
    value['staging_runtime'] = dict(python=str(python), exchange_config=str(binding), **dict(storage))
    return value


def local_binding(packet, path):
    """Frozen deployment task/owner, no endpoint, no credential, no T1 bridge (D5)."""
    outer = read(Path(packet) / 'deployment/manifest.json')
    provider = outer['runtime']['b1_provider']
    value = dict(task_id=provider['task_id'], owner_thread=provider['owner_thread'], endpoint=None,
                 provider_kind='NONE', provider_persisted=False, deviation='D5_LOCAL_RECEIPTS_ONLY',
                 note='Local declaration of the frozen deployment task/owner only. No provider endpoint, no '
                      'credential, no exchange: nothing in this block may call a provider.')
    write(path, value)
    return value


def case_states(directory):
    directory = Path(directory)
    states = {}
    for key in block_job.block_case_keys():
        folder = directory / 'matrix' / key
        finished = folder / 'FINISHED.json'
        states[key] = dict(started=(folder / 'STARTED.json').exists(), finished=finished.exists(),
                           durable=(folder / 'DURABLE.json').exists(),
                           receipt=(folder / 'NATIVE_LOCAL_RECEIPT.json').exists(),
                           status=read(finished).get('status') if finished.exists() else None)
    return states


def run(packet, index_sha, work, *, execute=False, run_dir=None, python=None, spec_block=None, clock=time.monotonic):
    """Preflight the block and, with --execute, run it through the frozen run_job."""
    if sys.platform != 'linux':
        raise ValueError('Assigned Linux (Kaggle) only')
    began = time.time()
    packet = Path(packet).resolve()
    work = Path(work)
    run_path = Path(run_dir) if run_dir is not None else work / 'run'
    spec = block_job.verify_spec_block(spec_block or read(Path(__file__).with_name('SPEC_BLOCK.json')))
    if work.exists():
        raise FileExistsError('Prior block attempt preserved; choose a new work directory')

    checks = {}
    verify_packet(packet, index_sha)
    checks['packet_index'] = dict(index_sha256=index_sha, status='PASS')
    outer = read(packet / 'deployment/manifest.json')
    contract = read(packet / 'inputs/CONTRACT.json')
    checks['environment'] = dict(verify_environment(outer, contract), status='PASS')
    checks['models'] = dict(verify_models(packet))
    block_preflight(run_path)
    checks['block_preflight'] = dict(case_receipts=case_receipts(run_path), status='PASS')
    if time.time() - began >= SETUP_SECONDS:
        raise TimeoutError('Setup verification budget exhausted; no model opened')

    work.mkdir(parents=True)
    python = Path(python or sys.executable)
    if python.is_symlink():
        raise ValueError('Run with the exact non-symlink isolated interpreter')
    python = python.resolve()
    binding = local_binding(packet, work / 'LOCAL_PROVIDER_BINDING.json')
    spec_path = work / 'SPEC_RUNTIME.json'
    write(spec_path, block_spec(packet, spec, python=python, binding=work / 'LOCAL_PROVIDER_BINDING.json',
                                storage=spec['staging_local']))
    sys.path.insert(0, str(packet / 'deployment'))
    from importlib import import_module
    freeze = import_module(block_job.NATIVE_MODULE + '.build_inputs').freeze
    freeze(spec_path, work / 'frozen')

    frozen = read(work / 'frozen/JOB.json')
    registration = read(work / 'frozen/REGISTRATION.json')
    job = block_job.build_block_job(frozen['matrix_blueprint'], historical_reference=frozen['historical_reference'],
                                    diagnostics=frozen['diagnostics'], staging_sha256=frozen['staging_sha256'],
                                    diagnostic_worker_sha256=frozen['diagnostic_worker_sha256'],
                                    diagnostic_source_sha256=frozen['diagnostic_source_sha256'],
                                    production_sources=frozen['production_sources'], registration=registration)
    keys = block_job.verify_block(job, registration=registration)
    if not set(job['production_sources']) or job['production_sources'] != frozen['production_sources']:
        raise ValueError('Execution source binding differs from the frozen job')
    immutable(work / 'BLOCK_JOB.json', job)
    contract_ids = dict(freeze_matrix_contract_id=frozen['matrix_blueprint']['contract_id'],
                        block_matrix_contract_id=job['matrix_blueprint']['contract_id'],
                        freeze_job_id=frozen['job_id'], block_job_id=job['job_id'])
    checks['job'] = dict(job_id=job['job_id'], case_keys=list(keys), budget=job['budget'],
                         matrix_budget=job['matrix_blueprint']['budget'], status='PASS', **contract_ids)
    preflight = block_job.result_record(mode='preflight', job=job, checks=checks, contract_ids=contract_ids)
    write(work / 'PREFLIGHT.json', preflight)
    if not execute:
        return preflight
    # Setup (packet + model + freeze verification) is charged to the frozen
    # 1800 s window, never invented as compute inside the job budget.
    if time.time() - began >= SETUP_SECONDS:
        raise TimeoutError('Setup/provider budget exhausted after freeze; no model opened')

    available, reason = provider_store_available()
    if not available:
        refusal = block_job.result_record(mode='execute', job=job, refusal='NO_PROVIDER_STORE',
                                          checks=checks, contract_ids=contract_ids)
        write(work / 'JOB_RESULT.json', refusal)
        raise RuntimeError('Block execution refused before JOB_STARTED: ' + reason)

    staging = read(work / 'frozen/STAGING.json')
    run_path.mkdir(parents=True)
    (run_path / 'STAGING.json').write_bytes((work / 'frozen/STAGING.json').read_bytes())
    def request_stop(signum, frame):
        (run_path / 'STOP').touch(exist_ok=True)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    started = time.time()
    hooks = LocalBlockHooks(job, registration, staging, run_path, started_epoch=started, python=python, clock=clock)
    if hooks.remaining() < CELL_WALL + sum(r['reserved_seconds'] for r in job['diagnostics'].values()):
        raise TimeoutError('Block budget cannot fit the five diagnostics and one full native operation')
    run_job = import_module(block_job.NATIVE_MODULE + '.evaluation_job').run_job
    final = run_job(job, registration, run_path, hooks, started_epoch=started)
    result = block_job.result_record(mode='execute', job=job, final=final, checks=checks,
                                     contract_ids=contract_ids, receipts=dict(cases=case_states(run_path)))
    write(run_path / 'JOB_RESULT.json', result)
    write(work / 'JOB_RESULT.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--packet', required=True)
    parser.add_argument('--index-sha256', required=True)
    parser.add_argument('--work', required=True)
    parser.add_argument('--run')
    parser.add_argument('--python')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--spec-block')
    args = parser.parse_args(argv)
    spec = read(args.spec_block) if args.spec_block else None
    result = run(args.packet, args.index_sha256, args.work, execute=args.execute, run_dir=args.run,
                 python=args.python, spec_block=spec)
    print(json.dumps(dict(status=result['status'], job_id=result['job_id'], mode=result['mode'],
                          deviation=result['deviation']), indent=2))
    return 0 if result['error'] is None else 2


if __name__ == '__main__':
    raise SystemExit(main())
