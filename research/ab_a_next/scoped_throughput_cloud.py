"""Run and archive the bounded offline Kaggle T4 engineering profile."""

import hashlib
import json
from pathlib import Path
import shutil
import signal
import tarfile
import tempfile
import time

from qualification_process import publish, read, require, sha, spawn


RUN = 'ab_a_next_a2_scoped_throughput_20261116_001'
REF = 'lotus30/doastra-ab-a-a2-scoped-throughput-20261116-001'
RUN_REFS = {RUN[:-1]+str(n): REF[:-1]+str(n) for n in (1,2,3,4)}
ACTIVE_SECONDS = 3300
FINALIZATION_SECONDS = 120
LEASE_SECONDS = 3600
EVIDENCE_CAP = 64*1024**2
LIMITS = dict(controls=5516, physics_steps=275800, resets=2, renders=5524, restores=6,
              active_queries=920, shadow_queries=0, optimizer_updates=0, capture_controls=242,
              branch_controls=5274, initial_controls=0)
BRANCH_LIMITS = dict(LIMITS, controls=5996, physics_steps=299800, renders=6004,
                     active_queries=1000, capture_controls=2, branch_controls=5994)


def binding(spec):
    unsigned = {key: value for key, value in spec.items() if key != 'binding'}
    return hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def validate(spec):
    branch_probe = spec['run_id'] == RUN[:-1]+'4'
    limits, order, cut = (BRANCH_LIMITS,318,1) if branch_probe else (LIMITS,319,121)
    require(spec['binding'] == binding(spec) and spec['run_id'] in RUN_REFS
            and spec['mode'] == 'SCOPED_A2_THROUGHPUT_ENGINEERING' and spec['scope_id'] == 'AB11.12-A2-SCOPED-001'
            and spec['head_order'] == [6101,6102]
            and spec['arm_order'] == ['COMPLETE_OLD_TAIL','COMPLETE_NEW_PREFIX','NEW_FIRST_ACTION_ONLY']
            and spec['active_seconds'] == ACTIVE_SECONDS and spec['finalization_seconds'] == FINALIZATION_SECONDS
            and spec['min_free_bytes'] == 12*1024**3 and spec['evidence_cap_bytes'] == EVIDENCE_CAP
            and spec['limits'] == limits and spec['engineering_root']['order'] == order
            and spec.get('cut_control',121) == cut
            and spec['action_bounds_m'] == [[.075,-.17],[.39,.17]] and spec['automatic_replay'] is False
            and spec['formal_A2_execution_enabled'] is False, 'Exact bounded engineering scope differs')


def file_pin(path):
    return dict(name=path.name, bytes=path.stat().st_size, sha256=sha(path))


def verify_root(spec):
    from a02_cloud_native import exact_file

    pin = spec['candidate_archive']
    source = exact_file(Path('/kaggle/input'), pin['name'], pin['sha256'])
    require(source.stat().st_size == pin['bytes'], 'Candidate source archive size differs')
    member = spec['candidate_precheck']
    with tarfile.open(source, 'r:gz') as archive:
        entry = archive.getmember(member['name'])
        require(entry.isfile() and entry.size == member['bytes'] <= 128*1024, 'Candidate precheck size differs')
        with archive.extractfile(entry) as stream:
            body = stream.read(member['bytes']+1)
    require(len(body) == member['bytes'] and hashlib.sha256(body).hexdigest() == member['sha256'],
            'Candidate precheck SHA differs')
    rows = [json.loads(line) for line in body.splitlines()]
    root = spec['engineering_root']
    slot = rows[root['order']]
    require(len(rows) == 320 and slot['status'] == 'SCOPED_TECHNICAL_PRECHECK_CLEAR_NOT_ADMITTED'
            and all(slot[key] == value for key, value in root.items()), 'Reserved candidate row differs')
    return dict(archive=pin, precheck=member, engineering_root=root, excluded_from_formal_pool=True)


def assemble(work, process, spec, result, compute):
    pack_started = time.monotonic()
    manifest = []
    process_archive = work/'PROCESS.tar.gz'
    with tarfile.open(process_archive, 'x:gz') as tar:
        for path in sorted(process.rglob('*')):
            require(not path.is_symlink(), 'Process evidence cannot contain symlinks')
            if path.is_file():
                name = path.relative_to(process).as_posix()
                manifest.append(dict(file_pin(path), name=name))
                tar.add(path, arcname=name, recursive=False)
    require(len(manifest) <= spec.get('process_member_cap',96)
            and sum(row['bytes'] for row in manifest) <= spec['evidence_cap_bytes'],
            'Process evidence exceeds archive scope')
    process_pin = file_pin(process_archive)
    result.update(process_pack_seconds=time.monotonic()-pack_started, process_archive=process_pin)
    publish(work/'PROCESS_MANIFEST.json', dict(process_archive=process_pin, files=manifest))
    publish(work/'THROUGHPUT_RESULT.json', result)
    publish(work/'COMPUTE.json', compute)
    members = ('INPUTS.json', 'SOURCES.xz', 'scoped_throughput_cloud.py', 'THROUGHPUT_RESULT.json',
               'PROCESS.tar.gz', 'PROCESS_MANIFEST.json', 'COMPUTE.json')
    publish(work/'MANIFEST.json', dict(files=[file_pin(work/name) for name in members]))
    pending = work.parent/(spec['run_id']+'.tar.gz')
    with tarfile.open(pending, 'x:gz') as tar:
        for name in (*members, 'MANIFEST.json'):
            tar.add(work/name, arcname=name, recursive=False)
    digest = sha(pending)
    final = work.parent/f"doastra_{spec['run_id']}_{digest[:16]}.tar.gz"
    pending.rename(final)
    publish(work.parent/'THROUGHPUT_RESULT.json', result)
    publish(work.parent/'AUDIT_COMPUTE_RECEIPT.json', dict(compute, archive=file_pin(final), durable_accepted=False))


def cloud_job(spec, work, source, *, validator=validate, worker_module='scoped_throughput_worker',
              root_verifier=verify_root, result_transform=None):
    import a02_cloud_runtime as runtime
    from a02_cloud_native import exact_file
    from a02_interface_cloud import stage_inputs, verify_modules
    from native_live_cloud import require_worker_storage

    validator(spec)
    run_id = spec['run_id']
    working = Path('/kaggle/working')
    require(Path.cwd().resolve() == working and not (working/'STOP').exists()
            and shutil.disk_usage(working).free >= spec['min_free_bytes'], 'Cloud STOP or disk reserve preflight failed')
    process = work/'process'
    process.mkdir()
    start = time.monotonic()
    deadline = start + spec['active_seconds'] - 45
    worker = failure = setup_seconds = None
    stage = 'inputs'

    def timeout(*unused):
        raise TimeoutError('Frozen active deadline reached')

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(spec['active_seconds'])
    try:
        verify_modules(source, spec['modules'])
        publish(process/'SOURCE_ROOT_VERIFIED.json', root_verifier(spec))
        stage = 'setup'
        with tempfile.TemporaryDirectory(prefix='scoped-a2-throughput-') as scratch:
            scratch = Path(scratch)
            if run_id != RUN:
                from scoped_throughput_inputs import setup_with_packet_manifest
                python, env, scene_root, teacher, _ = setup_with_packet_manifest(runtime, spec['runtime'], scratch)
            else:
                python, env, scene_root, teacher, _ = runtime.setup(spec['runtime'], scratch)
            if 'input_source_contexts' in spec:
                from native_input_staging import stage_inputs
            processors, heads = stage_inputs(spec, Path('/kaggle/input'), scratch, teacher)
            if (scratch/'HEADS_SOURCE_RESOLUTION.json').is_file():
                shutil.copyfile(scratch/'HEADS_SOURCE_RESOLUTION.json', process/'HEADS_SOURCE_RESOLUTION.json')
            scene_pin, environment_pin = (spec['runtime']['native_paths'][name] for name in ('scene','env'))
            scene = exact_file(scene_root, scene_pin['name'], scene_pin['sha256'])
            env_source = exact_file(scene_root, environment_pin['name'], environment_pin['sha256']).parent
            library = Path('/usr/local/nvidia/lib64/libEGL_nvidia.so.0')
            require(library.is_file(), 'Pinned NVIDIA EGL library unavailable')
            icd = process/'NVIDIA_EGL.json'
            publish(icd, dict(file_format_version='1.0.0', ICD=dict(library_path=str(library))))
            env = {k: v for k, v in env.items() if not k.startswith(('PYTHON','KAGGLE','DOASTRA')) and k != 'LD_PRELOAD'}
            env['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(icd)
            require_worker_storage(process, scratch, spec['min_free_bytes'])
            setup_seconds = time.monotonic()-start
            bound = dict(spec, scene=str(scene), env_source=str(env_source), processors=str(processors), heads=str(heads),
                         deadline_monotonic=deadline, stop_root=str(working))
            stage = 'worker'

            def stop():
                if not (process/'STOP.json').exists():
                    publish(process/'STOP.json', dict(run_id=run_id, source='PARENT_DEADLINE'))

            worker = spawn(python=python, environment=env, source_root=source, entry_module=worker_module,
                source_sha256=spec['modules'][worker_module+'.py'], payload=dict(spec=bound,evidence=str(process)),
                directory=process/'worker', cwd=str(working), deadline=deadline, stop_request=stop)
    except Exception as error:
        failure = dict(stage=stage, error_type=type(error).__name__, message=str(error)[:400])
        publish(process/'FAILURE.json', failure)
    finally:
        signal.alarm(0)

    signal.alarm(spec['finalization_seconds'])
    recorded = worker['payload']['heads'] if worker else [read(path) for path in sorted(process.glob('head_*/HEAD_RESULT.json'))]
    budget = read(process/'BUDGET.json') if (process/'BUDGET.json').exists() else dict(counts={},pending=None)
    terminal = {'SUCCESS','TIMEOUT','ENVELOPE_REFUSAL'}
    complete = (worker is not None and failure is None and not budget['pending']
                and [row['head'] for row in recorded] == spec['head_order']
                and all(row['cut_status'] == 'ELIGIBLE' and [b['arm'] for b in row['branches']] == spec['arm_order']
                        and all(b['status'] in terminal for b in row['branches']) for row in recorded))
    result = dict(run_id=run_id, binding=spec['binding'], status='FULL_TASK_TIMING_COMPUTED' if complete else 'PARTIAL_TASK_TIMING_COMPUTED',
        setup_seconds=setup_seconds, active_seconds=time.monotonic()-start, heads=recorded,
        budget=budget, worker=worker['identity'] if worker else None, failure=failure, engineering_only=True,
        formal_A2_execution_enabled=False, automatic_replay=False)
    compute = dict(run_id=run_id, source_sha256=spec['modules']['scoped_throughput_cloud.py'], pins_sha256=sha(work/'INPUTS.json'),
        status='GPU_ENGINEERING_COMPUTED_DURABLE_UPLOAD_PENDING' if complete else 'PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING',
        completed_sources=['ORDERED_TWO_HEAD_ENGINEERING_PROFILE'] if complete else [], error=failure,
        active_seconds=result['active_seconds'], budget=budget, engineering_only=True, new_Y_labels=0,
        formal_A2_execution_enabled=False, automatic_replay=False)
    if result_transform is not None:
        try:
            result_transform(spec, process, worker, result, compute)
        except Exception as error:
            failure = dict(stage='result_audit',error_type=type(error).__name__,message=str(error)[:400])
            result.update(status='SCOPED_SCIENTIFIC_SHARD_PARTIAL',failure=failure)
            compute.update(status='PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING',error=failure,completed_sources=[])
    assemble(work, process, spec, result, compute)
    signal.alarm(0)
    return result
