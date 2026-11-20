"""Run a bounded historical observation comparison and archive it in Drive."""
from pathlib import Path
import base64
import hashlib
import json
import shutil
import signal
import tempfile
import time

from qualification_process import publish, require, sha, spawn
from native_live_cloud import archive, reference_download, require_worker_storage


def validate(spec):
    unsigned = {key: value for key, value in spec.items() if key != 'binding'}
    digest = hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()
    require(digest == spec['binding'] and spec['run_id'] in {
                'ab_a_next_capture_20261115_001', 'ab_a_next_capture_20261115_002'}
            and spec['schema'] == 'ab-a-original-capture-compatibility-v1'
            and spec['active_seconds'] == 600 and spec['finalization_seconds'] == 120
            and spec['min_free_bytes'] == 12*1024**3 and spec['evidence_cap_bytes'] == 64*1024**2
            and spec['formal_A2_execution_enabled'] is False and spec['automatic_replay'] is False,
            'Exact bounded capture scope required')
    require([row['name'] for row in spec['cohorts']] == ['G03', 'G04']
            and [row['npz']['bytes'] for row in spec['cohorts']] == [433307, 433400]
            and len(spec['historical_environment_resources']) == 25,
            'Both original capture cohorts and the historical source closure are required')
    require(all(row['observation_manifest']['document']['count'] == 25
                and len(row['observation_manifest']['document']['manifest']) == 25
                for row in spec['cohorts']), 'All fifty original observations are required')
    require([spec[key] for key in ('native_reset_cap', 'native_forward_cap', 'renders_cap',
                'model_compilation_cap', 'physics_steps_cap', 'policy_queries_cap',
                'optimizer_updates_cap', 'new_Y_labels')] == [50, 100, 200, 1, 0, 0, 0, 0],
            'Exact capture operation ceilings required')


def cloud_job(spec, source_root, credential):
    from a02_cloud_runtime import setup
    from a02_cloud_native import exact_file
    from a02_interface_cloud import verify_modules
    from drive_export import DriveSession
    validate(spec)
    working = Path('/kaggle/working')
    require(Path.cwd().resolve() == working and not (working/'STOP').exists(),
            'Cloud working directory and open run required')
    require(shutil.disk_usage(working).free >= spec['min_free_bytes'], 'Cloud reserve required')
    drive = DriveSession(credential)
    with drive.request('GET', 'https://www.googleapis.com/drive/v3/files/'+spec['folder_id'],
                       params={'fields': 'id,shared,trashed,capabilities(canAddChildren)'}) as response:
        folder = response.json()
    require(folder == dict(id=spec['folder_id'], shared=False, trashed=False,
                           capabilities=dict(canAddChildren=True)), 'Private writable Drive destination required')
    evidence = working/spec['run_id']
    evidence.mkdir(exist_ok=False)
    started = time.monotonic()
    deadline = started+spec['active_seconds']

    def expired(*_):
        raise TimeoutError('Frozen capture comparison deadline reached')

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(spec['active_seconds'])
    stage = 'setup'
    result = None
    failure = None
    try:
        publish(evidence/'ATTEMPT.json', spec)
        verify_modules(source_root, spec['modules'])
        bundle = working/spec['source_bundle']['name']
        require(bundle.stat().st_size == spec['source_bundle']['bytes']
                and sha(bundle) == spec['source_bundle']['sha256'], 'Frozen bundle differs')
        shutil.copyfile(bundle, evidence/bundle.name)
        with tempfile.TemporaryDirectory(prefix='capture-compatibility-') as directory:
            scratch = Path(directory)
            python, environment, scene_root, _, _ = setup(spec['runtime'], scratch)
            stage = 'observations'
            observations = evidence/'observations'
            observations.mkdir()
            for cohort in spec['cohorts']:
                reference_download(drive, cohort['drive_source'], observations/cohort['npz']['name'],
                                   spec['folder_id'], deadline)
                pin = cohort['observation_manifest']
                body = base64.b64decode(pin['data_base64'], validate=True)
                require(len(body) == pin['bytes'] and hashlib.sha256(body).hexdigest() == pin['sha256']
                        and json.loads(body) == pin['document'] and Path(pin['name']).name == pin['name'],
                        'Original observation manifest bytes differ')
                with (observations/pin['name']).open('xb') as stream:
                    stream.write(body)
            native = spec['runtime']['native_paths']
            scene = exact_file(scene_root, native['scene']['name'], native['scene']['sha256'])
            env_source = exact_file(scene_root, native['env']['name'], native['env']['sha256']).parent
            library = Path('/usr/local/nvidia/lib64/libEGL_nvidia.so.0')
            require(library.is_file(), 'Qualified NVIDIA EGL library required')
            icd = evidence/'NVIDIA_EGL.json'
            publish(icd, dict(file_format_version='1.0.0', ICD=dict(library_path=str(library))))
            environment = {key: value for key, value in environment.items()
                           if not key.startswith(('PYTHON', 'KAGGLE', 'DOASTRA')) and key != 'LD_PRELOAD'}
            environment['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(icd)
            environment_files = [dict(path=str(scene_root/row['kaggle_native_packet_member']),
                                      bytes=row['bytes'], sha256=row['sha256'])
                                 for row in spec['historical_environment_resources']]
            bound = dict(spec, source_root=str(source_root.resolve()), env_source=str(env_source),
                         scene=str(scene), observation_directory=str(observations),
                         deadline_monotonic=deadline, stop_root=str(working), environment_files=environment_files)
            stage = 'worker_storage'
            require_worker_storage(evidence, scratch, spec['min_free_bytes'])
            stage = 'worker'
            result = spawn(python=python, environment=environment, source_root=source_root,
                           entry_module='capture_compatibility_worker',
                           source_sha256=spec['modules']['capture_compatibility_worker.py'],
                           payload=dict(spec=bound, observation_directory=str(observations)),
                           directory=evidence/'worker', cwd=str(working), deadline=deadline,
                           stop_request=lambda: publish(evidence/'worker'/'STOP.json',
                               dict(run_id=spec['run_id'], source='CAPTURE_PARENT_STOP')))
    except Exception as error:
        failure = dict(stage=stage, error_type=type(error).__name__, automatic_replay=False)
        publish(evidence/'FAILURE.json', failure)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(spec['finalization_seconds'])
    try:
        outcome = dict(run_id=spec['run_id'], binding=spec['binding'], result=result, failure=failure,
                       active_seconds=time.monotonic()-started, formal_A2_execution_enabled=False,
                       automatic_replay=False)
        publish(evidence/'CAPTURE_RESULT.json', outcome)
        receipt = archive(evidence, spec, drive, credential)
        publish(working/'CAPTURE_RECEIPT.json', dict(outcome, **receipt, status='FULL_BYTE_SHA256_PASS'))
        return outcome
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
