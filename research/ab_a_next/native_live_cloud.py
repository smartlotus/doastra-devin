"""One real historical-prefix live-control qualification; cloud execution only."""

from concurrent.futures import ThreadPoolExecutor
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import tarfile
import tempfile
import time
from urllib.parse import urlsplit

from qualification_process import publish, read, require, sha, spawn
from live_stop_rehearsal import FILES, UPLOAD, mailbox, request_value, wait_until
from native_live_worker import LIMITS, PROFILE, live_cut
from native_qualification_cloud import BudgetView, stage_historical
from native_qualification import compare, normalize_native
from cloud_journal_audit import records


def validate(spec):
    value = dict(spec)
    binding = value.pop('binding')
    require(binding == hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                allow_nan=False).encode()).hexdigest(), 'Native live spec binding differs')
    require(spec['schema'] == PROFILE and spec['mode'] == 'A2_NATIVE_QUALIFICATION'
            and re.fullmatch(r'ab_a_next_native_live_20[0-9]{6}_[0-9]{3}', spec['run_id'])
            and re.fullmatch('[a-f0-9]{32}', spec['trial'])
            and spec['limits'] == LIMITS and spec['active_seconds'] == 600
            and spec['finalization_seconds'] == 120 and spec['min_free_bytes'] == 12*1024**3
            and spec['evidence_cap_bytes'] == 64*1024**2
            and spec['qualification_controls_per_branch'] == 12
            and spec['qualification_end_control'] == 19
            and spec['live_control']['profile'] == PROFILE
            and spec['live_control']['trial'] == spec['trial']
            and spec['live_control']['wait_seconds'] == 180
            and spec['source_admission']['engineering_only'] is True
            and spec['automatic_replay'] is False, 'Exact finite native live scope required')
    cut = live_cut(spec)
    reference_unit = 3 if cut['head']==6101 else 15
    expected_member = f"cases/unit_{reference_unit:03d}/A2_BRANCH_{cut['cut_id']}_COMPLETE_NEW_PREFIX.jsonl.gz"
    require(spec['reference_archive']['reference_member']['name']==expected_member
            and any(all(row[k]==v for k,v in cut.items()) for row in spec['source_admission']['cuts']),
            'Continuous reference and historical live cut must agree')


def reference_records(archive, pin, destination, deadline):
    """Audit the original complete native003 archive; retain one original journal."""
    require(archive.stat().st_size == pin['bytes'] and sha(archive) == pin['sha256'],
            'Original native003 archive differs')
    indexed = {row['name']: row for row in pin['files']}
    require(len(indexed) == len(pin['files']) == 489, 'Exact native003 member manifest required')
    wanted = pin['reference_member']
    require(indexed.get(wanted['name']) == wanted, 'Original continuous reference pin differs')
    seen = set()
    body = None
    with tarfile.open(archive, 'r|gz') as stream:
        for member in stream:
            require(time.monotonic() < deadline, 'Reference audit deadline reached')
            require(member.isfile() and member.name in indexed and member.name not in seen
                    and member.size == indexed[member.name]['bytes'] <= 128*1024**2,
                    'Original reference archive inventory differs')
            seen.add(member.name)
            digest = hashlib.sha256()
            retained = bytearray() if member.name == wanted['name'] else None
            with stream.extractfile(member) as source:
                while block := source.read(1024**2):
                    require(time.monotonic() < deadline, 'Reference member deadline reached')
                    digest.update(block)
                    if retained is not None:
                        retained.extend(block)
            require(digest.hexdigest() == indexed[member.name]['sha256'], 'Reference member hash differs')
            if retained is not None:
                body = bytes(retained)
    require(seen == indexed.keys() and body is not None, 'Original reference journal missing')
    destination.write_bytes(body)
    rows = records(body, deadline)
    normalize_native(rows, 7)
    return rows


def reference_download(drive, pin, destination, folder_id, deadline):
    """Cloud-to-cloud original input read; avoid mounting duplicate staged heads."""
    with drive.request('GET', f"{FILES}/{pin['file_id']}", params={
            'fields':'id,name,size,parents,shared,trashed'}) as response:
        metadata = response.json()
    require(metadata['id'] == pin['file_id'] and metadata['name'] == pin['name']
            and metadata['size'] == str(pin['bytes']) and metadata['parents'] == [folder_id]
            and metadata['shared'] is False and metadata['trashed'] is False,
            'Original reference Drive identity differs')
    digest = hashlib.sha256()
    total = 0
    with drive.request('GET', f"{FILES}/{pin['file_id']}", params={'alt':'media'}, stream=True) as response:
        with destination.open('xb') as stream:
            for block in response.iter_content(1024**2):
                require(time.monotonic() < deadline, 'Original reference read deadline reached')
                total += len(block)
                require(total <= pin['bytes'], 'Original reference stream exceeds bound')
                digest.update(block)
                stream.write(block)
    require((total, digest.hexdigest()) == (pin['bytes'], pin['sha256']), 'Original full reference bytes differ')


def require_worker_storage(evidence, scratch, reserve):
    working_free = shutil.disk_usage(evidence).free
    publish(evidence/'WORKER_STORAGE.json', dict(working_free_bytes=working_free,
        scratch_free_bytes=shutil.disk_usage(scratch).free, required_working_free_bytes=reserve,
        shared_filesystem=evidence.stat().st_dev == scratch.stat().st_dev))
    require(working_free >= reserve, 'Cloud free-space reserve blocks native workers')


def rehearse(spec, evidence, python, environment, source_root, source_directory, reference, drive, deadline):
    """The parent reads budgets; only the currently running native child writes them."""
    case = evidence/'case'
    case.mkdir()
    control = case/'live_control'
    control.mkdir()
    view = BudgetView(evidence, spec)
    worker_sha = sha(source_root/'native_live_worker.py')
    unit = dict(order=0, cut=live_cut(spec),
                arm='COMPLETE_NEW_PREFIX', mode='LIVE_POST_QUERY')

    def user_stop():
        path = evidence/'STOP.json'
        if not path.exists():
            publish(path, dict(run_id=spec['run_id'], source='NATIVE_LIVE_PARENT_FAILURE', automatic_replay=False))

    def child(stage, receipt=None):
        directory = evidence/'workers'/stage
        result = spawn(python=python, environment=environment, source_root=source_root,
                entry_module='native_live_worker', source_sha256=worker_sha,
                payload=dict(spec=spec, unit=unit, stage=stage, receipt=receipt,
                    case_directory=str(case), budget_directory=str(evidence),
                    source_directory=str(source_directory), counts_before=dict(view.counts)),
                directory=directory, cwd='/kaggle/working', deadline=deadline, stop_request=user_stop)
        returned = read(directory/'RETURN.json')
        gate = read(directory/'OS_VERIFIED.json')
        require(returned['returncode'] == 0 and not returned['forced_exit']
                and gate['actual_os_identity']['pid'] == result['identity']['pid'], 'Native exit gate differs')
        result['gate_sha256'] = sha(directory/'OS_VERIFIED.json')
        result['return_sha256'] = sha(directory/'RETURN.json')
        return result

    from native_live_worker import LiveController
    shape = dict(spec=spec, unit=unit, stage='start', case_directory=str(case),
                 budget_directory=str(evidence), counts_before=dict(active_queries=0))
    local = LiveController(shape, evidence/'workers'/'start')
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(child, 'start')

        def ready():
            if pending.done():
                pending.result()
                raise ValueError('Native worker ended before the live request')
            if not (control/'READY.json').exists():
                return False
            require(read(control/'READY.json') == local.ready(), 'Native ready boundary differs')
            return True

        wait_until(ready, deadline)
        mailbox(drive, spec, 'proof', request_value(spec, 'ARMED', committed=6))
        stop = request_value(spec, 'STOP')
        def requested_stop():
            if pending.done():
                pending.result()
                raise ValueError('Native worker ended before receiving the live STOP')
            return mailbox(drive, spec, 'request') == stop
        wait_until(requested_stop, deadline)
        publish(control/'STOP.json', local.value('STOP'))
        first = pending.result(timeout=max(1, deadline-time.monotonic()))
    payload = first['payload']
    receipt = payload['checkpoint_receipt']
    require(payload['terminal']['status'] == 'PAUSED' and receipt
            and payload['budget_counts'] == view.counts and view.value['pending'] is None,
            'Native pause lacks committed checkpoint/budget')
    checkpoint = Path(receipt['path'])
    require(checkpoint.resolve().is_relative_to(case.resolve()) and checkpoint.is_file()
            and checkpoint.stat().st_size == receipt['bytes'] <= 64*1024
            and sha(checkpoint) == receipt['sha256'], 'Native checkpoint receipt hash differs')
    proof = read(checkpoint)
    require(proof['committed_controls'] == 6 and proof['next_absolute_control'] == 13
            and proof['next_query_control'] == 19 and proof['plan_offset'] == 0
            and proof['budget_counts']['active_queries'] == 1, 'Native post-query cursor differs')
    mailbox(drive, spec, 'proof', request_value(spec, 'PAUSED', committed=6,
            checkpoint_sha256=receipt['sha256']))
    resume = request_value(spec, 'RESUME', checkpoint_sha256=receipt['sha256'])
    wait_until(lambda: mailbox(drive, spec, 'request') == resume,
               min(deadline, time.monotonic()+180))
    publish(control/'RESUME.json', local.value('RESUME', checkpoint_sha256=receipt['sha256'],
            stop_sha256=sha(control/'STOP.json')))
    second = child('resume', receipt)
    require(second['payload']['terminal']['status'] == 'QUALIFICATION_PREFIX_COMPLETE'
            and second['payload']['budget_counts'] == view.counts and view.value['pending'] is None,
            'Native resume did not finish its exact prefix')
    combined = []
    process_proofs = []
    for result in (first, second):
        journal = Path(result['payload']['journal']['path'])
        pin = result['payload']['journal']
        require(journal.resolve().is_relative_to(case.resolve()) and not journal.is_symlink()
                and journal.stat().st_size == pin['bytes'] <= 512*1024
                and sha(journal) == pin['sha256'], 'Native journal segment differs')
        combined.extend(records(journal.read_bytes(), deadline))
        process_proofs.append(dict(identity=result['identity'], gate_sha256=result['gate_sha256'],
                                   return_sha256=result['return_sha256']))
    comparison = compare(reference, combined, cut=7, start_identity=first['identity'],
                         resume_identity=second['identity'], source_sha256=worker_sha)
    expected = {key: value for key, value in LIMITS.items() if key != 'initial_controls'}
    require(view.counts == expected, 'Native exact charged work differs')
    require(first['identity']['os_creation_identity'] != second['identity']['os_creation_identity']
            or first['identity']['pid'] != second['identity']['pid'], 'Native OS process was reused')
    comparison['process_identity_claim'] = 'PARENT_OS_GATE_AND_DISTINCT_FRESH_PROCESSES_VERIFIED'
    result = dict(status='NATIVE_LIVE_CONTROL_COMPUTED', run_id=spec['run_id'], binding=spec['binding'],
            trial=spec['trial'], checkpoint_sha256=receipt['sha256'], cumulative_counts=dict(view.counts),
            process_proofs=process_proofs, comparison=comparison, historical_reference_recomputed=False,
            real_native_qualified=False, durable_acceptance_required=True, model_loads=2,
            new_Y_labels=0, optimizer_updates=0, automatic_replay=False)
    publish(evidence/'RESULT_SUMMARY.json', result)
    return result


def archive(evidence, spec, drive, credential):
    """Same reserved ID and encrypted resumable session after uncertainty."""
    from cryptography.fernet import Fernet
    from drive_export import make_archive
    intent = evidence.parent/'NATIVE_LIVE_ARCHIVE_INTENT.json'
    if intent.exists():
        saved = read(intent)
        manifest = saved['archive']
        require(saved['file_id'] == spec['archive_id']
                and Path(manifest['name']).name == manifest['name'], 'Original archive intent differs')
        target = evidence.parent/manifest['name']
        require(target.is_file() and not target.is_symlink()
                and target.stat().st_size == manifest['bytes'] <= spec['evidence_cap_bytes']
                and sha(target) == manifest['sha256'], 'Original frozen archive is missing or changed')
        for row in manifest['files']:
            path = evidence/row['name']
            require(path.resolve().is_relative_to(evidence.resolve()) and not path.is_symlink()
                    and path.stat().st_size == row['bytes'] and sha(path) == row['sha256'],
                    'Original archive member changed during recovery')
    else:
        members = [dict(name=p.relative_to(evidence).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
                   for p in sorted(evidence.rglob('*')) if p.is_file()]
        require(sum(row['bytes'] for row in members) <= spec['evidence_cap_bytes'], 'Native evidence cap exceeded')
        publish(evidence/'MANIFEST.json', dict(files=members))
        target = evidence.parent/(spec['run_id']+'.tar.gz')
        require(not target.exists(), 'Reconcile an interrupted archive construction')
        files = make_archive(evidence, target)
        digest, size = sha(target), target.stat().st_size
        require(size <= spec['evidence_cap_bytes'] and len(files) <= 96, 'Native archive bound exceeded')
        name = f"doastra_{spec['run_id']}_{digest[:16]}.tar.gz"
        target.rename(target.with_name(name))
        target = target.with_name(name)
        manifest = dict(name=name, bytes=size, sha256=digest, files=files)
        publish(intent, dict(archive=manifest, file_id=spec['archive_id']))
    name, size, digest = (manifest[key] for key in ('name', 'bytes', 'sha256'))
    import requests
    actual = None
    try:
        with drive.request('GET', f"{FILES}/{spec['archive_id']}",
                params={'fields': 'id,name,size,parents,shared,trashed'}) as response:
            actual = response.json()
    except requests.HTTPError as error:
        if error.response is None or error.response.status_code != 404:
            raise
    # This private runtime recovery file is outside the archive and is never a
    # collector target. Neither the URL nor its credential-derived key is logged.
    material = json.dumps({key: credential[key] for key in ('client_id', 'refresh_token')},
                          sort_keys=True, separators=(',', ':')).encode()+spec['binding'].encode()
    cipher = Fernet(base64.urlsafe_b64encode(hashlib.sha256(material).digest()))
    state = evidence.parent/(spec['run_id']+'_UPLOAD_SESSION.enc')
    if actual is not None:
        location = None
    elif state.exists():
        saved = json.loads(cipher.decrypt(state.read_bytes()))
        require(saved['archive_sha256'] == digest and saved['file_id'] == spec['archive_id'],
                'Encrypted upload state belongs to another archive')
        location = saved['location']
    else:
        creation_intent = evidence.parent/(spec['run_id']+'_UPLOAD_CREATE_INTENT.json')
        require(not creation_intent.exists(), 'Reconcile the original uncertain upload-session creation')
        publish(creation_intent, dict(run_id=spec['run_id'], archive_sha256=digest,
                                     file_id=spec['archive_id'], automatic_replay=False))
        with drive.request('POST', UPLOAD, params={'uploadType': 'resumable',
                'fields': 'id,name,size,parents,shared,trashed'},
                json=dict(id=spec['archive_id'], name=name, parents=[spec['folder_id']],
                          mimeType='application/gzip', appProperties=dict(run_id=spec['run_id'], sha256=digest)),
                headers={'X-Upload-Content-Type': 'application/gzip', 'X-Upload-Content-Length': str(size)}) as response:
            location = response.headers['Location']
        with state.open('xb') as stream:
            stream.write(cipher.encrypt(json.dumps(dict(location=location, archive_sha256=digest,
                                                       file_id=spec['archive_id'])).encode()))
        state.chmod(0o600)
    if location is not None:
        parsed = urlsplit(location)
        require((parsed.scheme, parsed.netloc) == ('https', 'www.googleapis.com'), 'Upload destination differs')
        actual = drive.resume_upload(location, target, size)
    require(actual['id'] == spec['archive_id'] and actual['name'] == name and actual['size'] == str(size)
            and actual['parents'] == [spec['folder_id']] and actual['shared'] is False
            and actual['trashed'] is False, 'Uploaded native archive identity differs')
    require(drive.readback_sha(spec['archive_id']) == (size, digest), 'Native complete byte readback differs')
    return dict(archive=manifest, uploaded=dict(file_id=spec['archive_id'], name=name, bytes=size,
                sha256=digest, provider_readback='FULL_BYTE_SHA256_PASS'))


def cloud_job(spec, source_root, credential):
    from cryptography.fernet import Fernet  # Verify recovery dependency before native work.
    from drive_export import DriveSession
    from a02_cloud_runtime import setup
    from a02_cloud_native import exact_file
    from a02_interface_cloud import verify_modules
    from native_input_staging import stage_inputs
    validate(spec)
    working = Path('/kaggle/working')
    require(Path.cwd().resolve() == working and shutil.disk_usage(working).free >= spec['min_free_bytes']
            and not (working/'STOP').exists(), 'Native cloud directory/free space/STOP differs')
    drive = DriveSession(credential)
    require(mailbox(drive, spec, 'request') == request_value(spec, 'WAIT')
            and mailbox(drive, spec, 'proof') == request_value(spec, 'WAIT'), 'Reconcile original live mailboxes')
    evidence = working/spec['run_id']
    evidence.mkdir(exist_ok=False)
    started = time.monotonic()
    deadline = started+spec['active_seconds']
    previous = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Native live active cap reached')))
    signal.alarm(spec['active_seconds'])
    failure = None
    result = None
    stage = 'setup'
    try:
        publish(evidence/'ATTEMPT.json', spec)
        verify_modules(source_root, spec['modules'])
        bundle = working/spec['source_bundle']['name']
        require(bundle.is_file() and bundle.stat().st_size == spec['source_bundle']['bytes']
                and sha(bundle) == spec['source_bundle']['sha256'], 'Frozen source bundle differs')
        shutil.copyfile(bundle, evidence/bundle.name)
        # Use the provider's ephemeral scratch location, as in accepted native003.
        # The cloud working directory still owns the ledger, controls and evidence.
        with tempfile.TemporaryDirectory(prefix='native-live-') as directory:
            scratch = Path(directory)
            python, environment, scene_root, teacher_manifest, _ = setup(spec['runtime'], scratch)
            require(time.monotonic() < deadline, 'Native setup budget exhausted')
            library = Path('/usr/local/nvidia/lib64/libEGL_nvidia.so.0')
            require(library.is_file(), 'NVIDIA EGL library unavailable')
            icd = evidence/'NVIDIA_EGL.json'
            publish(icd, dict(file_format_version='1.0.0', ICD=dict(library_path=str(library))))
            environment['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(icd)
            environment = {key: value for key, value in environment.items()
                           if not key.startswith(('PYTHON', 'KAGGLE', 'DOASTRA')) and key != 'LD_PRELOAD'}
            stage = 'inputs'
            processors, heads = stage_inputs(spec, Path('/kaggle/input'), evidence, teacher_manifest)
            pins = spec['runtime']['native_paths']
            scene = exact_file(scene_root, pins['scene']['name'], pins['scene']['sha256'])
            env_source = exact_file(scene_root, pins['env']['name'], pins['env']['sha256']).parent
            entry = spec['source_archive_entry']
            original = exact_file(Path('/kaggle/input'), entry['uploaded']['name'], entry['uploaded']['sha256'])
            source_directory = evidence/'historical_inputs'
            staged = stage_historical(original, entry, spec['source_admission'], source_directory, deadline)
            publish(evidence/'HISTORICAL_SOURCE_STAGE.json', staged)
            pin = spec['reference_archive']
            reference = scratch/pin['name']
            reference_download(drive, pin, reference, spec['folder_id'], deadline)
            original_rows = reference_records(reference, pin, evidence/'ORIGINAL_CONTINUOUS.jsonl.gz', deadline)
            reference.unlink()
            publish(evidence/'ORIGINAL_REFERENCE_AUDIT.json', dict(file_id=pin['file_id'],
                bytes=pin['bytes'], sha256=pin['sha256'], verified_members=489,
                reference_member=pin['reference_member'], reference_recomputed=False))
            bound = dict(spec, scene=str(scene), env_source=str(env_source), processors=str(processors),
                         heads=str(heads), source_root=str(source_root.resolve()), deadline_monotonic=deadline,
                         stop_root=str(working))
            stage = 'worker_storage'
            require_worker_storage(evidence, scratch, spec['min_free_bytes'])
            stage = 'workers'
            result = rehearse(bound, evidence, python, environment, source_root, source_directory,
                               original_rows, drive, deadline)
    except Exception as error:
        failure = dict(stage=stage, error_type=type(error).__name__, automatic_replay=False)
        publish(evidence/'FAILURE.json', failure)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    def final_timeout(*_):
        raise TimeoutError('Native finalization cap reached')
    previous = signal.signal(signal.SIGALRM, final_timeout)
    signal.alarm(spec['finalization_seconds'])
    try:
        outcome = dict(run_id=spec['run_id'], binding=spec['binding'], trial=spec['trial'],
                       result=result, failure=failure, active_seconds=time.monotonic()-started,
                       formal_A2_execution_enabled=False, automatic_replay=False)
        publish(evidence/'NATIVE_LIVE_RESULT.json', outcome)
        receipt = archive(evidence, spec, drive, credential)
        publish(working/'NATIVE_LIVE_RECEIPT.json', dict(outcome, **receipt, status='FULL_BYTE_SHA256_PASS'))
        if failure is None:
            mailbox(drive, spec, 'proof', request_value(spec, 'COMPLETE',
                    checkpoint_sha256=result['checkpoint_sha256'], archive_file_id=spec['archive_id']))
        return outcome
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
