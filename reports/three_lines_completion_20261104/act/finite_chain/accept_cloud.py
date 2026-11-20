"""Accept source-bound ACT terminal evidence using only bounded JSON downloads."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
import time

import requests

from collect import inventory_path, load_receiver, validate_inventory
from common import (
    CONTRACT, HERE, HISTORY_NAME, LEGACY_055_ADOPTION, LEGACY_055_OUTPUT, QUALIFICATION, ROOT,
    UNKNOWN, acceptance_path, accepted_status, adopted_055, case, legacy_055_origin, lock,
    output, prepared, proof, read,
)
from runtime.native_evidence import COUNTERS

FOLDER_ID = '1g2_vDGj9KPeGo6V1KsfgJTvSNA8PIboq'
REMOTE = 'gdrive:doastra-cli-act-20261108'
RCLONE = r'C:\Users\28389\.local\bin\rclone.exe'
MAX_JSON_BYTES = 2 * 1024 * 1024
RECEIPTS = ('ACT_DRIVE_EXPORT.json', 'ACT_NATIVE_EVIDENCE.json', 'ACT_TRACE_SUMMARY.json')
STATUS = 'ACT_CLOUD_ARCHIVE_AND_NATIVE_EVIDENCE_VERIFIED'


def read_small(session, url):
    with session.get(url, stream=True, timeout=(15, 45)) as response:
        response.raise_for_status()
        body = bytearray()
        for block in response.iter_content(65536):
            body.extend(block)
            if len(body) > MAX_JSON_BYTES:
                raise ValueError('ACT JSON member exceeds the lightweight transfer bound')
    return bytes(body)


def drive_metadata(name):
    proxy = os.environ.get('ACT_DRIVE_PROXY', 'http://127.0.0.1:1089')
    env = dict(os.environ, HTTPS_PROXY=proxy, HTTP_PROXY=proxy)
    command = [RCLONE, 'lsjson', f'{REMOTE}/{name}', '--stat', '--hash', '--retries', '1',
               '--low-level-retries', '1', '--contimeout', '10s', '--timeout', '20s']
    response = subprocess.run(command, env=env, capture_output=True, timeout=45)
    if response.returncode:
        raise requests.RequestException('ACT Drive archive metadata unavailable')
    return json.loads(response.stdout)


def manifest_for(revision, archive_receipt, names):
    assert archive_receipt['schema'] == 'act-kaggle-drive-export-v1'
    assert archive_receipt['status'] == 'DRIVE_EXPORT_FULL_BYTE_SHA_COMMITTED'
    assert archive_receipt['revision'] == revision and archive_receipt['folder_id'] == FOLDER_ID
    archive, uploaded = (archive_receipt[k] for k in ('archive', 'uploaded'))
    assert uploaded['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
    assert all(archive[k] == uploaded[k] for k in ('name', 'bytes', 'sha256'))
    assert re.fullmatch(r'[0-9a-f]{64}', archive['sha256'])
    assert archive['name'] == f'doastra_act_{revision:03}_{archive["sha256"][:16]}.tar.gz'
    assert isinstance(archive['bytes'], int) and archive['bytes'] > 0
    files = {}
    for item in archive['files']:
        name = item['name']
        path = PurePosixPath(name)
        assert not path.is_absolute() and '..' not in path.parts and path.as_posix() == name
        assert name not in files and '\\' not in name
        assert type(item['bytes']) is int and item['bytes'] >= 0
        assert re.fullmatch(r'[0-9a-f]{64}', item['sha256'])
        files[name] = {key: item[key] for key in ('bytes', 'sha256')}
    assert set(files) == names - set(RECEIPTS)
    return files, uploaded


def verify_drive_object(uploaded, actual):
    assert not actual['IsDir'] and actual['Name'] == uploaded['name']
    assert actual['ID'] == uploaded['file_id'] and actual['Size'] == uploaded['bytes']
    assert actual['Hashes']['sha256'] == uploaded['sha256']


def content_proof(body):
    return dict(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())


def persist(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == body, path
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
        pending = stream.name
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(pending, path)
    except FileExistsError:
        assert path.read_bytes() == body, path
    finally:
        os.unlink(pending)


def json_bytes(value):
    return (json.dumps(value, indent=2) + '\n').encode()


def saved_receipts(record):
    storage = record['cloud_storage']
    assert storage['status'] == STATUS
    out = Path(record['collection']['path']).parent
    result = {}
    for name in RECEIPTS:
        body = (out / name).read_bytes()
        assert content_proof(body) == storage['compact_receipts'][name]
        result[name] = json.loads(body)
    return result


def verify_rows(frozen, uploaded, native, trace, terminal, files, home_name):
    assert native['schema'] == 'ACT_CLOUD_NATIVE_EVIDENCE_V1'
    assert trace['schema'] == 'ACT_COMPACT_TRACE_SUMMARY_V1'
    for value in (native, trace):
        assert value['revision'] == frozen['revision']
        assert value['archive_sha256'] == uploaded['sha256']
    completed, commits = native['completed_units'], native['native_commits']
    assert completed and completed == frozen['selected'][:len(completed)]
    assert [c['unit'] for c in commits] == completed
    assert terminal['native_local_commits'] == commits
    assert [r['id'] for r in trace['rows']] == completed
    costs = dict.fromkeys(COUNTERS, 0)
    for commit, row in zip(commits, trace['rows'], strict=True):
        unit = commit['unit']
        key = hashlib.sha256(json.dumps(unit, sort_keys=True, allow_nan=False).encode()).hexdigest()
        for name, digest in commit['files'].items():
            path = f'{home_name}/formal_work/evaluation/episodes/{key}/{name}'
            assert files[path]['sha256'] == digest
        original = commit['row']
        assert all(row[k] == original[k] for k in ('outcome', 'success'))
        assert row['controls'] == original['steps']
        assert row['queries'] == original['counters']['query_entered']
        for label, counter in COUNTERS.items():
            costs[label] += original['counters'].get(counter, 0)
    assert costs == native['costs_new']
    assert native.get('history_relay_verified', False) == frozen['publish_relay'] == (HISTORY_NAME in files)


def compact_paths(names):
    scopes = [name for name in names if name.count('/') == 1 and name.endswith('/FORMAL_SCOPE.json')]
    assert len(scopes) == 1
    home = scopes[0].split('/')[0]
    return home, (scopes[0], f'{home}/formal_work/WORKER_TERMINAL.json')


def _commit_compact(revision, package, identity, names, bodies, out, *, adoption=None, publication=None):
    frozen = read(package / 'FREEZE.json')
    assert identity['frozen_notebook'] == frozen['notebook']
    home_name, paths = compact_paths(names)
    assert set(bodies) == set((*RECEIPTS, *paths))
    assert all(isinstance(body, bytes) and len(body) <= MAX_JSON_BYTES for body in bodies.values())
    archive, native, trace = (json.loads(bodies[name]) for name in RECEIPTS)
    files, uploaded = manifest_for(revision, archive, names)
    for name in paths:
        assert content_proof(bodies[name]) == files[name]
    scope, terminal = (json.loads(bodies[name]) for name in paths)
    assert scope['unknown'] == UNKNOWN and scope['original_contract_sha256'] == CONTRACT
    payload = read(package / 'delta_input/PAYLOAD.json')
    assert scope['formal_batch']['root_admission'] == payload['formal_admission']
    assert scope['formal_batch']['selected'] == frozen['selected']
    verify_rows(frozen, uploaded, native, trace, terminal, files, home_name)
    completed = native['completed_units']
    partition = frozen['partition_before']
    after = dict(accepted=partition['accepted'] + len(completed), unknown_no_replay=2,
                 known_unexecuted=partition['known_unexecuted'] - len(completed))
    assert terminal['summary']['counts']['NOT_RUN'] == after['known_unexecuted']
    if adoption:
        assert uploaded == adoption['archive'] and archive['automatic_replay'] is False
        assert after == dict(accepted=276, unknown_no_replay=2, known_unexecuted=106)
        assert terminal['summary']['counts']['UNKNOWN_OPEN_NO_REPLAY'] == 2
        assert terminal['confirmatory_statistics_allowed'] is False and terminal['denominator'] == 384
        for name, expected in adoption['original_compact'].items():
            assert files[name] == expected, name
    native_terminal = files[f'{home_name}/NATIVE_TERMINAL.json']
    worker_status, worker_error = terminal['status'], terminal['error_type']
    verify_drive_object(uploaded, drive_metadata(uploaded['name']))
    for name, body in bodies.items():
        persist(out / name, body)
    collection_path = out / 'ROOT_COLLECTION.json'
    collection = dict({key: value for key, value in identity.items() if key != 'observed_epoch'},
                      status=STATUS, inventory_complete=True,
                      files=files, output_file_count=len(files), archive=uploaded,
                      compact_receipts={name: content_proof(bodies[name]) for name in RECEIPTS})
    if adoption:
        collection['publisher'] = adoption['publisher']
    if publication:
        collection['publisher'] = publication
    persist(collection_path, json_bytes(collection))
    observed_epoch = time.time()
    if adoption:
        adoption_path = case(revision) / LEGACY_055_ADOPTION
        if adoption_path.is_file():
            observed_epoch = read(adoption_path)['observed_epoch']
    record = dict(status=accepted_status(revision),
                  identity={k: identity[k] for k in ('ref', 'kernel_id', 'version', 'provider_status', 'source_sha256')},
                  collection=dict(path=str(collection_path), **proof(collection_path)),
                  scope=files[paths[0]], native_terminal=native_terminal,
                  contract_sha256=CONTRACT, source_output_root=str(out / home_name), raw_files=files,
                  native_commits=native['native_commits'], completed_units=completed, costs_new=native['costs_new'],
                  known_qualification_queries_after=frozen['qualification_before'] + QUALIFICATION,
                  formal_partition_after=after, next_units=frozen['selected'][len(completed):],
                  original_provider_status=identity['provider_status'], original_worker_status=worker_status,
                  original_error_type=worker_error, original_unknown_no_replay=scope['unknown'],
                  remote_terminal_verified=True, native_receipts_remain_local_pending_historical_record=False,
                  scientific_success_claimed=False, provider_release_confirmed=False,
                  transport_revision='EXACT_FLAT_RELAY_NATIVE027_RUNTIME',
                  transport_freeze=proof(package / 'FREEZE.json'), observed_epoch=observed_epoch,
                  cloud_storage=dict(status=STATUS, archive=uploaded, compact_receipts=collection['compact_receipts']))
    if frozen['publish_relay']:
        record['history_relay'] = dict(nodes=frozen['node_count'], proof=files[HISTORY_NAME])
    if adoption:
        record['cloud_storage']['publisher'] = adoption['publisher']
    if publication:
        record['cloud_storage']['publisher'] = publication
    body = json_bytes(record)
    if adoption:
        persist(adoption_path, json_bytes(dict(adoption, collection=record['collection'],
                                               acceptance=content_proof(body), observed_epoch=observed_epoch)))
    persist(acceptance_path(revision), body)
    return record


def accept(revision):
    target = acceptance_path(revision)
    if target.is_file():
        record = read(target)
        assert record['cloud_storage']['status'] == STATUS
        return record
    identity, entries = validate_inventory(revision, read(inventory_path(revision)), load_receiver())
    urls = {item['name']: item['url'] for item in entries}
    assert len(urls) == len(entries)
    if not set(RECEIPTS) <= urls.keys():
        raise ValueError('Exact Kaggle version lacks the cloud evidence receipts')
    _, paths = compact_paths(urls)
    with requests.Session() as session:
        bodies = {name: read_small(session, urls[name]) for name in (*RECEIPTS, *paths)}
    return _commit_compact(revision, prepared(revision), identity, set(urls), bodies, output(revision))


def accept_adopted_055(config_path, publisher_observation):
    """Commit ACT055 only from the already verified separate publisher observation."""
    publisher_keys = ('ref', 'kernel_id', 'version', 'provider_status', 'source_sha256',
                      'staged_notebook', 'publisher_receipt')
    publisher = {key: publisher_observation[key] for key in publisher_keys}
    publisher_ref = 'lotus30/act055-cloud-editor-retry-20261108'
    assert (publisher['ref'], publisher['kernel_id'], publisher['provider_status']) == (publisher_ref, 143349388, 'COMPLETE')
    assert type(publisher['version']) is int and publisher['version'] >= 7
    assert re.fullmatch(r'[0-9a-f]{64}', publisher['source_sha256'])
    assert publisher_observation['publisher_status'] == 'ACT055_PUBLISHER_PASS'
    observed = Path(publisher_observation['compact_path']).resolve()
    run = observed.parent
    publisher_root = ROOT / '.runtime/act_cloud_first'
    assert run.parent == publisher_root.resolve()
    assert run.name in ('legacy055_publisher_001', 'legacy055_publisher_002')
    assert observed.name == f'v{publisher["version"]}'
    attempt = read(run / 'SAVE_ATTEMPT.json')
    assert (attempt['ref'], attempt['kernel_id']) == (publisher['ref'], publisher['kernel_id'])
    assert publisher['version'] >= attempt['expected_version']
    assert proof(run / 'notebook.ipynb') == attempt['source'] == publisher['staged_notebook']
    assert attempt['scientific_calls'] == 0 and attempt['automatic_replay'] is False
    assert proof(config_path) == attempt['config']
    config = read(config_path)
    assert config['schema'] == 'ACT055_LEGACY_CLOUD_ACCEPTANCE_INPUT_V1'
    assert config['automatic_replay'] is False
    assert config['mount_ref'] == attempt['mount_ref']
    publisher['input_config'] = attempt['config']

    original = legacy_055_origin()
    identity = config['identity']
    assert {key: identity[key] for key in original['identity']} == original['identity']
    assert config['mount_ref'] == original['identity']['ref'] + '/1'
    assert config['save_response_proof'] == original['save_response']
    package = case(55) / original['package']
    assert config['freeze_proof'] == original['freeze']
    assert config['freeze'] == read(package / 'FREEZE.json')
    payload = package / 'delta_input/PAYLOAD.json'
    assert config['payload_proof'] == config['freeze']['payload'] == proof(payload)
    assert config['payload'] == read(payload)
    assert identity['frozen_notebook'] == proof(package / 'kernel/notebook.ipynb')
    names = set(config['expected_names'])
    assert len(names) == len(config['expected_names']) == 187 and not names.intersection(RECEIPTS)
    load_receiver().check_names(names)
    home, paths = compact_paths(names)
    assert home == config['home_name']
    original_compact = config['original_compact']
    assert set(original_compact) == {*paths, f'{home}/NATIVE_TERMINAL.json'}

    publisher_path = observed / 'ACT055_PUBLISHER.json'
    assert proof(publisher_path) == publisher['publisher_receipt']
    receipt = read(publisher_path)
    assert receipt['schema'] == 'ACT055_CLOUD_PUBLISHER_V1'
    assert receipt['status'] == publisher_observation['publisher_status']
    assert receipt['source'] == identity and receipt['freeze'] == config['freeze_proof']
    assert receipt['scientific_calls'] == 0 and receipt['automatic_replay'] is False
    assert receipt['original_files'] == len(names) and receipt['completed_units'] == 16
    archive = publisher_observation['archive']
    assert receipt['archive_sha256'] == archive['sha256']
    bodies = {}
    for name in (*RECEIPTS, *paths):
        with (observed / name).open('rb') as stream:
            bodies[name] = stream.read(MAX_JSON_BYTES + 1)
    adoption = dict(schema='ACT055_LEGACY_ADOPTION_V1', status='ACT055_LEGACY_CLOUD_ADOPTED',
                    original=original, publisher=publisher, archive=archive,
                    original_compact=original_compact, automatic_replay=False)
    with lock(HERE / '.act_chain.lock'):
        target = acceptance_path(55)
        if target.is_file():
            existing = adopted_055()
            assert existing and all(existing[key] == value for key, value in adoption.items())
            verify_drive_object(archive, drive_metadata(archive['name']))
            return read(target)
        assert LEGACY_055_OUTPUT.parent.is_dir()
        return _commit_compact(55, package, identity, names, bodies, LEGACY_055_OUTPUT, adoption=adoption)


def accept_published(revision, config_path, observation):
    """Accept a newer canonical compute Save after its separate publisher verifies Drive."""
    from common import reference, transaction
    from publish_legacy055 import KERNEL_ID, REF

    assert revision >= 56 and observation['publisher_status'] == f'ACT{revision:03}_PUBLISHER_PASS'
    config = read(config_path)
    package = prepared(revision)
    assert config['schema'] == 'ACT_COMPUTE_CLOUD_ACCEPTANCE_INPUT_V1'
    assert config['revision'] == revision and config['automatic_replay'] is False
    assert config['freeze_proof'] == proof(package / 'FREEZE.json')
    assert config['freeze'] == read(package / 'FREEZE.json')
    assert config['freeze']['drive_export_mode'] == 'separate_cloud_publisher'
    payload = package / 'delta_input/PAYLOAD.json'
    assert config['payload_proof'] == config['freeze']['payload'] == proof(payload)
    assert config['payload'] == read(payload)
    saved_path = transaction(revision) / 'SAVE_RESPONSE.json'
    saved = read(saved_path)
    identity = config['identity']
    assert config['save_response_proof'] == proof(saved_path)
    assert (identity['ref'], identity['kernel_id'], identity['version']) == (
        reference(revision), saved['kernelId'], saved['versionNumber'])
    assert identity['provider_status'] in ('COMPLETE', 'ERROR', 'CANCELLED') and identity['version'] == 1
    assert identity['frozen_notebook'] == proof(package / 'kernel/notebook.ipynb')
    assert re.fullmatch(r'[0-9a-f]{64}', identity['source_sha256'])
    assert saved['ref'].removeprefix('/code/') == identity['ref']
    assert config['mount_ref'] == identity['ref'] + '/1'
    observed = Path(observation['compact_path']).resolve()
    run = observed.parent
    assert run.parent == (ROOT / '.runtime/act_cloud_first').resolve()
    assert observed.name == f'v{observation["version"]}'
    attempt = read(run / 'SAVE_ATTEMPT.json')
    assert run.name == f'batch{revision:03}_publisher_from_v{attempt["from_version"]}'
    assert (attempt['ref'], attempt['kernel_id']) == (REF, KERNEL_ID)
    assert (observation['ref'], observation['kernel_id'], observation['provider_status']) == (
        attempt['ref'], attempt['kernel_id'], 'COMPLETE')
    assert re.fullmatch(r'[0-9a-f]{64}', observation['source_sha256'])
    assert not attempt['background'] and observation['version'] == attempt['expected_version'] + 1
    assert attempt['scientific_calls'] == 0 and attempt['automatic_replay'] is False
    assert proof(config_path) == attempt['config'] and attempt['mount_ref'] == config['mount_ref']
    assert attempt['source'] == observation['staged_notebook'] == proof(run / 'notebook.ipynb')
    publisher_path = observed / f'ACT{revision:03}_PUBLISHER.json'
    assert proof(publisher_path) == observation['publisher_receipt']
    publisher_receipt = read(publisher_path)
    assert publisher_receipt['schema'] == f'ACT{revision:03}_CLOUD_PUBLISHER_V1'
    assert publisher_receipt['source'] == identity and publisher_receipt['freeze'] == config['freeze_proof']
    assert publisher_receipt['status'] == observation['publisher_status']
    assert publisher_receipt['scientific_calls'] == 0 and publisher_receipt['automatic_replay'] is False
    assert publisher_receipt['archive_sha256'] == observation['archive']['sha256']
    names = set(config['expected_names'])
    assert len(names) == len(config['expected_names']) == publisher_receipt['original_files']
    load_receiver().check_names(names)
    home, paths = compact_paths(names)
    assert home == config['home_name']
    assert set(config['original_compact']) == {*paths, f'{home}/NATIVE_TERMINAL.json'}
    bodies = {}
    for name in (*RECEIPTS, *paths):
        with (observed / name).open('rb') as stream:
            bodies[name] = stream.read(MAX_JSON_BYTES + 1)
    files, archive = manifest_for(revision, json.loads(bodies[RECEIPTS[0]]), names)
    assert archive == observation['archive']
    assert all(files[name] == expected for name, expected in config['original_compact'].items())
    assert json.loads(bodies[RECEIPTS[1]])['completed_units'] == config['completed_units']
    assert publisher_receipt['completed_units'] == len(config['completed_units'])
    publication = {key: observation[key] for key in ('ref', 'kernel_id', 'version', 'provider_status',
                                                    'source_sha256', 'staged_notebook', 'publisher_receipt')}
    publication['input_config'] = attempt['config']
    out = ROOT / f'.runtime/act_cloud_first/act{revision:03}_native_recovery001'
    with lock(HERE / '.act_chain.lock'):
        target = acceptance_path(revision)
        if target.is_file():
            existing = read(target)
            assert existing['cloud_storage']['publisher'] == publication
            assert existing['cloud_storage']['archive'] == archive
            verify_drive_object(archive, drive_metadata(archive['name']))
            return existing
        return _commit_compact(revision, package, identity, names, bodies, out, publication=publication)
