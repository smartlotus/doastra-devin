"""Prepare an exact ACT compute archive on a private Kaggle CPU run."""

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
from urllib.parse import urlsplit
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'finite_chain'))

from accept_cloud import compact_paths, content_proof, persist, read_small, verify_rows
from collect import load_receiver
from common import ROOT, prepared, proof, put, read, reference, transaction
from build_compute_cloud_input import SCHEMA, TERMINAL
from live_relay_pin import notebook_equivalent

READY = 'ACT_TRANSFER_READY.json'
NATIVE = 'ACT_NATIVE_EVIDENCE.json'
TRACE = 'ACT_TRACE_SUMMARY.json'
PASS = 'ACT_COMPUTE_ARCHIVE_READY'
MAX_ARCHIVE = 1024 ** 3
LEASE_SECONDS = 1200

CELL = '''
import base64, hashlib, json, signal, sys, tarfile, tempfile, zlib
from pathlib import Path
import shutil

config = json.loads(zlib.decompress(base64.b85decode(CONFIG)))
revision = config['revision']
working = Path('/kaggle/working')
receipt = working / 'ACT_TRANSFER_READY.json'
binding = dict(schema='ACT_COMPUTE_TRANSFER_READY_V1', revision=revision, source=config['identity'],
               freeze=config['freeze_proof'], input_config=CONFIG_PROOF,
               original_files=len(config['expected_names']), scientific_calls=0, automatic_replay=False)


def pack(workspace):
    binding['stage'] = 'mount'
    for name, source in config['modules'].items():
        (workspace / name).write_text(source, encoding='utf8')
    sys.path.insert(0, str(workspace))
    from assemble_history import proof
    from native_evidence import verify_native
    from trace_summary import summarize_committed

    home_name = config['home_name']
    scope_name = home_name + '/FORMAL_SCOPE.json'
    terminal_name = home_name + '/formal_work/WORKER_TERMINAL.json'
    hits = [path for path in Path('/kaggle/input').rglob('FORMAL_SCOPE.json')
            if path.parent.name == home_name and proof(path) == config['original_compact'][scope_name]]
    assert len(hits) == 1, 'Exact ACT scope mount is absent or ambiguous'
    home = hits[0].parent
    root = home.parent.resolve()
    members = {name: root / name for name in config['expected_names']}
    assert all(path.is_file() and not path.is_symlink()
               and path.resolve().is_relative_to(root) for path in members.values())
    for name, expected in config['original_compact'].items():
        assert proof(members[name]) == expected, name
    assert sum(path.stat().st_size for path in members.values()) <= 1024 ** 3

    binding['stage'] = 'native_evidence'
    native = verify_native(revision, home, config['freeze'], config['payload'], **config['arguments'])
    assert native['completed'] == config['completed_units']
    relay = config['freeze']['publish_relay']
    if relay:
        from history_pack import unpack_pack
        unpack_pack(members['ACT_HISTORY.tar.gz.bin'], workspace / 'verified_history', config['history_nodes'])
    trace = summarize_committed(home)
    assert [row['id'] for row in trace] == native['completed']

    binding['stage'] = 'archive'
    partial = workspace / 'ACT_ARCHIVE.tar.gz'
    manifest = {name: proof(path) for name, path in members.items()}
    with tarfile.open(partial, 'w:gz') as stream:
        for name, path in members.items():
            stream.add(path, arcname=name, recursive=False)
    with tarfile.open(partial, 'r:gz') as stream:
        seen = set()
        for entry in stream:
            assert entry.isfile() and entry.name not in seen and entry.name in manifest
            with stream.extractfile(entry) as raw:
                digest = hashlib.sha256()
                size = 0
                for block in iter(lambda: raw.read(4 << 20), b''):
                    digest.update(block)
                    size += len(block)
            assert manifest[entry.name] == dict(bytes=size, sha256=digest.hexdigest())
            seen.add(entry.name)
        assert seen == set(manifest)
    archive = proof(partial)
    assert 0 < archive['bytes'] <= 1024 ** 3
    archive_sha = archive['sha256']
    name = f'doastra_act_{revision:03}_{archive_sha[:16]}.tar.gz'
    archive.update(name=name, files=[dict(name=member, **expected) for member, expected in manifest.items()])
    archive_path = working / name
    assert not archive_path.exists()
    partial.rename(archive_path)

    binding['stage'] = 'compact_results'
    for name, value in (
        ('ACT_NATIVE_EVIDENCE.json', dict(schema='ACT_CLOUD_NATIVE_EVIDENCE_V1', revision=revision,
            archive_sha256=archive_sha, completed_units=native['completed'], native_commits=native['commits'],
            costs_new=native['costs'], history_relay_verified=relay)),
        ('ACT_TRACE_SUMMARY.json', dict(schema='ACT_COMPACT_TRACE_SUMMARY_V1', revision=revision,
            archive_sha256=archive_sha, rows=trace)),
    ):
        with (working / name).open('x', encoding='utf8') as stream:
            json.dump(value, stream)
    for name in (scope_name, terminal_name):
        target = working / name
        target.parent.mkdir(parents=True, exist_ok=True)
        assert not target.exists()
        shutil.copyfile(members[name], target)
    return dict(binding, status='ACT_COMPUTE_ARCHIVE_READY', archive=archive,
                completed_units=native['completed'])


def deadline(*_):
    raise TimeoutError('ACT CPU pack deadline')


signal.signal(signal.SIGALRM, deadline)
signal.alarm(960)
try:
    assert not receipt.exists()
    try:
        with tempfile.TemporaryDirectory(prefix='act-pack-', dir=working) as temp:
            result = pack(Path(temp))
    except (AssertionError, OSError, ValueError) as error:
        result = dict(binding, status='ACT_COMPUTE_PACK_FAILED', error_type=type(error).__name__)
    with receipt.open('x', encoding='utf8') as stream:
        json.dump(result, stream)
    print(result['status'])
finally:
    signal.alarm(0)
'''


def setup(config_path):
    config = read(config_path)
    revision = config['revision']
    assert type(revision) is int and 56 <= revision < 1000 and config['schema'] == SCHEMA
    freeze = config['freeze']
    identity = config['identity']
    package = prepared(revision)
    assert freeze == read(package / 'FREEZE.json')
    assert config['freeze_proof'] == proof(package / 'FREEZE.json')
    assert freeze['revision'] == revision and freeze['drive_export_mode'] == 'separate_cloud_publisher'
    assert identity['ref'] == freeze['ref'] == reference(revision)
    assert identity['provider_status'] in TERMINAL and identity['version'] == 1
    assert config['mount_ref'] == identity['ref'] + '/1'
    assert config['automatic_replay'] is False
    save_path = transaction(revision) / 'SAVE_RESPONSE.json'
    save = read(save_path)
    assert config['save_response_proof'] == proof(save_path)
    assert (save['ref'], save['kernelId'], save['versionNumber']) == ('/code/' + identity['ref'], identity['kernel_id'], 1)
    names = config['expected_names']
    load_receiver().check_names(names)
    home, paths = compact_paths(names)
    assert config['home_name'] == home
    assert set(config['original_compact']) == {*paths, f'{home}/NATIVE_TERMINAL.json'}
    assert config['completed_units'] and config['completed_units'] == freeze['selected'][:len(config['completed_units'])]
    suffix = config['freeze_proof']['sha256'][:12]
    ref = f'lotus30/doastra-act-api-pack-{revision:03}-{suffix}'
    run = ROOT / f'.runtime/act_cloud_first/pack{revision:03}_{suffix}'
    return config, ref, run


def notebook(config, config_proof):
    encoded = base64.b85encode(zlib.compress(json.dumps(config).encode())).decode()
    code = f'CONFIG = {encoded!r}\nCONFIG_PROOF = {config_proof!r}\n' + CELL
    compile(code, '<ACT CPU packer>', 'exec')
    return dict(nbformat=4, nbformat_minor=5,
                metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                cells=[dict(cell_type='code', id='act-cloud-packer', execution_count=None,
                            metadata={}, outputs=[], source=code.splitlines(True))])


def kernel_query(cls, ref):
    request = cls()
    request.user_name, request.kernel_slug = ref.split('/')
    request.version_label = 'v1'
    return request


def submit(api, config_path):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiSaveKernelRequest, KernelExecutionType
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport

    config, ref, run = setup(config_path)
    if run.exists():
        raise FileExistsError('ACT pack Save already staged or attempted. Observe the same run.')
    identity = config['identity']
    original = sdk_read(api, 'get_kernel', kernel_query(ApiGetKernelRequest, identity['ref']))
    meta = original.metadata
    assert (meta.ref, meta.id, meta.current_version_number, meta.is_private) == (identity['ref'], identity['kernel_id'], 1, True)
    assert hashlib.sha256(original.blob.source.encode()).hexdigest() == identity['source_sha256']
    absence = targeted_absence(api, ref, identity)
    config_proof = proof(config_path)
    request = ApiSaveKernelRequest()
    request.slug = ref
    request.new_title = ref.split('/')[1]
    request.text = json.dumps(notebook(config, config_proof))
    request.language = 'python'
    request.kernel_type = 'notebook'
    request.is_private = True
    request.enable_gpu = request.enable_tpu = request.enable_internet = False
    request.kernel_data_sources = [config['mount_ref']]
    request.session_timeout_seconds = LEASE_SECONDS
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    run.mkdir(parents=True)
    staged = run / 'notebook.ipynb'
    persist(staged, request.text.encode())
    put(run / 'SAVE_ATTEMPT.json', dict(ref=ref, expected_version=1, config=config_proof,
        source=proof(staged), mount_ref=config['mount_ref'], absence=absence,
        scientific_calls=0, automatic_replay=False))
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    put(run / 'SAVE_RESPONSE.json', saved)
    assert saved['ref'] == '/code/' + ref and saved['versionNumber'] == 1 and saved['kernelId'] > 0
    assert not any(value for key, value in saved.items() if key.startswith('invalid'))
    return dict(ref=ref, kernel_id=saved['kernelId'], version=1, provider_status='SUBMITTED')


def check_ready(config, ready):
    archive = ready['archive']
    digest = archive['sha256']
    assert re.fullmatch(r'[0-9a-f]{64}', digest)
    assert archive['name'] == f'doastra_act_{config["revision"]:03}_{digest[:16]}.tar.gz'
    assert type(archive['bytes']) is int and 0 < archive['bytes'] <= MAX_ARCHIVE
    rows = archive['files']
    names = [row['name'] for row in rows]
    assert sorted(names) == config['expected_names']
    for row in rows:
        assert type(row['bytes']) is int and row['bytes'] >= 0
        assert re.fullmatch(r'[0-9a-f]{64}', row['sha256'])
    files = {row['name']: {key: row[key] for key in ('bytes', 'sha256')} for row in rows}
    for name, expected in config['original_compact'].items():
        assert files[name] == expected, name
    return archive, files


def observe(api, config_path):
    import requests
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelFilesRequest, ApiListKernelSessionOutputRequest,
    )
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    config, ref, run = setup(config_path)
    attempt = read(run / 'SAVE_ATTEMPT.json')
    saved = read(run / 'SAVE_RESPONSE.json')
    staged = run / 'notebook.ipynb'
    assert attempt['ref'] == ref and saved['ref'] == '/code/' + ref
    assert attempt['expected_version'] == saved['versionNumber'] == 1
    assert attempt['mount_ref'] == config['mount_ref'] and attempt['config'] == proof(config_path)
    assert attempt['source'] == proof(staged) and attempt['scientific_calls'] == 0 and attempt['automatic_replay'] is False
    actual = sdk_read(api, 'get_kernel', kernel_query(ApiGetKernelRequest, ref))
    meta = actual.metadata
    assert (meta.ref, meta.id, meta.current_version_number, meta.is_private) == (ref, saved['kernelId'], 1, True)
    assert not (meta.enable_gpu or meta.enable_tpu or meta.enable_internet)
    assert meta.kernel_data_sources == [config['identity']['ref']] and not meta.dataset_data_sources
    assert notebook_equivalent(actual.blob.source, staged.read_text(encoding='utf8'))
    status = sdk_read(api, 'get_kernel_session_status', kernel_query(ApiGetKernelSessionStatusRequest, ref)).status.name
    source_sha256 = hashlib.sha256(actual.blob.source.encode()).hexdigest()
    result = dict(ref=ref, kernel_id=meta.id, version=1, provider_status=status, source_sha256=source_sha256)
    if status != 'COMPLETE':
        return result

    receiver = load_receiver()
    owner, slug = ref.split('/')
    with api.build_kaggle_client() as client:
        http = client.http_client()
        http._init_session()
        send = http._session.send

        def bounded_send(request, **options):
            return send(request, timeout=(15, 30), **options)

        http._session.send = bounded_send
        service = client.kernels.kernels_api_client
        listed, _ = receiver.pages(service, ApiListKernelFilesRequest, 'list_kernel_files', owner, slug, 'name')
        entries, _ = receiver.pages(service, ApiListKernelSessionOutputRequest, 'list_kernel_session_output', owner, slug, 'file_name')
    urls = {entry['name']: entry['url'] for entry in entries}
    assert len(urls) == len(entries)
    receiver.check_names(urls)
    assert Counter(PurePosixPath(name).name for name in urls) == Counter(row['name'] for row in listed)
    out = run / 'v1'
    with requests.Session() as session:
        ready_body = read_small(session, urls[READY])
        ready = json.loads(ready_body)
        assert ready['schema'] == 'ACT_COMPUTE_TRANSFER_READY_V1' and ready['revision'] == config['revision']
        assert ready['source'] == config['identity'] and ready['freeze'] == config['freeze_proof']
        assert ready['input_config'] == attempt['config'] and ready['original_files'] == len(config['expected_names'])
        assert ready['scientific_calls'] == 0 and ready['automatic_replay'] is False
        if ready['status'] != PASS:
            persist(out / READY, ready_body)
            return dict(result, pack_status=ready['status'], failed_stage=ready['stage'], error_type=ready.get('error_type'))
        archive, files = check_ready(config, ready)
        home, paths = compact_paths(config['expected_names'])
        assert set(urls) == {READY, NATIVE, TRACE, archive['name'], *paths}
        bodies = {name: read_small(session, urls[name]) for name in (NATIVE, TRACE, *paths)}
    for name in paths:
        assert content_proof(bodies[name]) == files[name]
    native, trace = (json.loads(bodies[name]) for name in (NATIVE, TRACE))
    verify_rows(config['freeze'], archive, native, trace, json.loads(bodies[paths[1]]), files, home)
    assert native['completed_units'] == ready['completed_units'] == config['completed_units']
    url = urls[archive['name']]
    parsed = urlsplit(url)
    assert parsed.scheme == 'https' and parsed.hostname and not (parsed.username or parsed.password or parsed.fragment)
    for name, body in {READY: ready_body, **bodies}.items():
        persist(out / name, body)
    return dict(result, archive=archive, source_url=url, compact_path=str(out), pack_status=PASS)


def main():
    import requests
    from research.kaggle_adapter_20261024.account import authenticated_api

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'submit', 'observe'))
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    try:
        if args.action == 'check':
            config, ref, _ = setup(args.config)
            source = notebook(config, proof(args.config))
            result = dict(ref=ref, source_bytes=len(json.dumps(source).encode()), scientific_calls=0)
        else:
            api = authenticated_api()
            result = globals()[args.action](api, args.config)
    except requests.RequestException as exc:
        status = getattr(exc.response, 'status_code', None)
        raise SystemExit(f'ACT pack provider operation failed ({type(exc).__name__}, HTTP {status})') from None
    result.pop('source_url', None)
    if 'archive' in result:
        result['archive'] = {key: result['archive'][key] for key in ('name', 'bytes', 'sha256')}
    print(json.dumps(result))


if __name__ == '__main__':
    main()
