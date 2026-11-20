"""Publish exact ACT compute outputs from Kaggle without starting a worker."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
CHAIN = HERE.parent / 'finite_chain'
sys.path.insert(0, str(CHAIN))
from common import ROOT, proof, put, read

REF = 'lotus30/act055-cloud-editor-retry-20261108'
KERNEL_ID = 143349388
BASE_VERSION = 6
RUN = ROOT / '.runtime/act_cloud_first/legacy055_publisher_001'
RECEIPT = 'ACT055_PUBLISHER.json'

def publisher_run(revision, base_version):
    if revision >= 56:
        return RUN.with_name(f'batch{revision:03}_publisher_from_v{base_version}')
    if base_version == 7:
        return RUN.with_name('legacy055_publisher_002')
    return RUN


CELL = '''
import base64
import json
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import zlib

from_config = json.loads(zlib.decompress(base64.b85decode(CONFIG)))
revision = from_config['freeze']['revision']
working = Path('/kaggle/working')
receipt = working / f'ACT{revision:03}_PUBLISHER.json'
binding = dict(schema=f'ACT{revision:03}_CLOUD_PUBLISHER_V1', source=from_config['identity'],
               freeze=from_config['freeze_proof'], original_files=len(from_config['expected_names']),
               scientific_calls=0, automatic_replay=False)


def publish(workspace):
    config = from_config
    binding['stage'] = 'mount'
    for name, source in config['modules'].items():
        (workspace / name).write_text(source, encoding='utf8')
    sys.path.insert(0, str(workspace))
    from assemble_history import proof
    from drive_export import DEFAULT_FOLDER_ID, check_destination, export_directory
    from native_evidence import verify_native
    from trace_summary import summarize_committed

    mounts = Path('/kaggle/input')
    home_name = config['home_name']
    scope_name = home_name + '/FORMAL_SCOPE.json'
    expected = config['original_compact'][scope_name]
    hits = [path for path in mounts.rglob('FORMAL_SCOPE.json')
            if path.parent.name == home_name and proof(path) == expected]
    assert len(hits) == 1, 'Exact ACT scope mount is absent or ambiguous'
    home = hits[0].parent
    root = home.parent
    binding['stage'] = 'mounted_members'
    members = {name: root / name for name in config['expected_names']}
    assert all(path.is_file() and not path.is_symlink()
               and path.resolve().is_relative_to(root.resolve()) for path in members.values())
    for name, expected in config['original_compact'].items():
        assert proof(members[name]) == expected, name
    assert sum(path.stat().st_size for path in members.values()) <= 1024 ** 3

    binding['stage'] = 'drive_admission'
    try:
        check_destination(DEFAULT_FOLDER_ID)
    except Exception as error:
        return dict(binding, status='DRIVE_ADMISSION_FAILED', error_type=type(error).__name__)
    binding['stage'] = 'native_evidence'
    native = verify_native(revision, home, config['freeze'], config['payload'], **config['arguments'])
    if config['freeze']['publish_relay']:
        from history_pack import unpack_pack
        unpack_pack(members['ACT_HISTORY.tar.gz.bin'], workspace / 'verified_history', config['history_nodes'])
    binding['stage'] = 'trace_summary'
    trace = summarize_committed(home)
    binding['stage'] = 'archive'
    archive_root = workspace / 'raw'
    for name, path in members.items():
        destination = archive_root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    archived = export_directory(archive_root, revision, working / 'ACT_DRIVE_EXPORT.json',
                                folder_id=DEFAULT_FOLDER_ID)
    if archived['status'] != 'DRIVE_EXPORT_FULL_BYTE_SHA_COMMITTED':
        return dict(binding, status=archived['status'], failed_stage=archived['failed_stage'])
    assert {item['name'] for item in archived['archive']['files']} == set(members)
    binding['stage'] = 'compact_results'
    digest = archived['archive']['sha256']
    for name, value in (
        ('ACT_NATIVE_EVIDENCE.json', dict(schema='ACT_CLOUD_NATIVE_EVIDENCE_V1', revision=revision,
            archive_sha256=digest, completed_units=native['completed'],
            native_commits=native['commits'], costs_new=native['costs'],
            history_relay_verified=config['freeze']['publish_relay'])),
        ('ACT_TRACE_SUMMARY.json', dict(schema='ACT_COMPACT_TRACE_SUMMARY_V1', revision=revision,
            archive_sha256=digest, rows=trace)),
    ):
        (working / name).write_text(json.dumps(value), encoding='utf8')
    for name in (scope_name, home_name + '/formal_work/WORKER_TERMINAL.json'):
        target = working / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(members[name], target)
    return dict(binding, status=f'ACT{revision:03}_PUBLISHER_PASS', archive_sha256=digest,
                completed_units=len(native['completed']))


def timeout(*_):
    raise TimeoutError('ACT cloud publisher deadline')


signal.signal(signal.SIGALRM, timeout)
signal.alarm(960)
try:
    if receipt.exists() or (working / 'ACT_DRIVE_EXPORT.json').exists():
        raise FileExistsError('Reconcile existing ACT publisher output')
    try:
        with tempfile.TemporaryDirectory(prefix=f'act{revision:03}-publisher-') as temp:
            result = publish(Path(temp))
    except (AssertionError, OSError, ValueError) as error:
        result = dict(binding, status='PUBLISHER_FAILED', error_type=type(error).__name__)
    with receipt.open('x', encoding='utf8') as stream:
        json.dump(result, stream)
    print(result['status'])
finally:
    signal.alarm(0)
'''


def notebook(config):
    config = {**config, 'modules': {**config['modules'],
              'drive_export.py': (ROOT / 'research/act_cloud_first/drive_export.py').read_text('utf8')}}
    encoded = base64.b85encode(zlib.compress(json.dumps(config).encode())).decode()
    code = f'CONFIG = {encoded!r}\n' + CELL
    compile(code, REF, 'exec')
    return dict(nbformat=4, nbformat_minor=5,
                metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                cells=[dict(cell_type='code', id=f'act{config["freeze"]["revision"]:03}-cloud-publisher', execution_count=None,
                            metadata={}, outputs=[], source=code.splitlines(True))])


def stage(api, config_path, *, run, base_version):
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest,
        ApiSaveKernelRequest, KernelExecutionType,
    )
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport

    config = read(config_path)
    revision = config['freeze']['revision']
    folder = publisher_run(revision, base_version)
    if folder.exists():
        raise FileExistsError('Publisher already staged or attempted. Reconcile the same Save.')
    query = ApiGetKernelRequest()
    status_query = ApiGetKernelSessionStatusRequest()
    for request in (query, status_query):
        request.user_name, request.kernel_slug = REF.split('/')
    status_query.version_label = f'v{base_version}'
    current = sdk_read(api, 'get_kernel', query).metadata
    assert (current.ref, current.id, current.current_version_number) == (REF, KERNEL_ID, base_version)
    assert current.is_private and current.kernel_type == 'notebook'
    status = sdk_read(api, 'get_kernel_session_status', status_query).status.name
    if revision >= 56:
        from common import acceptance_path, require_running_allowed
        require_running_allowed(revision)
        prior = read(acceptance_path(revision - 1))
        previous_publisher = prior['cloud_storage']['publisher']
        assert (previous_publisher['ref'], previous_publisher['kernel_id'], previous_publisher['version']) == (
            REF, KERNEL_ID, base_version)
        assert status == 'COMPLETE' and not run
        assert config['mount_ref'] == config['identity']['ref'] + '/1'
    elif base_version == BASE_VERSION:
        assert status == 'ERROR'
    else:
        previous = read(folder.parent / 'legacy055_publisher_001/v7' / RECEIPT)
        assert status == 'COMPLETE' and previous['status'] == 'PUBLISHER_FAILED'
        output_query = ApiListKernelSessionOutputRequest()
        output_query.user_name, output_query.kernel_slug = REF.split('/')
        output_query.version_label, output_query.page_size = 'v7', 100
        with api.build_kaggle_client() as client:
            outputs = client.kernels.kernels_api_client.list_kernel_session_output(output_query)
        assert not outputs.next_page_token and {item.file_name for item in outputs.files} == {RECEIPT}

    if revision == 55:
        assert (config['identity']['kernel_id'], config['identity']['version']) == (143414536, 1)
        assert config['mount_ref'] == 'lotus30/doastra-act-t4-fp32-native-20261104-055-legacy/1'
    request = ApiSaveKernelRequest()
    request.id = KERNEL_ID
    request.slug = REF
    request.new_title = current.title
    request.text = json.dumps(notebook(config))
    request.language = 'python'
    request.kernel_type = 'notebook'
    request.is_private = True
    request.enable_gpu = request.enable_tpu = False
    request.enable_internet = True
    request.kernel_data_sources = [config['mount_ref']]
    request.session_timeout_seconds = 1200
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL if run else KernelExecutionType.QUICK_SAVE

    folder.mkdir(parents=True)
    source_path = folder / 'notebook.ipynb'
    source_path.write_text(request.text, encoding='utf8')
    if revision >= 56:
        require_running_allowed(revision)
    put(folder / 'SAVE_ATTEMPT.json', dict(ref=REF, kernel_id=KERNEL_ID, from_version=base_version,
        expected_version=base_version + 1, mount_ref=config['mount_ref'], config=proof(config_path),
        source=proof(source_path), scientific_calls=0, automatic_replay=False, background=run))
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    put(folder / 'SAVE_RESPONSE.json', saved)
    assert saved['kernelId'] == KERNEL_ID and saved['versionNumber'] == base_version + 1
    assert saved['ref'].removeprefix('/code/').lstrip('/') == REF
    assert not any(value for key, value in saved.items() if key.startswith('invalid'))
    return saved


def observe(api, config_path, version, *, base_version):
    import requests
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest,
    )
    from accept_cloud import (RECEIPTS, content_proof, drive_metadata, manifest_for, persist, read_small,
                              verify_drive_object, verify_rows)
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    sys.path.insert(0, str(ROOT / 'reports/three_lines_completion_20261031'))
    from live_relay_pin import notebook_equivalent

    config = read(config_path)
    revision = config['freeze']['revision']
    folder = publisher_run(revision, base_version)
    receipt_name = f'ACT{revision:03}_PUBLISHER.json'
    pass_status = f'ACT{revision:03}_PUBLISHER_PASS'
    attempt = read(folder / 'SAVE_ATTEMPT.json')
    assert proof(config_path) == attempt['config']
    assert version >= attempt['expected_version']
    if revision >= 56:
        assert version <= attempt['expected_version'] + 1
    staged = folder / 'notebook.ipynb'
    assert proof(staged) == attempt['source']
    query = ApiGetKernelRequest()
    status_query = ApiGetKernelSessionStatusRequest()
    for request in (query, status_query):
        request.user_name, request.kernel_slug = REF.split('/')
        request.version_label = f'v{version}'
    actual = sdk_read(api, 'get_kernel', query)
    assert (actual.metadata.ref, actual.metadata.id, actual.metadata.current_version_number) == (REF, KERNEL_ID, version)
    assert actual.metadata.is_private and not actual.metadata.enable_gpu and actual.metadata.enable_internet
    actual_source = actual.blob.source
    assert actual.metadata.kernel_data_sources in ([config['mount_ref']], [config['mount_ref'].rsplit('/', 1)[0]])
    if version > attempt['expected_version']:
        # The editor added language metadata and serialized the same cell as nbformat 4.4.
        editor = json.loads(actual_source)
        language = editor['metadata'].pop('language_info', None)
        if language is not None:
            assert language in ({'name': ''}, {'name': 'python'})
        if editor['nbformat_minor'] == 4:
            editor['nbformat_minor'] = 5
        actual_source = json.dumps(editor)
    assert notebook_equivalent(actual_source, staged.read_text('utf8'))
    status = sdk_read(api, 'get_kernel_session_status', status_query).status.name
    result = dict(ref=REF, kernel_id=KERNEL_ID, version=version, provider_status=status)
    if status != 'COMPLETE':
        return result
    output_query = ApiListKernelSessionOutputRequest()
    output_query.user_name, output_query.kernel_slug = REF.split('/')
    output_query.version_label, output_query.page_size = f'v{version}', 100
    with api.build_kaggle_client() as client:
        listing = client.kernels.kernels_api_client.list_kernel_session_output(output_query)
    assert not listing.next_page_token
    urls = {item.file_name: item.url for item in listing.files}
    assert len(urls) == len(listing.files)
    observed = folder / f'v{version}'
    with requests.Session() as session:
        if receipt_name not in urls and not attempt['background'] and version == attempt['expected_version']:
            return dict(result, publisher_status='EDITOR_SAVE_AND_RUN_REQUIRED')
        publisher_body = read_small(session, urls[receipt_name])
        publisher = json.loads(publisher_body)
        assert publisher['schema'] == f'ACT{revision:03}_CLOUD_PUBLISHER_V1'
        assert publisher['source'] == config['identity'] and publisher['freeze'] == config['freeze_proof']
        assert publisher['original_files'] == len(config['expected_names'])
        assert publisher['scientific_calls'] == 0 and publisher['automatic_replay'] is False
        persist(observed / receipt_name, publisher_body)
        if publisher['status'] != pass_status:
            if RECEIPTS[0] in urls:
                persist(observed / RECEIPTS[0], read_small(session, urls[RECEIPTS[0]]))
            return dict(result, publisher_status=publisher['status'], stage=publisher.get('stage'),
                        failed_stage=publisher.get('failed_stage'), error_type=publisher.get('error_type'))
        home = config['home_name']
        scope_name = home + '/FORMAL_SCOPE.json'
        terminal_name = home + '/formal_work/WORKER_TERMINAL.json'
        bodies = {name: read_small(session, urls[name]) for name in (*RECEIPTS, scope_name, terminal_name)}
    archive, native, trace = (json.loads(bodies[name]) for name in RECEIPTS)
    files, uploaded = manifest_for(revision, archive, set(config['expected_names']))
    assert uploaded['sha256'] == publisher['archive_sha256']
    for name in (scope_name, terminal_name):
        assert content_proof(bodies[name]) == files[name] == config['original_compact'][name]
    verify_rows(config['freeze'], uploaded, native, trace, json.loads(bodies[terminal_name]), files, home)
    assert len(native['completed_units']) == publisher['completed_units']
    verify_drive_object(uploaded, drive_metadata(uploaded['name']))
    for name, body in bodies.items():
        persist(observed / name, body)
    return dict(result, publisher_status=publisher['status'], archive=uploaded, compact_path=str(observed),
                source_sha256=hashlib.sha256(actual.blob.source.encode()).hexdigest(),
                staged_notebook=proof(staged), publisher_receipt=content_proof(publisher_body))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'stage', 'run', 'observe', 'accept'))
    parser.add_argument('config', type=Path)
    parser.add_argument('--base-version', type=int, default=BASE_VERSION)
    parser.add_argument('--version', type=int)
    args = parser.parse_args()
    revision = read(args.config)['freeze']['revision']
    if args.action == 'check':
        print(json.dumps(dict(notebook_bytes=len(json.dumps(notebook(read(args.config))).encode()), scientific_calls=0)))
    else:
        from research.kaggle_adapter_20261024.account import authenticated_api

        api = authenticated_api()
        if args.action in ('observe', 'accept'):
            result = observe(api, args.config, args.version or args.base_version + 1, base_version=args.base_version)
            if args.action == 'accept':
                from accept_cloud import accept_adopted_055, accept_published
                from science import analyze

                accepted = accept_adopted_055(args.config, result) if revision == 55 else accept_published(
                    revision, args.config, result)
                analyze(revision)
                result['partition'] = accepted['formal_partition_after']
        else:
            from common import lock

            with lock(CHAIN / '.act_chain.lock'):
                result = stage(api, args.config, run=args.action == 'run', base_version=args.base_version)
        print(json.dumps(result))
