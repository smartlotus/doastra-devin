"""One bounded private CPU audit of ACT043..054 missing local raw originals.

The sole locally downloaded provider output is ACT_MISSING_LOCAL_CLOUD_AUDIT.json.
This is an original-evidence audit, never a replacement acceptance or rerun.
"""
import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'finite_chain'))
from common import ROOT, RECOVERY, CONTRACT, UNKNOWN, acceptance_chain, acceptance_path, prepared, proof, put, read
sys.path.insert(0, str(RECOVERY.parent.parent))
from accept_cloud import persist, read_small

RECEIPT = 'ACT_MISSING_LOCAL_CLOUD_AUDIT.json'
SCHEMA = 'ACT_MISSING_LOCAL_ORIGINALS_CLOUD_REHASH_V1'
CONFIG = ROOT / '.runtime/act_cloud_first/audit043_054/CONFIG.json'
EVIDENCE = HERE / 'evidence043_054'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def build_config():
    chain = acceptance_chain(54)
    inherited = []
    records = {}
    for revision, record in chain:
        if revision >= 43:
            native_path = prepared(revision) / 'delta_input/native.py'
            freeze = read(prepared(revision) / 'FREEZE.json')
            assert proof(native_path) == freeze['runtime_sources']['native.py']
            records[str(revision)] = dict(record=record, acceptance=proof(acceptance_path(revision)),
                inherited_native_commits=list(inherited), native_source=native_path.read_text('utf8'))
        inherited.extend(record['native_commits'])
    assert set(records) == {str(r) for r in range(43, 55)}
    trace_source = (HERE.parent / 'finite_chain/runtime/trace_summary.py').read_text('utf8')
    runtime_source = (HERE / 'audit_runtime.py').read_text('utf8')
    return dict(schema=SCHEMA, contract_sha256=CONTRACT, unknown=UNKNOWN, records=records,
                runtime_source=runtime_source, trace_source=trace_source,
                kernel_sources=[r['record']['identity']['ref'] + '/1' for r in records.values()],
                scientific_calls=0, automatic_replay=False)


def setup(config_path=CONFIG):
    config_path = Path(config_path)
    config = read(config_path)
    assert config == build_config(), 'Audit config no longer matches authoritative acceptances/source'
    key = digest(config)[:12]
    return config, 'lotus30/doastra-act-043-054-rawaudit-' + key, config_path.parent / ('run_' + key)


def notebook(config, config_proof):
    raw = json.dumps(config, sort_keys=True, allow_nan=False).encode()
    encoded = base64.b85encode(zlib.compress(raw)).decode()
    code = f'''import base64, hashlib, json, signal, sys, tempfile, zlib
from pathlib import Path
raw = zlib.decompress(base64.b85decode({encoded!r}))
assert hashlib.sha256(raw).hexdigest() == {hashlib.sha256(raw).hexdigest()!r}
config = json.loads(raw)
def deadline(*args):
    raise TimeoutError('ACT original cloud audit lease expired')
signal.signal(signal.SIGALRM, deadline)
signal.alarm(1500)
try:
    with tempfile.TemporaryDirectory(prefix='act-original-audit-', dir='/tmp') as temp:
        workspace = Path(temp)
        (workspace / 'audit_runtime.py').write_text(config['runtime_source'], encoding='utf8')
        sys.path.insert(0, str(workspace))
        from audit_runtime import run
        result = run(config)
        result['input_config'] = {config_proof!r}
        body = (json.dumps(result, sort_keys=True, allow_nan=False) + '\\n').encode()
        assert len(body) <= 2 * 1024 * 1024
        with Path('/kaggle/working/{RECEIPT}').open('xb') as stream:
            stream.write(body)
        print(result['status'], len(result['records']), len(body))
finally:
    signal.alarm(0)
'''
    compile(code, '<ACT043-054 CPU original rehash>', 'exec')
    return dict(nbformat=4, nbformat_minor=5, metadata={'kernelspec': {
        'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}, cells=[dict(
        cell_type='code', id='act-original-cloud-audit', execution_count=None, metadata={}, outputs=[],
        source=code.splitlines(True))])


def query(cls, ref):
    request = cls()
    request.user_name, request.kernel_slug = ref.split('/')
    request.version_label = 'v1'
    return request


def submit(api, config_path=CONFIG):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiSaveKernelRequest, KernelExecutionType
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    config, ref, run = setup(config_path)
    if run.exists():
        raise FileExistsError('Audit Save already staged/attempted; observe exact existing identity')
    for binding in config['records'].values():
        identity = binding['record']['identity']
        actual = sdk_read(api, 'get_kernel', query(ApiGetKernelRequest, identity['ref']))
        meta = actual.metadata
        assert (meta.ref, meta.id, meta.current_version_number, meta.is_private) == (
            identity['ref'], identity['kernel_id'], 1, True)
        assert hashlib.sha256(actual.blob.source.encode()).hexdigest() == identity['source_sha256']
    absence = targeted_absence(api, ref, config['records']['54']['record']['identity'])
    request = ApiSaveKernelRequest()
    request.slug = ref
    request.new_title = ref.split('/')[1]
    request.text = json.dumps(notebook(config, proof(config_path)))
    request.language, request.kernel_type = 'python', 'notebook'
    request.is_private = True
    request.enable_gpu = request.enable_tpu = request.enable_internet = False
    request.kernel_data_sources = config['kernel_sources']
    request.session_timeout_seconds = 1800
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    run.mkdir(parents=True)
    persist(run / 'notebook.ipynb', request.text.encode())
    put(run / 'SAVE_ATTEMPT.json', dict(ref=ref, expected_version=1, config=proof(config_path),
        source=proof(run / 'notebook.ipynb'), sources=config['kernel_sources'], absence=absence,
        scientific_calls=0, automatic_replay=False))
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    put(run / 'SAVE_RESPONSE.json', saved)
    assert saved['ref'] == '/code/' + ref and saved['versionNumber'] == 1 and saved['kernelId'] > 0
    assert not any(v for k, v in saved.items() if k.startswith('invalid'))
    return dict(ref=ref, kernel_id=saved['kernelId'], version=1, provider_status='SUBMITTED')


def validate_receipt(config, receipt, config_proof):
    assert receipt['schema'] == SCHEMA and receipt['status'] == 'FULL_ORIGINAL_BYTE_REHASH_PASS'
    assert receipt['scientific_calls'] == receipt['drive_writes'] == 0 and receipt['automatic_replay'] is False
    assert receipt['input_config'] == config_proof
    assert set(receipt['records']) == set(config['records'])
    for revision, result in receipt['records'].items():
        bound = config['records'][revision]
        record = bound['record']
        assert result['identity'] == record['identity'] and result['acceptance'] == bound['acceptance']
        assert result['raw_files_digest'] == digest(record['raw_files'])
        assert result['files_rehashed'] == len(record['raw_files'])
        assert result['bytes_rehashed'] == sum(ref['bytes'] for ref in record['raw_files'].values())
        assert result['native_semantics_verified'] is True and result['archive_members_rehashed'] > 0
        assert result['native_commits_digest'] == digest(record['native_commits'])
        assert result['completed_units'] == record['completed_units'] and result['costs_new'] == record['costs_new']
        assert result['original_scope'] == record['scope'] and result['original_terminal'] == record['native_terminal']
        counts = result['worker_summary_counts']
        partition = record['formal_partition_after']
        assert counts['UNKNOWN_OPEN_NO_REPLAY'] == 2 and counts['NOT_RUN'] == partition['known_unexecuted']
        assert sum(counts[k] for k in ('SUCCESS', 'FAILURE', 'INVALID_INITIAL')) == partition['accepted']
        rows = result['trace_rows']
        assert [row['id'] for row in rows] == record['completed_units']
        for row, commit in zip(rows, record['native_commits'], strict=True):
            original = commit['row']
            assert row['success'] == original['success'] and row['outcome'] == original['outcome']
            assert row['controls'] == original['steps'] and row['queries'] == original['counters']['query_entered']
    return receipt


def observe(api, config_path=CONFIG):
    import requests
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelFilesRequest, ApiListKernelSessionOutputRequest)
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from collect import load_receiver
    from live_relay_pin import notebook_equivalent
    config, ref, run = setup(config_path)
    saved, attempt = read(run / 'SAVE_RESPONSE.json'), read(run / 'SAVE_ATTEMPT.json')
    assert saved['ref'] == '/code/' + ref and saved['versionNumber'] == attempt['expected_version'] == 1
    assert attempt['config'] == proof(config_path) and attempt['source'] == proof(run / 'notebook.ipynb')
    actual = sdk_read(api, 'get_kernel', query(ApiGetKernelRequest, ref))
    meta = actual.metadata
    assert (meta.ref, meta.id, meta.current_version_number, meta.is_private) == (ref, saved['kernelId'], 1, True)
    assert not (meta.enable_gpu or meta.enable_tpu or meta.enable_internet)
    assert sorted(meta.kernel_data_sources) == sorted(s.removesuffix('/1') for s in config['kernel_sources'])
    assert not meta.dataset_data_sources
    assert notebook_equivalent(actual.blob.source, (run / 'notebook.ipynb').read_text('utf8'))
    status = sdk_read(api, 'get_kernel_session_status', query(ApiGetKernelSessionStatusRequest, ref)).status.name
    identity = dict(ref=ref, kernel_id=meta.id, version=1, provider_status=status,
                    source_sha256=hashlib.sha256(actual.blob.source.encode()).hexdigest())
    if status != 'COMPLETE':
        return identity
    receiver = load_receiver()
    owner, slug = ref.split('/')
    with api.build_kaggle_client() as client:
        http = client.http_client()
        http._init_session()
        send = http._session.send
        def bounded_send(request, **options):
            options['timeout'] = (15, 30)
            return send(request, **options)
        http._session.send = bounded_send
        service = client.kernels.kernels_api_client
        listed, _ = receiver.pages(service, ApiListKernelFilesRequest, 'list_kernel_files', owner, slug, 'name')
        entries, _ = receiver.pages(service, ApiListKernelSessionOutputRequest, 'list_kernel_session_output', owner, slug, 'file_name')
    assert len(entries) == 1 and entries[0]['name'] == RECEIPT
    assert Counter(row['name'] for row in listed) == Counter([RECEIPT])
    with requests.Session() as session:
        body = read_small(session, entries[0]['url'])
    receipt = validate_receipt(config, json.loads(body), proof(config_path))
    persist(run / RECEIPT, body)
    evidence = dict(schema=SCHEMA, identity=identity, config=proof(config_path),
                    notebook=proof(run / 'notebook.ipynb'), receipt=proof(run / RECEIPT),
                    original_revisions=sorted(map(int, receipt['records'])), scientific_calls=0)
    persist(run / 'VERIFIED.json', (json.dumps(evidence, indent=2) + '\n').encode())
    return dict(identity, receipt=evidence['receipt'], original_revisions=evidence['original_revisions'])


def _returned_records(receipt, identity, receipt_proof, config_proof):
    return {int(revision): dict(record, revision=int(revision), file_count=record['files_rehashed'],
                               byte_count=record['bytes_rehashed'], provider=identity,
                               receipt=receipt_proof, audit_config=config_proof)
            for revision, record in receipt['records'].items()}


def stable_records(directory=EVIDENCE):
    """Recreate config/notebook proofs from tracked originals; no .runtime needed."""
    directory = Path(directory)
    binding = read(directory / 'BINDING.json')
    config = build_config()
    raw_config = (json.dumps(config, indent=2) + '\n').encode()
    config_proof = dict(bytes=len(raw_config), sha256=hashlib.sha256(raw_config).hexdigest())
    assert binding['schema'] == SCHEMA and binding['config'] == config_proof
    raw_notebook = json.dumps(notebook(config, config_proof)).encode()
    assert binding['notebook'] == dict(bytes=len(raw_notebook), sha256=hashlib.sha256(raw_notebook).hexdigest())
    assert binding['receipt'] == proof(directory / RECEIPT)
    receipt = validate_receipt(config, read(directory / RECEIPT), config_proof)
    identity = binding['identity']
    assert identity['ref'] == 'lotus30/doastra-act-043-054-rawaudit-' + digest(config)[:12]
    assert identity['version'] == 1 and identity['provider_status'] == 'COMPLETE'
    assert binding['saved'] == dict(ref='/code/' + identity['ref'], kernel_id=identity['kernel_id'], version=1)
    assert len(identity['source_sha256']) == 64
    assert binding['scientific_calls'] == 0 and binding['automatic_replay'] is False
    return _returned_records(receipt, identity, binding['receipt'], config_proof)


def verified_records(config_path=CONFIG):
    """Validate compact disk bindings without network; reject stale/substituted evidence."""
    if Path(config_path) == CONFIG and (EVIDENCE / 'BINDING.json').is_file():
        return stable_records()
    config, ref, run = setup(config_path)
    verified = read(run / 'VERIFIED.json')
    saved, attempt = read(run / 'SAVE_RESPONSE.json'), read(run / 'SAVE_ATTEMPT.json')
    assert verified['schema'] == SCHEMA and verified['config'] == proof(config_path) == attempt['config']
    assert verified['notebook'] == proof(run / 'notebook.ipynb') == attempt['source']
    expected_notebook = json.dumps(notebook(config, proof(config_path))).encode()
    assert (run / 'notebook.ipynb').read_bytes() == expected_notebook
    identity = verified['identity']
    assert (identity['ref'], identity['kernel_id'], identity['version'], identity['provider_status']) == (
        ref, saved['kernelId'], saved['versionNumber'], 'COMPLETE')
    assert saved['ref'] == '/code/' + ref and saved['versionNumber'] == 1
    assert verified['receipt'] == proof(run / RECEIPT)
    receipt = validate_receipt(config, read(run / RECEIPT), proof(config_path))
    return _returned_records(receipt, identity, verified['receipt'], verified['config'])


def archive_evidence(config_path=CONFIG, destination=EVIDENCE):
    """Publish only compact verified bytes and reproducible source binding."""
    records = verified_records(config_path)
    config, _, run = setup(config_path)
    verified, saved = read(run / 'VERIFIED.json'), read(run / 'SAVE_RESPONSE.json')
    destination = Path(destination)
    persist(destination / RECEIPT, (run / RECEIPT).read_bytes())
    binding = dict(schema=SCHEMA, identity=verified['identity'], config=verified['config'],
                   notebook=verified['notebook'], receipt=verified['receipt'],
                   saved=dict(ref=saved['ref'], kernel_id=saved['kernelId'], version=saved['versionNumber']),
                   scientific_calls=0, automatic_replay=False)
    persist(destination / 'BINDING.json', (json.dumps(binding, indent=2) + '\n').encode())
    assert stable_records(destination) == records
    return dict(path=str(destination), files={name: proof(destination / name) for name in (RECEIPT, 'BINDING.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'check', 'submit', 'observe', 'verified', 'archive'))
    parser.add_argument('--config', type=Path, default=CONFIG)
    args = parser.parse_args()
    if args.action == 'build':
        persist(args.config, (json.dumps(build_config(), indent=2) + '\n').encode())
        print(json.dumps(dict(config=str(args.config), proof=proof(args.config))))
    elif args.action == 'check':
        config, ref, run = setup(args.config)
        print(json.dumps(dict(ref=ref, mounts=len(config['kernel_sources']),
                              notebook_bytes=len(json.dumps(notebook(config, proof(args.config))).encode()))))
    elif args.action == 'verified':
        print(json.dumps(dict(revisions=sorted(verified_records(args.config)))))
    elif args.action == 'archive':
        print(json.dumps(archive_evidence(args.config)))
    else:
        from research.kaggle_adapter_20261024.account import authenticated_api
        print(json.dumps(globals()[args.action](authenticated_api(), args.config)))
