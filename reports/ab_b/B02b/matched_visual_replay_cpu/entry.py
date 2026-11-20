"""Prepare, submit once, and read the exact private CPU replay Save."""
import argparse
import ast
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from urllib.request import build_opener

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[3]
ROOT = HERE.parents[5]
RUNTIME = ROOT / '.runtime/ab_b_local_20261110/matched_visual_replay_cpu_001'
ORIGINAL = HERE.parent / 'native_calibration/formal002/shard_01'
REF = 'lotus30/doastra-ab-b-matched-visual-replay-cpu-20261115-001'
ORIGINAL_CONTRACT = '48bb66ce027bf1c167c5a168ca7b7e5a13a21fd60083eadc31d28f39957b21c3'
RESULT_NAME = 'MATCHED_VISUAL_REPLAY.json'
sys.path.insert(0, str(ROOT))


def require(condition, error):
    if not condition:
        raise ValueError(error)


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def code_cells(book):
    return [''.join(cell['source']) for cell in book['cells'] if cell['cell_type'] == 'code']


def original_assets():
    prepared = read(ORIGINAL / 'SHARD_PREPARED.json')
    save = read(ORIGINAL / 'SAVE_RESPONSE.json')
    acceptance = read(ORIGINAL / 'ARCHIVE_ACCEPTANCE.json')
    compact_path = ORIGINAL / 'drive_relay/AB_B_B02A_RESULT.json'
    compact = read(compact_path)
    archived = acceptance['uploaded']
    archive = compact['archive']
    notebook_bytes = (ORIGINAL / 'notebook.ipynb').read_bytes()
    require(prepared['notebook'] == proof(notebook_bytes), 'original notebook bytes changed')
    require(prepared['contract_id'] == acceptance['contract_id'] == compact['contract_id'] == ORIGINAL_CONTRACT,
            'original native contract differs')
    require(save['kernelId'] == acceptance['compute']['kernel_id'] == 144892062
            and save['versionNumber'] == acceptance['compute']['version'] == 1
            and save['ref'] == '/code/' + acceptance['compute']['ref'],
            'original Save identity differs')
    require(acceptance['provider_readback'] == archived['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
            and acceptance['compact_result'] == proof(compact_path.read_bytes())
            and archived['bytes'] == archive['bytes'] == 6574080
            and archived['sha256'] == archive['sha256'] ==
            'ffced522573f95c057a157c0f3189bb5a41dd2f8523f74e31260f7775c552f96'
            and len(archive['members']) == 19, 'accepted original archive differs')
    book = json.loads(notebook_bytes)
    tree = ast.parse('\n'.join(code_cells(book)))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'cloud_job']
    require(len(calls) == 1, 'original notebook launch is ambiguous')
    original = ast.literal_eval(calls[0].args[0])
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict) and len(node.keys) == 2:
            try:
                values = ast.literal_eval(node)
            except (TypeError, ValueError):
                continue
            if (set(values) == {'a02_cloud_native.py', 'a02_cloud_runtime.py'}
                    and {name: sha256(source.encode()).hexdigest() for name, source in values.items()}
                    == original['qualified_runtime_template']['modules_sha256']):
                modules.append(values)
    require(len(modules) == 1, 'original environment source bundle is ambiguous')
    require({name: sha256(source.encode()).hexdigest() for name, source in modules[0].items()}
            == original['qualified_runtime_template']['modules_sha256'], 'original setup module SHA differs')
    freeze_source = HERE.parent / 'native_calibration/FORMAL_FROZEN_002.json'
    formal = read(freeze_source)
    require(all(original[key] == value for key, value in formal.items()
                if key not in ('models_manifest',)), 'mounted environment differs from formal freeze')
    return compact, acceptance, prepared, notebook_bytes, original, modules[0], book['metadata']


def prepare():
    require(not RUNTIME.exists() and not (ROOT / 'STOP').exists()
            and not (RUNTIME.parent / 'STOP').exists(), 'existing replay runtime or STOP')
    compact, accepted, parent, notebook, original, sources, metadata = original_assets()
    for name, path in {
        'cloud_runtime.py': HERE / 'cloud_runtime.py',
        'ab_b/replay.py': HERE / 'replay.py',
        'ab_b/serving.py': TASK / 'research/ab_b/serving.py',
        'ab_b/native_state.py': TASK / 'research/ab_b/native_state.py',
        'ab_b/historical_visual.py': HERE.parent / 'visual_transport_cpu/analyze_002.py',
    }.items():
        sources[name] = path.read_text(encoding='utf-8')
        compile(sources[name], name, 'exec')
    sources['ab_b/__init__.py'] = ''
    roots = [
        dict(root_id=root, reset_seed=seed, source_status=status, source_controls=controls,
             max_controls=120, physical_root_sha256=compact['physical_roots'][root])
        for root, seed, status, controls in (
            ('ncal-r06', 955113006, 'SUCCESS', 81), ('ncal-r01', 955113001, 'TIMEOUT', 1000))
    ]
    require(all(dict(id=row['root_id'], reset_seed=row['reset_seed']) in original['evaluation_roots']
                for row in roots), 'original root roster differs')
    now = datetime.now(timezone.utc)
    environment = {key: original[key] for key in (
        'environment_manifest_sha256', 'native_environment', 'native_packet', 'teacher_manifest_sha256',
        'teacher_sha256', 'native_lock_function', 'mujoco_library_sha256', 'render_vendor', 'so100_files')}
    spec = dict(schema='ab-b-matched-visual-replay-cpu-v1', ref=REF, frozen_utc=now.isoformat(),
                authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016 and B resumption 2026-11-14',
                latest_start_utc=(now + timedelta(hours=3)).isoformat(),
                source=dict(contract_id=ORIGINAL_CONTRACT, shard=1, endpoint_id='parent-s1',
                            archive=compact['archive'], matrix_detail=compact['matrix_detail'],
                            compute=accepted['compute'], original_notebook=proof(notebook)),
                roots=roots, action_bounds_m=original['action_bounds_m'], environment=environment,
                dataset_sources=parent['sources'][:4], kernel_sources=[accepted['compute']['ref'] + '/1'],
                sources_sha256={name: sha256(source.encode()).hexdigest() for name, source in sources.items()},
                analysis_sources={
                    'analyze.py': proof((HERE / 'analyze.py').read_bytes()),
                    '../direct_visual_progress_cpu/analyze.py':
                        proof((HERE.parent / 'direct_visual_progress_cpu/analyze.py').read_bytes()),
                },
                plan=proof((HERE / 'PLAN_001.md').read_bytes()), active_seconds=600, lease_seconds=660,
                limits=dict(resets=2, controls=201, physics_steps=10050, policy_queries=0,
                            teacher_queries=0, optimizer_updates=0),
                artifact_cap_bytes=256 * 1024, automatic_replay=False,
                renderer_scope='Require every archived input and integration hash, including reset.')
    spec['contract_id'] = sha256(canonical(spec)).hexdigest()
    code = ('SOURCES = ' + repr(sources) + '\n'
            "namespace = {'__name__': 'ab_b_replay_notebook'}\n"
            "exec(compile(SOURCES['cloud_runtime.py'], 'cloud_runtime.py', 'exec'), namespace)\n"
            "namespace['notebook_main'](" + repr(spec) + ', SOURCES)\n')
    compile(code, 'matched-visual-replay-notebook', 'exec')
    require(metadata['kernelspec']['name'] == 'python3', 'notebook Python metadata missing')
    RUNTIME.mkdir()
    write(RUNTIME / 'CONTRACT_FROZEN.json', spec)
    book = dict(nbformat=4, nbformat_minor=5, metadata=metadata,
                cells=[dict(cell_type='code', id='matched-visual-replay', metadata={},
                            source=code.splitlines(keepends=True), execution_count=None, outputs=[])])
    notebook_path = RUNTIME / 'notebook.ipynb'
    write(notebook_path, book)
    receipt = dict(ref=REF, contract_id=spec['contract_id'], notebook=proof(notebook_path.read_bytes()),
                   dataset_sources=spec['dataset_sources'], kernel_sources=spec['kernel_sources'])
    write(RUNTIME / 'SHARD_PREPARED.json', receipt)
    return receipt


def query(kind, ref, version=None):
    request = kind()
    request.user_name, request.kernel_slug = ref.split('/')
    if version is not None:
        request.version_label = 'v' + str(version)
    return request


def load():
    spec = read(RUNTIME / 'CONTRACT_FROZEN.json')
    prepared = read(RUNTIME / 'SHARD_PREPARED.json')
    notebook = (RUNTIME / 'notebook.ipynb').read_bytes()
    require(spec['ref'] == prepared['ref'] == REF and spec['contract_id'] == prepared['contract_id']
            and prepared['notebook'] == proof(notebook), 'frozen submission identity differs')
    require(sha256(canonical({key: value for key, value in spec.items() if key != 'contract_id'})).hexdigest()
            == spec['contract_id'], 'frozen replay contract digest differs')
    require(spec['plan'] == proof((HERE / 'PLAN_001.md').read_bytes()) and
            all(proof((HERE / name).read_bytes()) == pin for name, pin in spec['analysis_sources'].items()),
            'planned replay analysis changed after freeze')
    return spec, prepared, notebook


def submit():
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiSaveKernelRequest, KernelExecutionType
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.kaggle_adapter_20261024.account import authenticated_api

    spec, prepared, notebook = load()
    intent = RUNTIME / 'SAVE_ATTEMPT.json'
    require(not any(path.exists() for path in (intent, RUNTIME / 'SAVE_RESPONSE.json', RUNTIME / 'STOP',
                RUNTIME.parent / 'STOP', ROOT / 'STOP')), 'STOP or original Save requires reconciliation')
    require(datetime.now(timezone.utc) < datetime.fromisoformat(spec['latest_start_utc']), 'frozen start window expired')
    api = authenticated_api()
    for reference in spec['dataset_sources']:
        slug, version = reference.rsplit('/', 1)
        require(metadata(api, slug) == dict(private=True, version=int(version)), 'original private data version differs')
    original_ref = spec['source']['compute']['ref']
    original = sdk_read(api, 'get_kernel', query(ApiGetKernelRequest, original_ref))
    meta = original.metadata
    require((meta.ref, meta.id, meta.current_version_number, meta.is_private) == (original_ref, 144892062, 1, True)
            and code_cells(json.loads(original.blob.source)) == code_cells(read(ORIGINAL / 'notebook.ipynb')),
            'private original notebook version or code differs')
    absence = targeted_absence(api, REF, {'ref': original_ref})
    require(not any(path.exists() for path in (RUNTIME / 'STOP', RUNTIME.parent / 'STOP', ROOT / 'STOP')),
            'STOP arrived during read-only submission checks')
    write(intent, dict(ref=REF, contract_id=spec['contract_id'], notebook=prepared['notebook'], absence=absence,
                       enable_gpu=False, enable_tpu=False, enable_internet=False,
                       requested_utc=datetime.now(timezone.utc).isoformat(), automatic_replay=False))
    request = ApiSaveKernelRequest()
    request.slug, request.new_title = REF, REF.split('/')[1]
    request.text = notebook.decode('utf-8')
    request.language, request.kernel_type, request.is_private = 'python', 'notebook', True
    request.enable_gpu = request.enable_tpu = request.enable_internet = False
    request.dataset_data_sources, request.kernel_data_sources = spec['dataset_sources'], spec['kernel_sources']
    request.session_timeout_seconds = spec['lease_seconds']
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    try:
        with api.build_kaggle_client() as client, single_save_transport(client):
            saved = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    except Exception as error:
        write(RUNTIME / 'SAVE_TRANSPORT_ERROR.json', dict(ref=REF, contract_id=spec['contract_id'],
            error_type=type(error).__name__, http_status=getattr(getattr(error, 'response', None), 'status_code', None),
            observed_utc=datetime.now(timezone.utc).isoformat(), automatic_replay=False))
        raise
    write(RUNTIME / 'SAVE_RESPONSE.json', {key: saved[key] for key in ('ref', 'kernelId', 'versionNumber')})
    require(saved['ref'] == '/code/' + REF and saved['versionNumber'] == 1, 'unexpected Save identity')
    return {key: saved[key] for key in ('ref', 'kernelId', 'versionNumber')}


def reconcile():
    from requests.exceptions import HTTPError
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.kaggle_adapter_20261024.account import authenticated_api

    spec, prepared, notebook = load()
    intent = read(RUNTIME / 'SAVE_ATTEMPT.json')
    require(intent['ref'] == REF and intent['contract_id'] == spec['contract_id']
            and intent['notebook'] == prepared['notebook'], 'original intent identity differs')
    response = RUNTIME / 'SAVE_RESPONSE.json'
    if response.exists():
        return dict(status='ORIGINAL_SAVE_KNOWN', save=read(response))
    api = authenticated_api()
    now = datetime.now(timezone.utc)
    result = dict(ref=REF, contract_id=spec['contract_id'], observed_utc=now.isoformat(), automatic_replay=False)
    request = query(ApiGetKernelRequest, REF)
    try:
        first = sdk_read(api, 'get_kernel', request)
    except HTTPError as error:
        if getattr(getattr(error, 'response', None), 'status_code', None) not in (403, 404):
            raise
        absent = targeted_absence(api, REF, {'ref': spec['source']['compute']['ref']})
        result.update(status='SAVE_UNCONFIRMED', inventory=absent, accepted_work='UNKNOWN')
    else:
        meta = first.metadata
        after = sdk_read(api, 'get_kernel', request)
        require((meta.ref, meta.current_version_number, meta.is_private) == (REF, 1, True)
                and meta.id > 0 and
                (after.metadata.id, after.metadata.current_version_number, after.blob.source)
                == (meta.id, 1, first.blob.source)
                and code_cells(json.loads(first.blob.source)) == code_cells(json.loads(notebook)),
                'found Save differs from the exact intended private notebook')
        saved = dict(ref='/code/' + REF, kernelId=meta.id, versionNumber=1)
        write(response, saved)
        result.update(status='ORIGINAL_SAVE_RECOVERED', save=saved, provider_source=proof(first.blob.source.encode()))
    write(RUNTIME / ('RECONCILIATION_' + now.strftime('%Y%m%dT%H%M%S%f') + '.json'), result)
    return result


def observe(collect):
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest)
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.kaggle_adapter_20261024.account import authenticated_api
    sys.path.insert(0, str(TASK))
    from research.ab_b.drive_relay_worker import NoRedirect, source_response

    spec, prepared, notebook = load()
    saved = read(RUNTIME / 'SAVE_RESPONSE.json')
    collected = RUNTIME / 'COLLECTION_001.json'
    if collect and collected.exists():
        previous = read(collected)
        require(previous['contract_id'] == spec['contract_id']
                and previous['kernel_id'] == saved['kernelId'] and previous['version'] == 1,
                'stored collection identity differs')
        if 'compact_result' in previous:
            require(previous['compact_result'] == proof((RUNTIME / RESULT_NAME).read_bytes()),
                    'stored result digest differs')
        return previous
    api = authenticated_api()

    def identity():
        result = sdk_read(api, 'get_kernel', query(ApiGetKernelRequest, REF))
        meta = result.metadata
        require((meta.ref, meta.id, meta.current_version_number, meta.is_private) ==
                (REF, saved['kernelId'], 1, True), 'private Save version changed')
        source = result.blob.source
        require(code_cells(json.loads(source)) == code_cells(json.loads(notebook)), 'saved code differs')
        return proof(source.encode())

    before = identity()
    state = sdk_read(api, 'get_kernel_session_status', query(ApiGetKernelSessionStatusRequest, REF, 1)).status.name
    receipt = dict(ref=REF, kernel_id=saved['kernelId'], version=1, provider_status=state,
                   contract_id=spec['contract_id'], private=True, saved_source=before,
                   frozen_notebook=prepared['notebook'], observed_utc=datetime.now(timezone.utc).isoformat())
    if collect and state in ('COMPLETE', 'ERROR'):
        request = query(ApiListKernelSessionOutputRequest, REF)
        request.page_size = 20
        with api.build_kaggle_client() as client:
            listing = client.kernels.kernels_api_client.list_kernel_session_output(request)
        require(not listing.next_page_token, 'unexpected paged output')
        files = list(listing.files or [])
        receipt['output_names'] = [entry.file_name for entry in files]
        if state == 'COMPLETE':
            require(receipt['output_names'].count(RESULT_NAME) == 1, 'exact compact output missing')
            item = next(entry for entry in files if entry.file_name == RESULT_NAME)
            with source_response(build_opener(NoRedirect()), item.url) as response:
                body = response.read(spec['artifact_cap_bytes'] + 1)
            require(0 < len(body) <= spec['artifact_cap_bytes'], 'compact result exceeds size cap')
            result = json.loads(body)
            require(result['contract_id'] == spec['contract_id'] and result['source'] == spec['source']['compute']
                    and result['automatic_replay'] is False, 'compact output identity differs')
            require(identity() == before, 'provider version changed during collection')
            local = RUNTIME / RESULT_NAME
            if local.exists():
                require(local.read_bytes() == body, 'stored compact output differs from original Save')
            else:
                with local.open('xb') as stream:
                    stream.write(body)
            receipt['compact_result'] = proof(body)
    require(identity() == before, 'provider version changed during read')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('prepare', 'submit', 'reconcile', 'status', 'collect'))
    operation = parser.parse_args().operation
    try:
        actions = dict(prepare=prepare, submit=submit, reconcile=reconcile,
                       status=lambda: observe(False), collect=lambda: observe(True))
        result = actions[operation]()
        if (operation == 'collect' and result['provider_status'] in ('COMPLETE', 'ERROR')
                and not (RUNTIME / 'COLLECTION_001.json').exists()):
            write(RUNTIME / 'COLLECTION_001.json', result)
        print(json.dumps(result), flush=True)
    except Exception as error:
        # SDK exception strings may include signed URLs.
        print(json.dumps(dict(error=type(error).__name__,
                              reason=str(error) if type(error) is ValueError else None)), flush=True)
        raise SystemExit(1) from None
