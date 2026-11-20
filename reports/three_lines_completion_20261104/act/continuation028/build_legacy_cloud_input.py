"""Bind the already closed ACT055 legacy version for a cloud-only evidence copy."""

import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath
import sys

HERE = Path(__file__).resolve().parent
CHAIN = HERE.parent / 'finite_chain'
sys.path.insert(0, str(CHAIN))

from accept_cloud import content_proof, json_bytes, persist, read_small
from collect import load_receiver
from common import (
    CONTRACT, INHERITED, QUALIFICATION, ROOT, UNKNOWN, acceptance_path, eligible,
    policy_for_revision, proof, read,
)
from prepare import CPU_PASS, MANIFEST, bindings

sys.path.insert(0, str(ROOT / 'reports/three_lines_completion_20261031'))
from live_relay_pin import notebook_equivalent

REVISION = 55
CANONICAL_REF = 'lotus30/doastra-act-t4-fp32-native-20261104-055'
LEGACY_REF = CANONICAL_REF + '-legacy'
PACKAGE = HERE / 'prepared_interrupted_legacy_before_cloud_1794143095289'
LEGACY_ID = 143414536
INPUT_CONFIG = ROOT / '.runtime/act_cloud_first/legacy055/LEGACY_055_CLOUD_INPUT_001.json'
FROZEN_MODULES = ('native.py', 'frontier.py', 'frontier_legacy025.py', 'frontier_native026.py',
                  'history_pack.py', 'assemble_history.py', 'session_policy.py')
VERIFY_MODULES = ('native_evidence.py', 'trace_summary.py')


def local_bindings():
    inputs = PACKAGE / 'delta_input'
    freeze = read(PACKAGE / 'FREEZE.json')
    freeze_proof = proof(PACKAGE / 'FREEZE.json')
    payload = read(inputs / 'PAYLOAD.json')
    metadata = read(PACKAGE / 'kernel/kernel-metadata.json')
    assert freeze['revision'] == REVISION and freeze['ref'] == metadata['id'] == CANONICAL_REF
    assert freeze['local_trial'] is False and freeze['publish_relay'] is False
    assert freeze['original_contract_sha256'] == CONTRACT
    assert freeze['original_per_unit_scientific_budget_unchanged'] is True
    assert freeze['original_per_unit_scientific_cap'] == dict(controls=1000, physics_steps=50000, neural_queries=167)
    for key, path in (('notebook', 'kernel/notebook.ipynb'), ('metadata', 'kernel/kernel-metadata.json'),
                      ('payload', 'delta_input/PAYLOAD.json'), ('manifest', 'delta_input/' + MANIFEST)):
        assert freeze[key] == proof(PACKAGE / path), path
    assert freeze['runtime_sources'] == payload['runtime_sources']
    for name, expected in freeze['runtime_sources'].items():
        assert proof(inputs / name) == expected, name
    records, nodes, anchor, recent, partition, selected = bindings(REVISION)
    assert freeze['input_receipts'] == {str(r): proof(acceptance_path(r)) for r, _ in records}
    assert freeze['node_count'] == len(nodes) and read(inputs / MANIFEST)['nodes'] == nodes
    assert (freeze['anchor'], freeze['recent'], freeze['partition_before'], freeze['selected']) == (anchor, recent, partition, selected)
    assert partition == dict(accepted=260, unknown_no_replay=2, known_unexecuted=122) and len(selected) == 16
    assert metadata['kernel_sources'] == [record['identity']['ref'] + '/1' for r, record in records if r in recent]
    cpu = read(PACKAGE / 'VERIFICATION.json')
    assert cpu['status'] == CPU_PASS and cpu['freeze'] == freeze_proof
    assert (cpu['selected'], cpu['partition_before']) == (selected, partition)
    assert cpu['worker_intercepted'] and cpu['scientific_calls'] == cpu['provider_mutations'] == 0
    inherited = [commit for _, record in records for commit in record['native_commits']]
    assert cpu['native_commits'] == len(inherited) == 212
    policy = policy_for_revision(REVISION)
    assert freeze['engineering_session_policy'] == policy
    arguments = dict(eligible_units=eligible(), inherited_count=INHERITED, contract_sha256=CONTRACT,
                     original_unknown=UNKNOWN, qualification_cap=QUALIFICATION, policy=policy,
                     inherited_commits=inherited)
    module_paths = [inputs / name for name in FROZEN_MODULES]
    module_paths.extend(CHAIN / 'runtime' / name for name in VERIFY_MODULES)
    modules = {path.name: path.read_text(encoding='utf8') for path in module_paths}
    return dict(freeze=freeze, freeze_proof=freeze_proof, payload=payload, payload_proof=freeze['payload'],
                arguments=arguments, modules=modules), metadata


def exact_snapshot(service, receiver, transaction, kernel_id, ref, package):
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelFilesRequest,
        ApiListKernelSessionOutputRequest,
    )

    saved_path = HERE / transaction / 'save/SAVE_RESPONSE.json'
    saved = read(saved_path)
    assert (saved['kernelId'], saved['versionNumber'], saved['ref']) == (kernel_id, 1, '/code/' + ref)
    owner, slug = ref.split('/')

    def exact_request(cls):
        request = cls()
        request.user_name, request.kernel_slug, request.version_label = owner, slug, 'v1'
        return request

    actual = service.get_kernel(exact_request(ApiGetKernelRequest))
    meta = actual.metadata
    assert (meta.ref, meta.id, meta.current_version_number, meta.is_private) == (ref, kernel_id, 1, True)
    notebook = package / 'kernel/notebook.ipynb'
    assert notebook_equivalent(actual.blob.source, notebook.read_text(encoding='utf8')), ref
    status = service.get_kernel_session_status(exact_request(ApiGetKernelSessionStatusRequest)).status.name
    listed, _ = receiver.pages(service, ApiListKernelFilesRequest, 'list_kernel_files', owner, slug, 'name')
    entries, log = receiver.pages(service, ApiListKernelSessionOutputRequest, 'list_kernel_session_output', owner, slug, 'file_name')
    names = [item['name'] for item in entries]
    assert Counter(PurePosixPath(name).name for name in names) == Counter(row['name'] for row in listed)
    receiver.check_names(names)
    identity = dict(ref=ref, kernel_id=kernel_id, version=1, provider_status=status,
                    source_binding='ALL_JSON_FIELDS_EQUAL_AFTER_SOURCE_ARRAY_JOIN',
                    source_sha256=hashlib.sha256(actual.blob.source.encode()).hexdigest(),
                    frozen_notebook=proof(notebook), provider_mutations=0)
    return identity, meta, entries, log, proof(saved_path)


def build(api):
    import requests

    config, metadata = local_bindings()
    receiver = load_receiver()
    with api.build_kaggle_client() as client:
        http = client.http_client()
        http._init_session()
        send = http._session.send

        def bounded_send(request, **options):
            return send(request, timeout=(15, 30), **options)

        http._session.send = bounded_send
        service = client.kernels.kernels_api_client
        identity, meta, entries, _, save_proof = exact_snapshot(
            service, receiver, 'dispatch055_legacy', LEGACY_ID, LEGACY_REF, PACKAGE)
        assert identity['provider_status'] == 'COMPLETE' and len(entries) == 187
        assert meta.enable_gpu and meta.enable_internet and not meta.enable_tpu
        assert meta.machine_shape == metadata['machine_shape'] == 'NvidiaTeslaT4'
        provider_inputs = dict(datasets=sorted(meta.dataset_data_sources), kernels=sorted(meta.kernel_data_sources))
        for key, field in (('datasets', 'dataset_sources'), ('kernels', 'kernel_sources')):
            assert provider_inputs[key] == sorted(source.rsplit('/', 1)[0] for source in metadata[field])
        failed_saves = []
        for transaction, kernel_id, ref, package_name in (
            ('dispatch055', 143409644, CANONICAL_REF, 'prepared_interrupted_drive_route_1794136166710'),
            ('dispatch055_cloud_retry', 143432293, CANONICAL_REF + '-cloud', 'prepared001'),
        ):
            failed, _, output, log, saved = exact_snapshot(service, receiver, transaction, kernel_id, ref, HERE / package_name)
            assert failed['provider_status'] == 'ERROR' and not output
            assert 'ACT Drive admission failed: ConnectionError' in log
            failed_saves.append(dict(failed, output_file_count=0, failure='ACT Drive admission failed: ConnectionError',
                                     scientific_calls=0, save_response_proof=saved))

    urls = {item['name']: item['url'] for item in entries}
    scopes = [name for name in urls if name.count('/') == 1 and name.endswith('/FORMAL_SCOPE.json')]
    assert len(scopes) == 1
    home = scopes[0].split('/')[0]
    assert home == PurePosixPath(config['payload']['output']).name
    terminal_path = f'{home}/formal_work/WORKER_TERMINAL.json'
    native_path = f'{home}/NATIVE_TERMINAL.json'
    with requests.Session() as session:
        bodies = {name: read_small(session, urls[name]) for name in (scopes[0], terminal_path, native_path)}
    scope = json.loads(bodies[scopes[0]])
    terminal = json.loads(bodies[terminal_path])
    assert scope['original_contract_sha256'] == CONTRACT and scope['unknown'] == UNKNOWN
    assert scope['formal_batch']['root_admission'] == config['payload']['formal_admission']
    assert scope['formal_batch']['selected'] == config['freeze']['selected']
    assert terminal['inherited_native_commits'] == config['arguments']['inherited_commits']
    assert [commit['unit'] for commit in terminal['native_local_commits']] == config['freeze']['selected']
    assert terminal['summary']['counts']['NOT_RUN'] == 106
    assert terminal['summary']['counts']['UNKNOWN_OPEN_NO_REPLAY'] == 2
    return dict(config, schema='ACT055_LEGACY_CLOUD_ACCEPTANCE_INPUT_V1', identity=identity,
                mount_ref=LEGACY_REF + '/1', home_name=home, expected_names=sorted(urls),
                original_compact={name: content_proof(body) for name, body in bodies.items()},
                save_response_proof=save_proof, provider_input_refs=provider_inputs,
                failed_saves=failed_saves, automatic_replay=False)


def main():
    import requests
    from research.kaggle_adapter_20261024.account import authenticated_api

    try:
        config = build(authenticated_api())
    except requests.RequestException as exc:
        status = getattr(exc.response, 'status_code', None)
        raise SystemExit(f'ACT055 provider read failed ({type(exc).__name__}, HTTP {status})') from None
    persist(INPUT_CONFIG, json_bytes(config))
    print(json.dumps(dict(status='ACT055_LEGACY_CLOUD_INPUT_VERIFIED', path=str(INPUT_CONFIG),
                          proof=proof(INPUT_CONFIG), identity=config['identity'],
                          files=len(config['expected_names']), original_compact=config['original_compact'],
                          scientific_calls=0, provider_mutations=0)))


if __name__ == '__main__':
    main()
