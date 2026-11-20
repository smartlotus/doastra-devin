"""Run the frozen ACT successor assembly and replay checks on Kaggle CPU."""

import argparse
import hashlib
import json
from pathlib import Path

from common import (INHERITED, LEGACY_COUNT, ROOT, UNKNOWN, prepared, proof, put,
                    read, reference, require_running_allowed)
from prepare import CPU_PASS, check

RECEIPT = 'ACT_CLOUD_FRONTIER_PREFLIGHT.json'
STATUS = 'ACT_CLOUD_FRONTIER_PREFLIGHT_PASS'
WALL_SECONDS = 1200


def build(revision, package, *, trial):
    frozen, metadata = check(revision, require_cpu=False, trial_package=package if trial else None)
    notebook = read(package / 'kernel/notebook.ipynb')
    code = ''.join(notebook['cells'][0]['source'])
    gate = '_working = Path("/kaggle/working")'
    assert code.count(gate) == 1
    assembly = code[:code.index(gate)]
    code = '''import signal
def _preflight_timeout(*_):
 raise TimeoutError("ACT CPU preflight deadline")
signal.signal(signal.SIGALRM, _preflight_timeout)
signal.alarm(960)
''' + assembly
    freeze_sha = proof(package / 'FREEZE.json')['sha256']
    context = {k: frozen[k] for k in ('selected', 'partition_before')}
    code += f'''
import tempfile
from preflight_evidence import verify_frontier
with tempfile.TemporaryDirectory(prefix="act-preflight-") as _workspace:
 _verified = verify_frontier(target, Path(_workspace), {context!r},
                             inherited_count={INHERITED}, legacy_count={LEGACY_COUNT}, unknown={UNKNOWN!r})
 _verified.update(status={STATUS!r}, revision={revision}, freeze_sha256={freeze_sha!r},
                  scientific_calls=0, gpu_calls=0, worker_intercepted=True, provider_mount_verified=True)
 Path("/kaggle/working/{RECEIPT}").write_text(json.dumps(_verified), encoding="utf8")
signal.alarm(0)
'''
    compile(code, '<ACT cloud CPU preflight>', 'exec')
    return code, frozen, metadata


def write_package(run, ref, revision, code, frozen, metadata, freeze, *, trial):
    run.mkdir(parents=True, exist_ok=False)
    source = run / 'source.py'
    source.write_text(code, encoding='utf8', newline='\n')
    put(run / 'PACKAGE.json', dict(ref=ref, revision=revision, freeze=freeze, frozen=frozen,
                                   metadata=metadata, source=proof(source), trial_only=trial))


def stage_trial(revision, run):
    from unittest.mock import patch
    from prepare import make, scratch

    if run.exists():
        raise FileExistsError('Existing ACT CPU preflight must be reconciled')
    with scratch(revision) as temp:
        package = temp / 'trial'
        with patch('prepare.require_running_allowed'):
            make(revision, trial_package=package)
        code, frozen, metadata = build(revision, package, trial=True)
        freeze = proof(package / 'FREEZE.json')
    ref = f'lotus30/doastra-act-cloud-cpu-frontier-{revision:03}-20261108'
    write_package(run, ref, revision, code, frozen, metadata, freeze, trial=True)


def stage_production(revision, run):
    package = prepared(revision)
    freeze = proof(package / 'FREEZE.json')
    code, frozen, metadata = build(revision, package, trial=False)
    assert proof(package / 'FREEZE.json') == freeze
    ref = f'lotus30/doastra-act-cpu-preflight-{revision:03}-{freeze["sha256"][:12]}'
    write_package(run, ref, revision, code, frozen, metadata, freeze, trial=False)


def staged_package(revision, run, *, production):
    package = read(run / 'PACKAGE.json')
    assert package['revision'] == revision and proof(run / 'source.py') == package['source']
    assert package['trial_only'] is (not production)
    if production:
        frozen, metadata = check(revision, require_cpu=False)
        assert (frozen, metadata) == (package['frozen'], package['metadata'])
        assert proof(prepared(revision) / 'FREEZE.json') == package['freeze']
    return package


def submit(revision, run, *, production=False):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    from provider import source_now
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.kaggle_adapter_20261024.account import authenticated_api

    if production:
        require_running_allowed(revision)
    if not run.exists():
        (stage_production if production else stage_trial)(revision, run)
    package = staged_package(revision, run, production=production)
    assert not (run / 'SAVE_ATTEMPT.json').exists(), 'Existing preflight save attempt requires readback'
    api = authenticated_api()
    ref = package['ref']
    sources = [source_now(api, old) for old in package['frozen']['recent']]
    absence = targeted_absence(api, ref, {'ref': reference(revision - 1)})
    request = ApiSaveKernelRequest()
    request.slug = ref
    request.new_title = ref.split('/')[1]
    request.text = (run / 'source.py').read_text(encoding='utf8')
    request.language = 'python'
    request.kernel_type = 'script'
    request.is_private = True
    request.enable_gpu = False
    request.enable_tpu = False
    request.enable_internet = False
    request.dataset_data_sources = package['metadata']['dataset_sources']
    request.kernel_data_sources = package['metadata']['kernel_sources']
    request.session_timeout_seconds = WALL_SECONDS
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    if production:
        assert staged_package(revision, run, production=True) == package
        require_running_allowed(revision)
    put(run / 'SAVE_ATTEMPT.json', dict(ref=ref, package=proof(run / 'PACKAGE.json'),
                                      sources=sources, absence=absence, automatic_replay=False))
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    put(run / 'SAVE_RESPONSE.json', saved)
    assert saved['ref'].removeprefix('/code/').lstrip('/') == ref and saved['versionNumber'] == 1
    assert saved['kernelId'] > 0 and not any(value for key, value in saved.items() if key.startswith('invalid'))
    return saved


def production_receipt(api, ref):
    import requests
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    from accept_cloud import read_small

    request = ApiListKernelSessionOutputRequest()
    request.user_name, request.kernel_slug = ref.split('/')
    request.version_label, request.page_size = 'v1', 100
    with api.build_kaggle_client() as client:
        output = client.kernels.kernels_api_client.list_kernel_session_output(request)
    assert not output.next_page_token, 'Exact CPU preflight output inventory exceeds one page'
    urls = [item.url for item in output.files or [] if item.file_name == RECEIPT]
    assert len(urls) == 1, 'Exact CPU preflight receipt is absent or ambiguous'
    with requests.Session() as session:
        return read_small(session, urls[0])


def observe(revision, run, *, production=False):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiGetKernelSessionStatusRequest
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.kaggle_adapter_20261024.account import authenticated_api

    package = staged_package(revision, run, production=production)
    saved = read(run / 'SAVE_RESPONSE.json')
    ref = package['ref']
    assert saved['ref'].removeprefix('/code/').lstrip('/') == ref and saved['versionNumber'] == 1
    if production:
        attempt = read(run / 'SAVE_ATTEMPT.json')
        assert attempt['ref'] == ref and attempt['package'] == proof(run / 'PACKAGE.json')
        assert attempt['automatic_replay'] is False
    source_request, status_request = ApiGetKernelRequest(), ApiGetKernelSessionStatusRequest()
    for request in (source_request, status_request):
        request.user_name, request.kernel_slug = ref.split('/')
        request.version_label = 'v1'
    api = authenticated_api()
    actual = sdk_read(api, 'get_kernel', source_request)
    meta = actual.metadata
    assert (meta.ref, meta.id, meta.current_version_number) == (ref, saved['kernelId'], 1)
    assert meta.is_private and not (meta.enable_gpu or meta.enable_tpu or meta.enable_internet)
    assert actual.blob.source.strip() == (run / 'source.py').read_text(encoding='utf8').strip()
    status = sdk_read(api, 'get_kernel_session_status', status_request).status.name
    result = dict(provider_status=status, kernel_id=saved['kernelId'])
    if not production and status in ('COMPLETE', 'ERROR', 'CANCELLED'):
        api.kernels_output(ref + '/1', path=str(run), file_pattern=r'^ACT_CLOUD_FRONTIER_PREFLIGHT[.]json$')
    if status == 'COMPLETE':
        body = production_receipt(api, ref) if production else (run / RECEIPT).read_bytes()
        receipt = json.loads(body)
        assert receipt['revision'] == revision and receipt['status'] == STATUS
        assert receipt['freeze_sha256'] == package['freeze']['sha256']
        for key in ('selected', 'partition_before'):
            assert receipt[key] == package['frozen'][key]
        assert receipt['scientific_calls'] == receipt['gpu_calls'] == 0
        assert receipt['provider_mount_verified'] is receipt['worker_intercepted'] is True
        assert set(UNKNOWN) <= set(receipt['replay_rejections'])
        if production:
            from accept_cloud import json_bytes, persist

            assert receipt['native_commits'] == receipt['partition_before']['accepted'] - INHERITED - LEGACY_COUNT
            assert staged_package(revision, run, production=True) == package
            persist(run / RECEIPT, body)
            provider = dict(ref=ref, kernel_id=meta.id, version=1, provider_status=status,
                            source_sha256=hashlib.sha256(actual.blob.source.encode('utf8')).hexdigest(),
                            receipt=proof(run / RECEIPT))
            verification = dict(receipt, status=CPU_PASS, freeze=package['freeze'], trial_only=False,
                                provider_mutations=0, qualification_before=package['frozen']['qualification_before'],
                                preflight_provider=provider)
            target = prepared(revision) / 'VERIFICATION.json'
            persist(target, json_bytes(verification))
            result.update(verification=proof(target), preflight_provider=provider)
        result.update(receipt=proof(run / RECEIPT), next_units=len(receipt['selected']))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('stage_trial', 'stage_production', 'submit', 'observe'))
    parser.add_argument('revision', type=int)
    parser.add_argument('--production', action='store_true', help='Use the exact prepared production freeze')
    args = parser.parse_args()
    if args.production and args.action == 'stage_trial':
        parser.error('stage_trial cannot use --production')
    production = args.production or args.action == 'stage_production'
    mode = 'production' if production else 'trial'
    run = ROOT / f'.runtime/act_cloud_first/frontier_cpu_{mode}_{args.revision:03}'
    if args.action.startswith('stage_'):
        result = (stage_production if production else stage_trial)(args.revision, run)
    else:
        result = (submit if args.action == 'submit' else observe)(args.revision, run, production=production)
    print(json.dumps(result))
