"""ACT exact one-Save, source-bound snapshot and terminal acceptance entrypoints."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

from common import (
    AUTHORITY, OWNER, RECOVERY, ROOT, acceptance_path, case, observer, policy_for_revision,
    prepared, proof, put, read, reference, require_running_allowed, transaction,
)
from prepare import check

sys.path.insert(0, str(RECOVERY.parent.parent))


def source_now(api, revision):
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest,
    )
    from live_relay_pin import notebook_equivalent
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    identity = read(acceptance_path(revision))['identity']
    ref = reference(revision)
    assert identity['ref'] == ref and identity['version'] == 1
    status = ApiGetKernelSessionStatusRequest()
    status.user_name = OWNER
    status.kernel_slug = ref.split('/')[1]
    assert sdk_read(api, 'get_kernel_session_status', status).status.name == identity['provider_status']
    request = ApiGetKernelRequest()
    request.user_name = OWNER
    request.kernel_slug = ref.split('/')[1]
    request.version_label = 'v1'
    actual = sdk_read(api, 'get_kernel', request)
    meta = actual.metadata
    assert meta.id == identity['kernel_id'] and meta.current_version_number == 1 and meta.is_private and meta.ref == ref
    assert hashlib.sha256(actual.blob.source.encode()).hexdigest() == identity['source_sha256']
    assert notebook_equivalent(actual.blob.source, (prepared(revision) / 'kernel/notebook.ipynb').read_text('utf8'))
    return {**identity, 'mount_member_hash_gate_before_science': True, 'mount_verified': False}


def save(revision, *, resume_pre_attempt=False):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.kaggle_adapter_20261024.account import authenticated_api, normalized_quota

    require_running_allowed(revision)
    frozen, meta = check(revision)
    ref = reference(revision)
    tx = transaction(revision)
    session_seconds = policy_for_revision(revision)['provider_seconds']
    assert not (tx / 'SAVE_ATTEMPT.json').exists() and not (tx / 'SAVE_RESPONSE.json').exists(), 'Existing send boundary requires reconciliation'
    assert tx.parent.exists() == resume_pre_attempt, 'Explicit pre-attempt reconciliation required'
    api = authenticated_api()
    account = normalized_quota(sdk_read(api, 'get_accelerator_quota_statistics'))
    quota = account['gpuQuota']
    def seconds(key):
        return float(str(quota[key]).removesuffix('s'))
    available = seconds('totalTimeAllowed') - seconds('timeUsed') - seconds('timeReserved')
    if available < session_seconds:
        print(json.dumps(dict(status='GPU_QUOTA_INSUFFICIENT', available_seconds=available,
                              next_refresh=account.get('quotaRefreshTime'), provider_mutations=0)), flush=True)
        raise SystemExit(23)
    sources = [source_now(api, r) for r in frozen['recent']]
    absence = targeted_absence(api, ref, {'ref': reference(revision - 1)})
    package = prepared(revision)
    binding = dict(ref=ref, freeze=proof(package / 'FREEZE.json'),
                   verification=proof(package / 'VERIFICATION.json'), sources=sources,
                   quota=quota, absence=absence, provider_seconds=session_seconds,
                   original_per_unit_scientific_budget_unchanged=True,
                   engineering_session_policy=policy_for_revision(revision),
                   automatic_replay=False, authority=AUTHORITY)
    if resume_pre_attempt:
        prior = read(tx / 'INTENT.json')
        claim_path = RECOVERY / 'save_claims' / (hashlib.sha256(ref.encode()).hexdigest() + '.json')
        claim = read(claim_path)
        assert claim == dict(ref=ref, binding=prior, transaction=str(tx.parent.resolve()), automatic_replay=False)
        ignored = {'quota', 'absence'}
        assert {k: v for k, v in prior.items() if k not in ignored} == {k: v for k, v in binding.items() if k not in ignored}
        put(tx / f'PRE_ATTEMPT_READBACK_{time.time_ns()}.json',
            dict(intent=proof(tx / 'INTENT.json'), current_readback=binding, provider_mutations=0))
    else:
        tx.mkdir(parents=True)
        put(tx / 'INTENT.json', binding)
        spec = importlib.util.spec_from_file_location('act_flat_one_save_claim',
            RECOVERY.parent / 'formal_one_dispatch001/dispatch.py')
        claims = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(claims)
        claims.HERE = RECOVERY
        claims.claim('save', ref, binding, tx.parent)

    req = ApiSaveKernelRequest()
    req.slug = ref
    req.new_title = meta['title']
    req.text = (package / 'kernel/notebook.ipynb').read_text('utf8')
    req.language = 'python'
    req.kernel_type = 'notebook'
    req.is_private = True
    req.enable_gpu = True
    req.enable_tpu = False
    req.enable_internet = True
    req.machine_shape = 'NvidiaTeslaT4'
    req.dataset_data_sources = meta['dataset_sources']
    req.kernel_data_sources = meta['kernel_sources']
    req.session_timeout_seconds = session_seconds
    req.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    require_running_allowed(revision)
    assert check(revision)[0] == frozen
    assert [source_now(api, r) for r in frozen['recent']] == sources
    require_running_allowed(revision)
    assert not (tx / 'SAVE_ATTEMPT.json').exists() and not (tx / 'SAVE_RESPONSE.json').exists()
    put(tx / 'SAVE_ATTEMPT.json', dict(ref=ref, automatic_replay=False, observed_epoch=time.time()))
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(req).to_dict()
    put(tx / 'SAVE_RESPONSE.json', saved)
    assert saved['kernelId'] and saved['versionNumber'] == 1 and saved['ref'].removeprefix('/code/') == ref
    assert not any(value for key, value in saved.items() if key.startswith('invalid'))
    print(json.dumps(dict(status='SINGLE_SAVE_RETURNED', revision=revision,
                          ref=ref, kernel_id=saved['kernelId'], version=1)), flush=True)


def snapshot(revision):
    path = ROOT / 'reports/three_lines_completion_20261031/smolvla/recovery042_native/provider042.py'
    spec = importlib.util.spec_from_file_location('act_flat_exact_snapshot', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.P = prepared(revision)
    module.TX = transaction(revision)
    module.REF = reference(revision)
    module.PRIVATE = observer(revision) / 'private'
    module.PRIVATE.mkdir(parents=True, exist_ok=True)
    module.snapshot()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('save', 'save-resume', 'snapshot', 'accept'))
    parser.add_argument('revision', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.operation == 'accept':
        from accept import accept
        record = accept(args.revision, args.output)
        print(json.dumps(dict(status=record['status'], partition=record['formal_partition_after'])), flush=True)
    elif args.operation == 'save-resume':
        save(args.revision, resume_pre_attempt=True)
    else:
        globals()[args.operation](args.revision)


if __name__ == '__main__':
    main()
