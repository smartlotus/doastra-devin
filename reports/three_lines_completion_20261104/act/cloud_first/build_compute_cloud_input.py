"""Bind a closed ACT compute Save to a separate cloud evidence publisher."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in ('finite_chain', 'continuation028')]

from accept_cloud import RECEIPTS, compact_paths, content_proof, json_bytes, persist, read_small
from build_legacy_cloud_input import FROZEN_MODULES, VERIFY_MODULES, exact_snapshot
from collect import load_receiver
from common import (
    CONTRACT, HISTORY_NAME, INHERITED, QUALIFICATION, ROOT, UNKNOWN, acceptance_path, eligible,
    lock, policy_for_revision, prepared, proof, read, reference, require_running_allowed, transaction,
)
from prepare import bindings, check

SCHEMA = 'ACT_COMPUTE_CLOUD_ACCEPTANCE_INPUT_V1'
TERMINAL = {'COMPLETE', 'ERROR', 'CANCELLED'}


def config_path(revision):
    return ROOT / f'.runtime/act_cloud_first/compute{revision:03}/ACT{revision:03}_CLOUD_INPUT_001.json'


def local_bindings(revision):
    if type(revision) is not int or not 56 <= revision < 1000:
        raise ValueError('ACT compute publisher input requires revision >= 56')
    package = prepared(revision)
    inputs = package / 'delta_input'
    frozen, metadata = check(revision)
    assert frozen['drive_export_mode'] == 'separate_cloud_publisher'
    assert metadata['id'] == frozen['ref'] == reference(revision)
    freeze_proof = proof(package / 'FREEZE.json')
    payload = read(inputs / 'PAYLOAD.json')
    assert payload['runtime_sources'] == frozen['runtime_sources']
    records, nodes, _, recent, partition, selected = bindings(revision)
    assert frozen['input_receipts'] == {str(rev): proof(acceptance_path(rev)) for rev, _ in records}
    previous = records[-1][1]
    assert frozen['qualification_before'] == previous['known_qualification_queries_after']
    assert payload['formal_admission']['known_qualification_query_spend'] == frozen['qualification_before']
    assert payload['formal_admission']['engineering_revision'] == revision
    assert payload['formal_admission']['episodes'] == len(selected)
    inherited = [commit for _, row in records for commit in row['native_commits']]
    cpu = read(package / 'VERIFICATION.json')
    assert cpu['native_commits'] == len(inherited)
    assert cpu['qualification_before'] == frozen['qualification_before']
    assert cpu['provider_mount_verified'] is True and cpu['trial_only'] is False
    assert cpu['preflight_provider']['provider_status'] == 'COMPLETE'
    policy = policy_for_revision(revision)
    assert partition['unknown_no_replay'] == len(UNKNOWN)

    tx = transaction(revision)
    ref = frozen['ref']
    intent, attempt, saved = [read(tx / name) for name in ('INTENT.json', 'SAVE_ATTEMPT.json', 'SAVE_RESPONSE.json')]
    assert intent['ref'] == attempt['ref'] == ref
    assert intent['freeze'] == freeze_proof and intent['verification'] == proof(package / 'VERIFICATION.json')
    assert intent['engineering_session_policy'] == policy and intent['provider_seconds'] == policy['provider_seconds']
    assert intent['original_per_unit_scientific_budget_unchanged'] is True
    assert intent['automatic_replay'] is attempt['automatic_replay'] is False
    for source, (rev, row) in zip(intent['sources'], ((rev, row) for rev, row in records if rev in recent), strict=True):
        assert all(source[key] == value for key, value in row['identity'].items()), rev
    assert type(saved['kernelId']) is int and saved['kernelId'] > 0
    assert saved['ref'] == '/code/' + ref and saved['versionNumber'] == 1
    assert not any(value for key, value in saved.items() if key.startswith('invalid'))

    modules = {name: (inputs / name).read_text(encoding='utf8') for name in (*FROZEN_MODULES, *VERIFY_MODULES)}
    arguments = dict(eligible_units=eligible(), inherited_count=INHERITED, contract_sha256=CONTRACT,
                     original_unknown=UNKNOWN, qualification_cap=QUALIFICATION, policy=policy,
                     inherited_commits=inherited)
    return dict(schema=SCHEMA, revision=revision, freeze=frozen, freeze_proof=freeze_proof,
                payload=payload, payload_proof=frozen['payload'], arguments=arguments, modules=modules,
                history_nodes=nodes if frozen['publish_relay'] else None,
                save_intent_proof=proof(tx / 'INTENT.json'), save_attempt_proof=proof(tx / 'SAVE_ATTEMPT.json'),
                automatic_replay=False), metadata, package, tx, saved


def validate_compact(config, names, bodies):
    home, (scope_name, terminal_name) = compact_paths(names)
    native_name = f'{home}/NATIVE_TERMINAL.json'
    assert home == PurePosixPath(config['payload']['output']).name
    assert all(PurePosixPath(name).parts[0] == home for name in names - {HISTORY_NAME})
    frozen = config['freeze']
    assert (HISTORY_NAME in names) is frozen['publish_relay']
    assert set(bodies) == {scope_name, terminal_name, native_name}
    scope, terminal, native = (json.loads(bodies[name]) for name in (scope_name, terminal_name, native_name))
    assert scope['original_contract_sha256'] == CONTRACT and scope['unknown'] == UNKNOWN
    assert scope['formal_batch']['root_admission'] == config['payload']['formal_admission']
    assert scope['formal_batch']['selected'] == frozen['selected']
    accepted = frozen['partition_before']['accepted'] - INHERITED
    assert scope['formal_batch']['previous_committed'] == config['arguments']['eligible_units'][:accepted]
    canonical_scope = json.dumps(scope, sort_keys=True, allow_nan=False).encode()
    assert terminal['scope_sha256'] == hashlib.sha256(canonical_scope).hexdigest()
    assert terminal['denominator'] == scope['denominator'] == 384
    assert terminal['confirmatory_statistics_allowed'] is False
    assert terminal['inherited_native_commits'] == config['arguments']['inherited_commits']
    completed = [commit['unit'] for commit in terminal['native_local_commits']]
    if not completed:
        raise ValueError('Exact ACT compute Save has zero completed native units')
    assert completed == frozen['selected'][:len(completed)]
    assert set(completed).isdisjoint(UNKNOWN)
    counts = terminal['summary']['counts']
    before = frozen['partition_before']
    assert counts['NOT_RUN'] == before['known_unexecuted'] - len(completed)
    assert counts['UNKNOWN_OPEN_NO_REPLAY'] == len(UNKNOWN)
    assert sum(counts[key] for key in ('SUCCESS', 'FAILURE', 'INVALID_INITIAL')) == before['accepted'] + len(completed)
    assert native['status'] == 'LOCAL_FSYNC_PENDING_KAGGLE_TERMINAL_PUBLICATION'
    assert native['provider_output_verified'] is False
    archive = native['archive']
    assert archive['kind'] == 'TERMINAL' and archive['unit'] is None
    assert type(archive['bytes']) is int and archive['bytes'] > 0
    assert re.fullmatch(r'[0-9a-f]{64}', archive['sha256'])
    assert f'{home}/FORMAL_TERMINAL.tar' in names
    return home, completed


def build(api, revision):
    import requests

    config, metadata, package, tx, saved = local_bindings(revision)
    with api.build_kaggle_client() as client:
        http = client.http_client()
        http._init_session()
        send = http._session.send

        def bounded_send(request, **options):
            return send(request, timeout=(15, 30), **options)

        http._session.send = bounded_send
        identity, meta, entries, _, save_proof = exact_snapshot(
            client.kernels.kernels_api_client, load_receiver(), tx.parent.resolve(), saved['kernelId'],
            config['freeze']['ref'], package)
    if identity['provider_status'] not in TERMINAL:
        raise ValueError(f"Exact ACT compute Save is {identity['provider_status']}")
    if not entries:
        raise ValueError(f"Exact ACT compute Save is {identity['provider_status']} with empty terminal output")
    assert meta.enable_gpu and meta.enable_internet and not meta.enable_tpu
    assert meta.machine_shape == metadata['machine_shape'] == 'NvidiaTeslaT4'
    provider_inputs = dict(datasets=sorted(meta.dataset_data_sources), kernels=sorted(meta.kernel_data_sources))
    for key, field in (('datasets', 'dataset_sources'), ('kernels', 'kernel_sources')):
        assert provider_inputs[key] == sorted(source.rsplit('/', 1)[0] for source in metadata[field])
    urls = {item['name']: item['url'] for item in entries}
    assert len(urls) == len(entries) and not urls.keys() & set(RECEIPTS)
    home, paths = compact_paths(urls)
    compact_names = (*paths, f'{home}/NATIVE_TERMINAL.json')
    if not set(compact_names) <= urls.keys():
        raise ValueError('Exact ACT compute Save lacks the native terminal records')
    with requests.Session() as session:
        bodies = {name: read_small(session, urls[name]) for name in compact_names}
    home, completed = validate_compact(config, set(urls), bodies)
    return dict(config, identity=identity, mount_ref=identity['ref'] + '/1', home_name=home,
                expected_names=sorted(urls), completed_units=completed,
                original_compact={name: content_proof(body) for name, body in bodies.items()},
                save_response_proof=save_proof, provider_input_refs=provider_inputs)


def wait_for_compute(api, revision, wait_seconds):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiGetKernelSessionStatusRequest
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    _, _, _, _, saved = local_bindings(revision)
    source, query = ApiGetKernelRequest(), ApiGetKernelSessionStatusRequest()
    ref = reference(revision)
    for request in (source, query):
        request.user_name, request.kernel_slug = ref.split('/')
        request.version_label = 'v1'
    meta = sdk_read(api, 'get_kernel', source).metadata
    assert (meta.ref, meta.id, meta.current_version_number) == (ref, saved['kernelId'], 1)
    assert meta.is_private and meta.enable_gpu
    deadline = time.monotonic() + wait_seconds
    previous = None
    while time.monotonic() < deadline:
        require_running_allowed(revision)
        status = sdk_read(api, 'get_kernel_session_status', query).status.name
        if status != previous:
            print(json.dumps(dict(revision=revision, kernel_id=meta.id, version=1, provider_status=status)), flush=True)
            previous = status
        if status in TERMINAL:
            return
        time.sleep(min(60, max(0, deadline - time.monotonic())))
    raise TimeoutError('ACT compute watcher deadline reached. Reconcile the same provider version.')


def main():
    import requests
    from research.kaggle_adapter_20261024.account import authenticated_api

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision', type=int)
    parser.add_argument('--wait-seconds', type=int, default=0)
    parser.add_argument('--stage-from-version', type=int)
    args = parser.parse_args()
    if not 0 <= args.wait_seconds <= 14400:
        parser.error('--wait-seconds must be between 0 and 14400')
    api = authenticated_api()
    try:
        if args.wait_seconds:
            wait_for_compute(api, args.revision, args.wait_seconds)
        config = build(api, args.revision)
        target = config_path(args.revision)
        persist(target, json_bytes(config))
        print(json.dumps(dict(status='ACT_COMPUTE_CLOUD_INPUT_VERIFIED', path=str(target), proof=proof(target),
                              identity=config['identity'], files=len(config['expected_names']),
                              completed=len(config['completed_units']), scientific_calls=0, provider_mutations=0)), flush=True)
        if args.stage_from_version is not None:
            from publish_legacy055 import stage

            with lock(HERE.parent / 'finite_chain/.act_chain.lock'):
                result = stage(api, target, run=False, base_version=args.stage_from_version)
            print(json.dumps(dict(status='ACT_PUBLISHER_EDITOR_DRAFT_READY', revision=args.revision,
                                  kernel_id=result['kernelId'], version=result['versionNumber'])), flush=True)
    except requests.RequestException as exc:
        status = getattr(exc.response, 'status_code', None)
        raise SystemExit(f'ACT provider operation failed ({type(exc).__name__}, HTTP {status})') from None


if __name__ == '__main__':
    main()
