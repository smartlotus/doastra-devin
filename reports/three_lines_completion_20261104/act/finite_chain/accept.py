"""Root accepts only original terminal outputs tied to the exact saved notebook."""
from pathlib import Path
import sys
import time

from common import (
    CONTRACT, HISTORY_NAME, INHERITED, QUALIFICATION, ROOT, UNKNOWN, acceptance_chain,
    acceptance_path, accepted_status, case, eligible, prepared, proof, put, read, reference,
    transaction, policy_for_revision,
)
from prepare import MANIFEST
from runtime.native_evidence import verify_native

TERMINAL = {'COMPLETE', 'ERROR', 'CANCELLED'}


def verify(revision, output):
    package = prepared(revision)
    inputs = package / 'delta_input'
    sys.path.insert(0, str(inputs))
    from history_pack import unpack_pack
    from prepare import scratch

    output = Path(output).resolve()
    collection_path = output / 'ROOT_COLLECTION.json'
    collection = read(collection_path)
    saved = read(transaction(revision) / 'SAVE_RESPONSE.json')
    frozen = read(package / 'FREEZE.json')
    payload = read(inputs / 'PAYLOAD.json')
    assert collection['status'] == 'EXACT_TERMINAL_OUTPUT_COLLECTED' and collection['inventory_complete']
    ref = reference(revision)
    assert (collection['ref'], collection['kernel_id'], collection['version']) == (ref, saved['kernelId'], 1)
    assert saved['ref'].removeprefix('/code/') == ref and saved['versionNumber'] == 1
    assert collection['provider_status'] in TERMINAL
    assert collection['source_binding'] == 'ALL_JSON_FIELDS_EQUAL_AFTER_SOURCE_ARRAY_JOIN'
    assert collection['frozen_notebook'] == frozen['notebook'] == proof(package / 'kernel/notebook.ipynb')
    files = collection['files']
    assert collection['output_file_count'] == len(files)
    for name, expected in files.items():
        path = output / name
        assert path.resolve().is_relative_to(output) and proof(path) == expected, name

    relay = None
    if frozen['publish_relay']:
        manifest = read(inputs / MANIFEST)
        assert proof(inputs / MANIFEST) == frozen['manifest']
        with scratch(revision) as tmp:
            # Validate the actual provider archive, not a claim about compression equality across platforms.
            unpack_pack(output / HISTORY_NAME, tmp, manifest['nodes'])
        relay = dict(nodes=len(manifest['nodes']), proof=files[HISTORY_NAME])
    else:
        assert HISTORY_NAME not in files

    scope_names = [name for name in files if name.count('/') == 1 and name.endswith('/FORMAL_SCOPE.json')]
    assert len(scope_names) == 1
    home = (output / scope_names[0]).parent
    native_evidence = verify_native(
        revision, home, frozen, payload, eligible_units=eligible(),
        inherited_commits=[c for _, record in acceptance_chain(revision - 1) for c in record['native_commits']],
        inherited_count=INHERITED, contract_sha256=CONTRACT, original_unknown=UNKNOWN,
        qualification_cap=QUALIFICATION, policy=policy_for_revision(revision),
    )
    completed, commits, costs = (native_evidence[k] for k in ('completed', 'commits', 'costs'))
    terminal, scope = (native_evidence[k] for k in ('terminal', 'scope'))
    partition, selected = frozen['partition_before'], frozen['selected']
    record = dict(status=accepted_status(revision),
        identity={k: collection[k] for k in ('ref', 'kernel_id', 'version', 'provider_status', 'source_sha256')},
        collection=dict(path=str(collection_path), **proof(collection_path)), native_terminal=proof(home / 'NATIVE_TERMINAL.json'),
        scope=proof(home / 'FORMAL_SCOPE.json'), contract_sha256=CONTRACT, source_output_root=str(home),
        raw_files=files, native_commits=commits, completed_units=completed, costs_new=costs,
        known_qualification_queries_after=frozen['qualification_before'] + QUALIFICATION,
        formal_partition_after=dict(accepted=partition['accepted'] + len(completed), unknown_no_replay=2,
                                    known_unexecuted=partition['known_unexecuted'] - len(completed)),
        next_units=selected[len(completed):], original_provider_status=collection['provider_status'],
        original_worker_status=terminal['status'], original_error_type=terminal['error_type'],
        original_unknown_no_replay=scope['unknown'], remote_terminal_verified=True,
        native_receipts_remain_local_pending_historical_record=True, scientific_success_claimed=False,
        provider_release_confirmed=False, transport_revision='EXACT_FLAT_RELAY_NATIVE027_RUNTIME',
        transport_freeze=proof(package / 'FREEZE.json'), observed_epoch=time.time())
    if relay:
        record['history_relay'] = relay
    return record


def accept(revision, output):
    path = acceptance_path(revision)
    assert not path.exists()
    record = verify(revision, output)
    put(path, record)
    return record
