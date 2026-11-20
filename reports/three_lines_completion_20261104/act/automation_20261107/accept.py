"""Root accepts only original terminal outputs tied to the exact saved notebook."""
import hashlib
from pathlib import Path
import sys
import time

from common import (
    CONTRACT, HISTORY_NAME, INHERITED, QUALIFICATION, ROOT, UNKNOWN, acceptance_chain,
    acceptance_path, accepted_status, case, eligible, prepared, proof, put, read, reference,
    transaction, policy_for_revision,
)
from prepare import MANIFEST

COUNTERS = {'controls': 'control_entered', 'physics_steps': 'physics_reserved', 'neural_queries': 'query_entered'}
TERMINAL = {'COMPLETE', 'ERROR', 'CANCELLED'}


def verify(revision, output):
    package = prepared(revision)
    inputs = package / 'delta_input'
    sys.path.insert(0, str(inputs))
    import native
    from frontier import members
    from history_pack import unpack_pack
    from prepare import scratch
    import numpy as np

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
    scope = read(home / 'FORMAL_SCOPE.json')
    work = home / 'formal_work'
    evaluation = work / 'evaluation'
    contract = read(evaluation / 'CONTRACT.json')
    partition = frozen['partition_before']
    previous = eligible()[:partition['accepted'] - INHERITED]
    selected = frozen['selected']
    assert selected == eligible()[len(previous):len(previous) + len(selected)]
    assert scope['formal_batch']['root_admission'] == payload['formal_admission']
    assert scope['formal_batch']['selected'] == selected and scope['formal_batch']['previous_committed'] == previous
    if revision >= 46:
        policy = policy_for_revision(revision)
        assert frozen['engineering_session_policy'] == policy
        assert payload['formal_admission']['engineering_revision'] == revision
        assert payload['formal_admission']['provider_seconds'] == policy['provider_seconds']
        assert scope['budget']['wall_seconds'] == policy['scope_wall_seconds']
        expected = dict(controls=len(selected) * 1000, physics_steps=len(selected) * 50000,
                        neural_queries=len(selected) * 167)
        assert scope['formal_batch']['new_budget'] == expected
        assert all(scope['budget'][key] == scope['formal_batch']['prior_spent'][key] + cap
                   for key, cap in expected.items())
    assert scope['original_contract_sha256'] == native.digest(contract) == CONTRACT
    assert scope['native_persistence_revision'] == dict(
        schema='ACT027_NATIVE_OUTPUT_V1', qualification_queries_before=frozen['qualification_before'],
        qualification_query_cap=QUALIFICATION, provider_output_verified=False)
    assert scope['unknown'] == UNKNOWN and scope['denominator'] == 384 and not scope['old_run_reopened']
    assert read(home / 'LIFECYCLE.json')['after_reap'] == []
    terminal = read(work / 'WORKER_TERMINAL.json')
    assert terminal['scope_sha256'] == native.digest(scope)
    assert terminal['summary']['counts']['UNKNOWN_OPEN_NO_REPLAY'] == 2
    assert not terminal['confirmatory_statistics_allowed'] and terminal['denominator'] == 384
    receipt = read(home / 'NATIVE_TERMINAL.json')
    archive_path = home / 'FORMAL_TERMINAL.tar'
    assert receipt['status'] == native.STATUS and receipt['provider_output_verified'] is False
    assert receipt['archive'] == native.proof(archive_path, 'TERMINAL', None)
    archive = members(archive_path.read_bytes())
    for name, raw in archive.items():
        path = home / ('formal_work/' + name[5:] if name.startswith('work/') else name)
        assert path.read_bytes() == raw, name
    assert archive['FORMAL_SCOPE.json'] == (home / 'FORMAL_SCOPE.json').read_bytes()

    completed, commits = [], []
    costs = dict.fromkeys(COUNTERS, 0)
    episodes = evaluation / 'episodes'
    for unit in selected:
        folder = episodes / native.digest(unit)
        if not folder.exists():
            continue
        commit = native.validate_commit(folder, contract, unit)
        result = read(folder / 'RESULT.json')
        model = contract['model_bindings'][result['model_id']]
        assert all(result['identity'].get(k) == model[k]
                   for k in ('model_id', 'dose', 'seed', 'step', 'checkpoint_sha256', 'normalization_sha256'))
        with np.load(folder / 'INITIAL_PIXELS.npz') as pixels:
            pixel_sha = hashlib.sha256(b''.join(pixels[k].tobytes() for k in ('cam_top', 'cam_side'))).hexdigest()
        assert result['initial_pixels_sha256'] == pixel_sha
        assert {p.name for p in folder.iterdir() if p.is_file()} == set(native.FILES) | {native.COMMIT}
        for key, counter in COUNTERS.items():
            costs[key] += result['counters'].get(counter, 0)
        completed.append(unit)
        commits.append(commit)
    assert completed and completed == selected[:len(completed)]
    assert {p.name for p in episodes.iterdir()} == {native.digest(u) for u in completed}
    assert terminal['native_local_commits'] == commits
    assert terminal['inherited_native_commits'] == [
        c for _, record in acceptance_chain(revision - 1) for c in record['native_commits']]
    counts = terminal['summary']['counts']
    assert counts['NOT_RUN'] == partition['known_unexecuted'] - len(completed)
    assert sum(counts[k] for k in ('SUCCESS', 'FAILURE', 'INVALID_INITIAL')) == partition['accepted'] + len(completed)

    qualification = read(work / 'QUALIFICATION_NATIVE.json')
    assert qualification['status'] == native.STATUS and qualification['provider_output_verified'] is False
    assert qualification['qualification_queries_before'] == frozen['qualification_before']
    assert qualification['qualification_query_cap'] == QUALIFICATION
    assert qualification['contract_sha256'] == CONTRACT and qualification['decision_sha256'] == scope['original_decision_sha256']
    assert qualification['continuation_id'] == scope['continuation_id']
    assert qualification['deployment_identity'] == scope['deployment_identity']
    assert qualification['files'] == {p.relative_to(work / 'qualification').as_posix(): native.sha(p)
                                      for p in (work / 'qualification').rglob('*') if p.is_file()}
    q = read(work / 'qualification/RESULT.json')
    assert q['status'] == 'FOUR_MODEL_NATIVE_PREFIX_PASS'
    assert q['counts'] == dict(query_entered=4, query_returned=4, served_action=4)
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
