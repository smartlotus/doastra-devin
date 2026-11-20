"""Verify closed ACT episode evidence on either the producer or the host."""

import hashlib

COUNTERS = {'controls': 'control_entered', 'physics_steps': 'physics_reserved', 'neural_queries': 'query_entered'}


def verify_native(revision, home, frozen, payload, *, eligible_units, inherited_commits,
                  inherited_count, contract_sha256, original_unknown, qualification_cap, policy):
    import native
    from frontier import members
    import numpy as np

    read = native.read
    scope = read(home / 'FORMAL_SCOPE.json')
    work = home / 'formal_work'
    evaluation = work / 'evaluation'
    contract = read(evaluation / 'CONTRACT.json')
    partition = frozen['partition_before']
    previous = eligible_units[:partition['accepted'] - inherited_count]
    selected = frozen['selected']
    assert selected == eligible_units[len(previous):len(previous) + len(selected)]
    assert scope['formal_batch']['root_admission'] == payload['formal_admission']
    assert scope['formal_batch']['selected'] == selected and scope['formal_batch']['previous_committed'] == previous
    if revision >= 46:
        assert frozen['engineering_session_policy'] == policy
        assert payload['formal_admission']['engineering_revision'] == revision
        assert payload['formal_admission']['provider_seconds'] == policy['provider_seconds']
        assert scope['budget']['wall_seconds'] == policy['scope_wall_seconds']
        expected = dict(controls=len(selected) * 1000, physics_steps=len(selected) * 50000,
                        neural_queries=len(selected) * 167)
        assert scope['formal_batch']['new_budget'] == expected
        assert all(scope['budget'][key] == scope['formal_batch']['prior_spent'][key] + cap
                   for key, cap in expected.items())
    assert scope['original_contract_sha256'] == native.digest(contract) == contract_sha256
    assert scope['native_persistence_revision'] == dict(
        schema='ACT027_NATIVE_OUTPUT_V1', qualification_queries_before=frozen['qualification_before'],
        qualification_query_cap=qualification_cap, provider_output_verified=False)
    assert scope['unknown'] == original_unknown and scope['denominator'] == 384 and not scope['old_run_reopened']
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
    assert terminal['inherited_native_commits'] == inherited_commits
    counts = terminal['summary']['counts']
    assert counts['NOT_RUN'] == partition['known_unexecuted'] - len(completed)
    assert sum(counts[k] for k in ('SUCCESS', 'FAILURE', 'INVALID_INITIAL')) == partition['accepted'] + len(completed)

    qualification = read(work / 'QUALIFICATION_NATIVE.json')
    assert qualification['status'] == native.STATUS and qualification['provider_output_verified'] is False
    assert qualification['qualification_queries_before'] == frozen['qualification_before']
    assert qualification['qualification_query_cap'] == qualification_cap
    assert qualification['contract_sha256'] == contract_sha256 and qualification['decision_sha256'] == scope['original_decision_sha256']
    assert qualification['continuation_id'] == scope['continuation_id']
    assert qualification['deployment_identity'] == scope['deployment_identity']
    assert qualification['files'] == {p.relative_to(work / 'qualification').as_posix(): native.sha(p)
                                      for p in (work / 'qualification').rglob('*') if p.is_file()}
    q = read(work / 'qualification/RESULT.json')
    assert q['status'] == 'FOUR_MODEL_NATIVE_PREFIX_PASS'
    assert q['counts'] == dict(query_entered=4, query_returned=4, served_action=4)
    return dict(completed=completed, commits=commits, costs=costs, terminal=terminal, scope=scope)
