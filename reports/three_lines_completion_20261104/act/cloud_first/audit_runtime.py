"""Standalone CPU rehash of exact accepted cloud originals; no scientific calls."""
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import types


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def proof(path):
    with Path(path).open('rb') as stream:
        return dict(bytes=Path(path).stat().st_size, sha256=hashlib.file_digest(stream, 'sha256').hexdigest())


def run(config, mounts=Path('/kaggle/input')):
    result = {}
    trace_module = types.ModuleType('compact_trace')
    exec(compile(config['trace_source'], '<bound trace summary>', 'exec'), trace_module.__dict__)
    for revision, binding in config['records'].items():
        record = binding['record']
        raw_files = record['raw_files']
        native = types.ModuleType('bound_native_' + revision)
        exec(compile(binding['native_source'], '<frozen native validator>', 'exec'), native.__dict__)
        scope_names = [name for name in raw_files if name.count('/') == 1 and name.endswith('/FORMAL_SCOPE.json')]
        assert len(scope_names) == 1
        home_name = scope_names[0].split('/')[0]
        hits = [p for p in Path(mounts).rglob('FORMAL_SCOPE.json')
                if p.parent.name == home_name and proof(p) == record['scope']]
        assert len(hits) == 1, 'Exact original scope missing or ambiguous: ' + revision
        home = hits[0].parent
        root = home.parent.resolve()
        for name, expected in raw_files.items():
            relative = PurePosixPath(name)
            assert not relative.is_absolute() and '..' not in relative.parts and '\\' not in name
            member = root / name
            assert member.is_file() and not member.is_symlink() and member.resolve().is_relative_to(root)
            assert proof(member) == expected, name
        scope = native.read(home / 'FORMAL_SCOPE.json')
        worker = native.read(home / 'formal_work/WORKER_TERMINAL.json')
        terminal = native.read(home / 'NATIVE_TERMINAL.json')
        contract = native.read(home / 'formal_work/evaluation/CONTRACT.json')
        assert native.digest(contract) == config['contract_sha256'] == record['contract_sha256']
        assert scope['unknown'] == config['unknown'] == record['original_unknown_no_replay']
        assert scope['original_contract_sha256'] == config['contract_sha256']
        assert worker['denominator'] == scope['denominator'] == 384
        assert worker['confirmatory_statistics_allowed'] is scope['confirmatory_statistics_allowed'] is False
        assert worker['scope_sha256'] == native.digest(scope)
        assert worker['native_local_commits'] == record['native_commits']
        assert worker['inherited_native_commits'] == binding['inherited_native_commits']
        assert worker['status'] == record['original_worker_status'] and worker['error_type'] == record['original_error_type']
        assert terminal['archive'] == native.proof(home / 'FORMAL_TERMINAL.tar', 'TERMINAL', None)
        assert terminal['status'] == native.STATUS and terminal['provider_output_verified'] is False
        # Hash every tar member and compare its independently rehashed loose original.
        archive_members = set()
        with tarfile.open(home / 'FORMAL_TERMINAL.tar', 'r:') as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                assert member.isfile() and not path.is_absolute() and '..' not in path.parts
                assert '\\' not in member.name and member.name not in archive_members
                archive_members.add(member.name)
                mapped = ('formal_work/' + member.name[5:]) if member.name.startswith('work/') else member.name
                expected = raw_files[home_name + '/' + mapped]
                assert member.size == expected['bytes']
                with archive.extractfile(member) as stream:
                    assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected['sha256']
        costs = Counter()
        trace = []
        for unit, commit in zip(record['completed_units'], record['native_commits'], strict=True):
            episode = home / 'formal_work/evaluation/episodes' / native.digest(unit)
            assert native.validate_commit(episode, contract, unit) == commit
            row = native.read(episode / 'RESULT.json')
            model = contract['model_bindings'][row['model_id']]
            assert all(row['identity'].get(k) == model[k] for k in
                       ('model_id', 'dose', 'seed', 'step', 'checkpoint_sha256', 'normalization_sha256'))
            assert commit['row'] == dict(row, status=row['outcome'])
            metrics = trace_module.summarize_episode(row, native.read(episode / 'TRAJECTORY.json'))
            trace.append(metrics)
            for key, counter in (('controls', 'control_entered'), ('physics_steps', 'physics_reserved'),
                                 ('neural_queries', 'query_entered')):
                costs[key] += row['counters'][counter]
        assert dict(costs) == record['costs_new']
        counts = worker['summary']['counts']
        partition = record['formal_partition_after']
        assert counts['UNKNOWN_OPEN_NO_REPLAY'] == partition['unknown_no_replay'] == 2
        assert counts['NOT_RUN'] == partition['known_unexecuted']
        assert sum(counts[k] for k in ('SUCCESS', 'FAILURE', 'INVALID_INITIAL')) == partition['accepted']
        assert [row['id'] for row in trace] == record['completed_units']
        result[revision] = dict(identity=record['identity'], acceptance=binding['acceptance'],
            raw_files_digest=digest(raw_files), files_rehashed=len(raw_files),
            bytes_rehashed=sum(ref['bytes'] for ref in raw_files.values()),
            archive_members_rehashed=len(archive_members), worker_summary_counts=counts,
            native_commits_digest=digest(record['native_commits']), completed_units=record['completed_units'],
            costs_new=dict(costs), native_semantics_verified=True, trace_rows=trace,
            original_scope=record['scope'], original_terminal=record['native_terminal'])
    return dict(schema='ACT_MISSING_LOCAL_ORIGINALS_CLOUD_REHASH_V1', status='FULL_ORIGINAL_BYTE_REHASH_PASS',
                records=result, scientific_calls=0, drive_writes=0, automatic_replay=False)
