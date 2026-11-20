"""Recompute pose and spend from one source-bound ACT acceptance."""
import argparse
import hashlib
import json
from pathlib import Path

from common import acceptance_chain, acceptance_path, case, proof, put, read
from runtime.trace_summary import summarize_episode


def analyze(revision):
    acceptance_file = acceptance_path(revision)
    chain = acceptance_chain(revision)
    record = chain[-1][1]
    path = case(revision) / f'SCIENCE{revision:03}.json'
    if path.exists():
        result = read(path)
        assert result['acceptance'] == proof(acceptance_file)
        return result
    output = Path(record['collection']['path']).parent.resolve()
    source = Path(record['source_output_root']).resolve()
    assert source.parent == output
    expected_collection = {k: record['collection'][k] for k in ('bytes', 'sha256')}
    assert proof(output / 'ROOT_COLLECTION.json') == expected_collection
    if record.get('cloud_storage'):
        from accept_cloud import saved_receipts
        trace = saved_receipts(record)['ACT_TRACE_SUMMARY.json']
        assert trace['archive_sha256'] == record['cloud_storage']['archive']['sha256']
        results = trace['rows']
        assert [row['id'] for row in results] == record['completed_units']
    else:
        episodes = source / 'formal_work/evaluation/episodes'
        results = []
        for unit, commit in zip(record['completed_units'], record['native_commits'], strict=True):
            key = hashlib.sha256(json.dumps(unit, sort_keys=True, allow_nan=False).encode()).hexdigest()
            folder = episodes / key
            assert commit['unit'] == unit
            originals = [folder / name for name in ('RESULT.json', 'TRAJECTORY.json')]
            for original in originals:
                actual = proof(original)
                assert actual == record['raw_files'][original.relative_to(output).as_posix()]
                assert actual['sha256'] == commit['files'][original.name]
            result, trajectory = map(read, originals)
            assert result['id'] == unit and commit['row']['success'] == result['success']
            results.append(summarize_episode(result, trajectory))
    costs = record['costs_new']
    assert sum(r['controls'] for r in results) == costs['controls']
    assert sum(r['queries'] for r in results) == costs['neural_queries']
    assert costs['physics_steps'] == 50 * costs['controls']
    result = dict(status=f'ACT{revision:03}_ACCEPTED_TRACE_REHASH_PASS', acceptance=proof(acceptance_file),
                  new_results=results, new_success=sum(r['success'] for r in results),
                  partition=record['formal_partition_after'], costs_new=costs,
                  provider_mutations=0, scientific_calls=0)
    put(path, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision', type=int)
    print(json.dumps(analyze(parser.parse_args().revision), indent=2))
