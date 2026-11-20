"""Rehash the original ACT denominator, historical evidence, and native terminal chain."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tarfile

from common import ACT, CONTRACT, OLD025, ROOT, UNKNOWN, acceptance_chain, acceptance_path, eligible, proof, put, read


def checked(path, expected):
    assert proof(path) == {key: expected[key] for key in ('bytes', 'sha256')}, path
    return path


def result_member(path):
    with tarfile.open(path, 'r:') as archive:
        return json.load(archive.extractfile('RESULT.json'))


def cloud_rehashes(chain):
    missing = {revision: record for revision, record in chain
               if not record.get('cloud_storage') and not Path(record['source_output_root']).is_dir()}
    if not missing:
        return {}
    location = str(ACT / 'cloud_first')
    if location not in sys.path:
        sys.path.insert(0, location)
    from audit_cloud import verified_records

    verified = verified_records()
    selected = {}
    for revision, record in missing.items():
        item = verified[revision]
        assert item['revision'] == revision and item['identity'] == record['identity']
        assert item['acceptance'] == proof(acceptance_path(revision))
        digest = hashlib.sha256(json.dumps(record['raw_files'], sort_keys=True, allow_nan=False).encode()).hexdigest()
        assert item['raw_files_digest'] == digest
        assert item['file_count'] == len(record['raw_files'])
        assert item['byte_count'] == sum(member['bytes'] for member in record['raw_files'].values())
        selected[revision] = item
    return selected


def audit(last):
    chain = acceptance_chain(last)
    first_home = Path(chain[0][1]['source_output_root'])
    contract = read(first_home / 'formal_work/evaluation/CONTRACT.json')
    assert hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest() == CONTRACT
    ordered = [r['id'] for r in contract['units']]
    assert len(ordered) == len(set(ordered)) == contract['episode_denominator'] == 384
    historical = read(ACT / 'RAW48_ANALYSIS.json')
    inheritance = read(checked(ROOT / historical['inherited31_ref']['path'], historical['inherited31_ref']))
    assert inheritance['unknown'] == historical['unknown'] == UNKNOWN
    results = {}

    def add(unit, row):
        assert row['id'] == unit and unit in ordered and unit not in results and unit not in UNKNOWN
        assert row['outcome'] in ('SUCCESS', 'FAILURE', 'INVALID_INITIAL')
        assert row['success'] == (row['outcome'] == 'SUCCESS')
        results[unit] = row

    for entry in inheritance['inherited']:
        source = checked(ROOT / entry['original']['path'], entry['original'])
        if entry['kind'] == 'ORIGINAL_COMMIT':
            commit = read(source)
            row = commit['row']
            assert row == entry['row']
        else:
            row = result_member(source)
            assert row['success'] == entry['row']['success']
        add(entry['unit'], row)
    assert len(results) == 31
    assert eligible() == [unit for unit in ordered if unit not in results and unit not in UNKNOWN]

    legacy_path = OLD025 / 'FRONTIER.json'
    legacy = read(legacy_path)
    assert proof(legacy_path)['sha256'] == read(OLD025 / 'ROOT_ACCEPTANCE.json')['frontier_sha256']
    assert legacy['original_contract_sha256'] == CONTRACT
    for entry in legacy['committed']:
        ref = entry['result']['object']
        add(entry['unit'], result_member(checked(OLD025 / ref['path'], ref)))
    assert len(results) == 48
    assert {r['id']: r['success'] for r in historical['episodes']} == {u: r['success'] for u, r in results.items()}

    remote_originals = cloud_rehashes(chain)
    receipts, native_spend, restorations = [], Counter(), []
    for revision, record in chain:
        if revision in remote_originals:
            remote = remote_originals[revision]
            for commit in record['native_commits']:
                add(commit['unit'], commit['row'])
            worker = {'summary': {'counts': remote['worker_summary_counts']}}
            native_spend.update(record['costs_new'])
            receipts.append(dict(revision=revision, identity=record['identity'], acceptance=proof(acceptance_path(revision))))
            continue
        home = Path(record['source_output_root']).resolve()
        collection = Path(record['collection']['path']).resolve()
        assert collection.parent == home.parent
        if collection.exists():
            inventory = read(checked(collection, record['collection']))
            assert inventory['inventory_complete'] and inventory['output_file_count'] == len(record['raw_files'])
            assert all(inventory[k] == v for k, v in record['identity'].items())
        else:
            restoration = home.parent / 'RESTORED_COLLECTION.json'
            inventory = read(restoration)
            assert inventory['status'] == 'ACCEPTED_ORIGINALS_RESTORED_FROM_SAME_PROVIDER_VERSION'
            assert inventory['acceptance'] == proof(acceptance_path(revision))
            assert inventory['identity'] == record['identity']
            assert inventory['historical_collection'] == record['collection']
            assert inventory['source_binding'] == 'ALL_JSON_FIELDS_EQUAL_AFTER_SOURCE_ARRAY_JOIN'
            assert inventory['provider_mutations'] == inventory['scientific_calls'] == 0
            restorations.append(dict(revision=revision, receipt=proof(restoration),
                                     historical_collection=record['collection']))
        assert inventory['files'] == record['raw_files']
        if record.get('cloud_storage'):
            from accept_cloud import drive_metadata, saved_receipts, verify_drive_object
            stored = record['cloud_storage']
            archived = saved_receipts(record)['ACT_DRIVE_EXPORT.json']
            assert archived['uploaded'] == stored['archive'] == inventory['archive']
            verify_drive_object(stored['archive'], drive_metadata(stored['archive']['name']))
        else:
            for name, expected in inventory['files'].items():
                member = home.parent / name
                assert member.resolve().is_relative_to(home.parent)
                checked(member, expected)
        scope = read(checked(home / 'FORMAL_SCOPE.json', record['scope']))
        worker_path = home / 'formal_work/WORKER_TERMINAL.json'
        worker = read(checked(worker_path, record['raw_files'][worker_path.relative_to(home.parent).as_posix()]))
        assert scope['unknown'] == UNKNOWN and scope['original_contract_sha256'] == CONTRACT
        assert worker['native_local_commits'] == record['native_commits']
        assert worker['denominator'] == 384 and not worker['confirmatory_statistics_allowed']
        for commit in record['native_commits']:
            add(commit['unit'], commit['row'])
        native_spend.update(record['costs_new'])
        receipts.append(dict(revision=revision, identity=record['identity'], acceptance=proof(acceptance_path(revision))))

    unexecuted = [unit for unit in ordered if unit not in results and unit not in UNKNOWN]
    partition = dict(accepted=len(results), unknown_no_replay=len(UNKNOWN), known_unexecuted=len(unexecuted))
    assert partition == chain[-1][1]['formal_partition_after']
    counts = dict(Counter(r['outcome'] for r in results.values()))
    assert worker['summary']['counts'] == dict(
        SUCCESS=counts.get('SUCCESS', 0), FAILURE=counts.get('FAILURE', 0), INVALID_INITIAL=counts.get('INVALID_INITIAL', 0),
        NOT_RUN=len(unexecuted), UNKNOWN_OPEN_NO_REPLAY=len(UNKNOWN))
    return dict(status='ACT_EXECUTABLE_QUEUE_CLOSED_REHASH_VERIFIED' if not unexecuted else 'ACT_PREFIX_REHASH_VERIFIED',
                contract_sha256=CONTRACT, original_denominator=len(ordered), partition=partition,
                outcomes=counts, unknown_no_replay=UNKNOWN, known_unexecuted=unexecuted,
                last_accepted=last, terminal_receipts=receipts, restored_collections=restorations,
                cloud_rehashed_collections=list(remote_originals.values()),
                native_spend_since_029=dict(native_spend),
                confirmatory_statistics_allowed=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('last', type=int)
    parser.add_argument('--close', action='store_true')
    args = parser.parse_args()
    value = audit(args.last)
    if args.close:
        assert value['partition'] == dict(accepted=382, unknown_no_replay=2, known_unexecuted=0)
        put(ACT / 'ACT_EXECUTABLE_CLOSEOUT.json', value)
    print(json.dumps({k: value[k] for k in ('status', 'partition', 'outcomes', 'last_accepted')}), flush=True)
