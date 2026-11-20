"""Restore accepted provider originals after an evidence-volume loss."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import time

from common import (
    OUTPUTS, acceptance_chain, acceptance_path, lock, output, proof, put, read,
)
from collect import inventory_path, load_receiver, preserve_interrupted, validate_inventory
from controller import observed_snapshot


def restore(revision):
    import requests

    record = acceptance_chain(revision)[-1][1]
    root = output(revision).resolve()
    assert Path(record['source_output_root']).resolve().parent == root
    assert root.parent == OUTPUTS.resolve()
    root.mkdir(exist_ok=True)
    expected_files = record['raw_files']
    with lock(root / '.restoration.lock'):
        restored = root / 'RESTORED_COLLECTION.json'
        if restored.exists():
            receipt = read(restored)
            assert receipt['acceptance'] == proof(acceptance_path(revision))
            assert receipt['files'] == expected_files
            for name, expected in expected_files.items():
                assert proof(root / name) == expected, name
            return receipt

        receiver = load_receiver()
        attempts = root / 'restoration_receipts'
        attempts.mkdir(exist_ok=True)
        for attempt in range(3):
            try:
                snapshot = observed_snapshot(revision, refresh=inventory_path(revision).exists())
                assert snapshot and snapshot['provider_status'] == record['identity']['provider_status']
                inventory = read(inventory_path(revision))
                identity, entries = validate_inventory(revision, inventory, receiver)
                assert all(identity[key] == value for key, value in record['identity'].items())
                assert {e['name'] for e in entries} == set(expected_files)
                deadline = time.monotonic() + 1800
                with requests.Session() as session:
                    session.headers.update({'Accept-Encoding': 'identity', 'Connection': 'close'})
                    for entry in entries:
                        name = entry['name']
                        target = root / name
                        assert target.resolve().is_relative_to(root)
                        expected = expected_files[name]
                        if target.exists():
                            assert proof(target) == expected, f'Existing original differs: {name}'
                            continue
                        pending = target.with_name(target.name + '.part')
                        if pending.exists():
                            preserve_interrupted(pending, root, name, 'Interrupted immutable-source restoration')
                        with session.get(entry['url'], stream=True, timeout=(15, 90)) as response:
                            actual = receiver.receive(response, target, expected=expected, deadline=deadline)
                        assert actual == expected, f'Provider original differs from acceptance: {name}'
                        put(attempts / (hashlib.sha256(name.encode()).hexdigest() + '.json'),
                            dict(member=name, actual=actual, acceptance=proof(acceptance_path(revision))))
                break
            except (requests.RequestException, subprocess.TimeoutExpired):
                if attempt == 2:
                    raise
                time.sleep(10 * (attempt + 1))
        for name, expected in expected_files.items():
            assert proof(root / name) == expected, name
        receipt = dict(status='ACCEPTED_ORIGINALS_RESTORED_FROM_SAME_PROVIDER_VERSION',
                       identity={k: identity[k] for k in record['identity']},
                       source_binding=identity['source_binding'],
                       frozen_notebook=identity['frozen_notebook'],
                       acceptance=proof(acceptance_path(revision)),
                       historical_collection=record['collection'],
                       historical_collection_recovered=(root / 'ROOT_COLLECTION.json').exists(),
                       inventory=proof(inventory_path(revision)), files=expected_files,
                       observed_epoch=time.time(), provider_mutations=0, scientific_calls=0)
        put(restored, receipt)
        return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision', type=int, nargs='+')
    args = parser.parse_args()
    for revision in args.revision:
        result = restore(revision)
        print(f'ACT{revision:03} restored {len(result["files"])} accepted originals', flush=True)
