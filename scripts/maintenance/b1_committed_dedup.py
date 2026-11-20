"""Deduplicate two immutable B1 unit000/001 copies, never the active unit.

Run as: python -B -m scripts.maintenance.b1_committed_dedup [--execute]
Only canonical exported states are retained sources; archives are never removed.
"""
import argparse
import json
import os
from pathlib import Path
import shutil

from scripts.maintenance.verified_hardlink_dedup import (
    ROOT, checked_path, ntfs_check, now, sha, transaction, verified)

CAMPAIGN = ROOT / '.runtime/b1_remaining_kaggle_20261025/formal_batch001'
REPORT = ROOT / 'reports/single_conversation_workflow_20261026/B1_STORAGE_REUSE_001.json'
PINS = [
    dict(index=0, receipt='363017acc9893c1bc36435aa934713619a2e08c7984bd3f7a88308bbde1d26be',
         capsule='8c7315e409658faeee2be02c29f38c3b706dbe9ff7e3816b500337b03eb6c6fc',
         archive='unit000/download/files/RESULTS.tar',
         target='unit001/predecessor_packet/state.pt'),
    dict(index=1, receipt='90dc6b477c204f2d51a55317859afc4b5874d1f8dab52b1b3be14c5f2a3468d0',
         capsule='c60c697997dfaf345c4bae378961908712785420fa269b566d6b6589b9c69ef0',
         archive='unit001/recovery001/download/files/RESULTS.tar',
         target='unit001/recovery001/export/state.pt')]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def preflight(campaign, pins):
    controller = read(campaign / 'controller.json')
    if controller.get('schema') != 'b1.segment-controller.v1' or controller.get('next_index', 0) < 2:
        raise ValueError('Both exact units must already be committed; no active unit mutation')
    evidence = []
    for pin in pins:
        rows = [c for c in controller['committed_units'] if c['index'] == pin['index']]
        if len(rows) != 1 or rows[0]['receipt_sha256'] != pin['receipt']:
            raise ValueError('Exact controller commitment missing')
        commit = rows[0]
        source = checked_path(campaign, campaign / f"unit{pin['index']:03d}/export/state.pt")
        receipt_path = source.parent / 'B1_PREDECESSOR_ACCEPTANCE.json'
        receipt = read(receipt_path)
        if (digest(receipt) != pin['receipt'] or sha(receipt_path) != commit['receipt_file_sha256']
                or receipt.get('status') != 'KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION'
                or receipt.get('provider_artifact_verified') is not True
                or receipt.get('capsule_sha256') != pin['capsule']
                or receipt.get('capsule_sha256') != commit['capsule_sha256']
                or receipt.get('archive_sha256') != commit['archive_sha256']
                or receipt.get('runtime_revision_sha256') != controller['runtime_revision_sha256']):
            raise ValueError('Committed full-state acceptance differs')
        source_id = verified(source, pin['capsule'])
        archive = checked_path(campaign, campaign / pin['archive'])
        verified(archive, receipt['archive_sha256'])
        if source_id['bytes'] != receipt['capsule_bytes'] or archive.stat().st_size != receipt['archive_bytes']:
            raise ValueError('Accepted artifact byte counts differ')
        target = checked_path(campaign, campaign / pin['target'])
        backup = target.with_name(target.name + '.dedup-original-20261026')
        target_id = verified(target if target.exists() else checked_path(campaign, backup), pin['capsule'])
        if target_id['device'] != source_id['device']:
            raise ValueError('Different volumes')
        saving = 0 if target.exists() and os.path.samefile(source, target) else target_id['bytes']
        evidence.append(dict(source=str(source), target=str(target), sha256=pin['capsule'],
                             acceptance=str(receipt_path), receipt_sha256=pin['receipt'],
                             archive=str(archive), archive_sha256=receipt['archive_sha256'],
                             expected_reclaimed_bytes=saving))
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if os.name != 'nt':
        raise RuntimeError('Operational entry requires Windows NTFS')
    ntfs_check(ROOT)
    evidence = preflight(CAMPAIGN, PINS)
    if not args.execute:
        print(json.dumps(dict(status='EXACT_COMMITTED_COPIES_VERIFIED', candidates=evidence,
                              reclaimable_bytes=sum(x['expected_reclaimed_bytes'] for x in evidence)), indent=2))
        return
    import msvcrt
    journal = REPORT.with_suffix('.journal.jsonl')
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.with_suffix('.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b'0'); lock.flush()
        lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            before = shutil.disk_usage(ROOT).free
            operations = []
            for item in preflight(CAMPAIGN, PINS):
                operations.append(transaction(CAMPAIGN, Path(item['source']), Path(item['target']),
                                              item['sha256'], journal))
            postcheck = preflight(CAMPAIGN, PINS)
            if any(item['expected_reclaimed_bytes'] for item in postcheck):
                raise ValueError('Final hardlink check failed')
            after = shutil.disk_usage(ROOT).free
            result = dict(status='TWO_COMMITTED_DUPLICATES_REUSED_ALL_PATHS_PRESERVED', observed_utc=now(),
                          free_before_bytes=before, free_after_bytes=after,
                          observed_free_delta_bytes=after-before, operations=operations, evidence=evidence,
                          consumer_analysis={
                              'segment_collection.py': 'Creates only absent export/state.pt, validates existing bytes; committed units are not recollected by advancing controller.',
                              'predecessor_packet.py': 'Existing packet directory is rejected; source canonical export read/copied, never modified.',
                              'dataset_transport.py': 'Verified existing readback files are checked, not overwritten.',
                              'campaign.py': 'next_index >= 2 excludes unit000/001 as new execution destinations; canonical source exports remain untouched.'},
                          exclusions=['All unique RESULTS.tar archives', 'Already linked predecessor readback pair',
                                      'Active unit002 and later units', 'Canonical exported state paths as mutation targets'],
                          limitation='This reclaims about185MiB only, not the remaining campaign retention budget; hardlinks require immutable consumers.')
            path = REPORT if not REPORT.exists() else REPORT.with_suffix('.recheck.json')
            with path.open('x', encoding='utf-8') as stream:
                json.dump(result, stream, indent=2);stream.flush();os.fsync(stream.fileno())
            print(json.dumps(dict(report=str(path), reclaimed_observed=after-before, free_bytes=after)))
        finally:
            lock.seek(0);msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
