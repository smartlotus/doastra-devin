"""Explicit historical formal_batch001 cache controls; audit is read-only default."""
import argparse
import json
import os
import re
from scripts.maintenance.b1_cache_reuse import ROOT, BASE, CAMPAIGN
from scripts.maintenance.b1_archive_cache_policy import CachePolicy, offline_readback, canonical_policy
from scripts.maintenance.b1_archive_cache_policy_extra import MultiInodePolicy, inode_groups
from scripts.maintenance.verified_hardlink_dedup import checked_path, sha
from research.b1_remaining_kaggle_20261025.archive_retention import binding, read

REPORT = ROOT/'reports/single_conversation_workflow_20261026/cache_policy004'
PRESERVED = frozenset((0, 1, 10, 11, 21, 22, 32, 33, 43))


def check_index(index):
    if type(index) is not int or not 0 <= index < 44 or index in PRESERVED:
        raise ValueError('Capacity reference or model initial/final milestone is permanent')


def eligible(index, next_index):
    check_index(index)
    return type(next_index) is int and index+1 < next_index-1


def legacy(index):
    """Never create a second lock/intent for an already managed generation."""
    if index in (2, 3): return canonical_policy(index)
    if index in (4, 5):
        from scripts.maintenance.b1_archive_cache_policy_extra import policy
    elif index in (6, 7, 8):
        from scripts.maintenance.b1_archive_cache_policy_mid import policy
    elif index == 9:
        from scripts.maintenance.b1_archive_cache_policy_late import policy
    else: return None
    return policy(index)


def paths_for(index, saved=()):
    """Only the known export/packet/readback consumer layout, including retries.

    Partial download directories may retain any subset of the three known files.
    Each existing metadata file must match the original verified readback receipt.
    Saved names survive eviction; new/unknown aliases cannot silently join a plan.
    """
    check_index(index)
    unit = CAMPAIGN/f'unit{index:03d}'
    successor = CAMPAIGN/f'unit{index+1:03d}'
    rb = successor/'predecessor_operation/readback'
    proof = read(successor/'predecessor_operation/READBACK.json')
    allowed = {'state.pt', 'PACKET.json', 'B1_PREDECESSOR_ACCEPTANCE.json'}
    if set(proof['files']) != allowed:
        raise ValueError('Unknown readback consumer file set')
    names = [unit/'export/state.pt', successor/'predecessor_packet/state.pt', rb/'state.pt']
    # checked_path validates ancestors even when this sentinel does not exist.
    checked_path(BASE, rb/'state.pt')
    for item in sorted(rb.iterdir()):
        if item.is_dir():
            if not re.fullmatch(r'download-[0-9a-f]{32}', item.name):
                raise ValueError('Unknown readback directory')
            checked_path(BASE, item/'state.pt')
            contents = list(item.iterdir())
            target = item/'state.pt'
            relative = target.relative_to(ROOT).as_posix()
            if target.exists() or relative in saved: names.append(target)
        else: contents = [item]
        for child in contents:
            checked_path(BASE, child)
            if child.name not in allowed:
                raise ValueError('Unknown readback file')
            expected = proof['files'][child.name]
            if child.name != 'state.pt' and (child.stat().st_size != expected['bytes'] or sha(child) != expected['sha256']):
                raise ValueError('Readback metadata differs')
    return [p.relative_to(ROOT).as_posix() for p in names]


def gate(plan):
    index = plan['index']; check_index(index)
    if not eligible(index, read(CAMPAIGN/'controller.json')['next_index']):
        raise ValueError('Current predecessor or active successor alias owner')
    if plan['member'] != 'result/state.pt' or plan['paths'] != paths_for(index, plan['paths']):
        raise ValueError('Unknown or changed consumer aliases')
    current = binding(index, require_archive=True)
    binding(index+1, require_archive=True)
    for key in ('archive', 'source_acceptance_sha256', 'unit_id'):
        if current[key] != plan[key]: raise ValueError('Committed generation changed')
    if current['sha256'] != plan['archive_sha256'] or current['bytes'] != plan['archive_bytes']:
        raise ValueError('Archive identity changed')
    receipt = read(CAMPAIGN/f'unit{index:03d}/export/B1_PREDECESSOR_ACCEPTANCE.json')
    packet = read(CAMPAIGN/f'unit{index+1:03d}/predecessor_packet/PACKET.json')
    rb = read(CAMPAIGN/f'unit{index+1:03d}/predecessor_operation/READBACK.json')
    expected = dict(bytes=plan['bytes'], sha256=plan['sha256'])
    if (receipt['capsule_sha256'] != plan['sha256'] or receipt['capsule_bytes'] != plan['bytes']
            or packet['predecessor_unit'] != plan['unit_id'] or packet['files']['state.pt'] != expected
            or rb['packet_id'] != packet['packet_id'] or rb['files']['state.pt'] != expected
            or rb['status'] != 'PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED'):
        raise ValueError('Unconfirmed historical consumer identity')


def audit(index):
    check_index(index)
    if not eligible(index, read(CAMPAIGN/'controller.json')['next_index']):
        raise ValueError('Current predecessor or active successor alias owner')
    old = legacy(index)
    if old is not None:
        old.gate(); old.verify_archive()
        plan = old.plan
    else:
        saved = REPORT/f'UNIT{index:03d}.json'
        if saved.exists():
            plan = read(saved); gate(plan)
        else:
            current = binding(index, require_archive=True)
            receipt = read(CAMPAIGN/f'unit{index:03d}/export/B1_PREDECESSOR_ACCEPTANCE.json')
            plan = dict(index=index, unit_id=current['unit_id'], archive=current['archive'],
                archive_sha256=current['sha256'], archive_bytes=current['bytes'],
                source_acceptance_sha256=current['source_acceptance_sha256'],
                paths=paths_for(index), member='result/state.pt',
                sha256=receipt['capsule_sha256'], bytes=receipt['capsule_bytes'])
            gate(plan)
        CachePolicy(ROOT, ROOT/plan['archive'], plan, ROOT, BASE/f'cache_policy004/unit{index:03d}', lambda:gate(plan)).verify_archive()
    targets = [checked_path(BASE, ROOT/name) for name in plan['paths']]
    present = [p.exists() for p in targets]
    if any(present) and not all(present): raise ValueError('Partial raw cache: use original recovery journal')
    groups = inode_groups(targets, plan['sha256']) if all(present) else []
    return dict(plan=plan, current_inode_groups=groups,
        physical_reclaim_bytes=sum(g['identity']['bytes'] for g in groups),
        retained_archive_bytes=plan['archive_bytes'], raw_present=all(present),
        canonical_mutation=False, allocation_note='Distinct inode content bytes, not guaranteed free-space delta')


def record_map(index):
    result = audit(index)
    if index < 10: return result  # Existing plans/locks stay authoritative.
    path = REPORT/f'UNIT{index:03d}.json'
    if path.exists(): return result
    if not result['raw_present']: raise ValueError('Cannot create map from missing raw state')
    plan = dict(result['plan'], original_inode_groups=result['current_inode_groups'])
    REPORT.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, indent=2); stream.flush(); os.fsync(stream.fileno())
    return result


def policy(index):
    check_index(index)
    old = legacy(index)
    if old is not None: return old
    plan = read(REPORT/f'UNIT{index:03d}.json')
    if plan['index'] != index: raise ValueError('Map index differs')
    gate(plan)
    return MultiInodePolicy(ROOT, ROOT/plan['archive'], plan, ROOT,
                           BASE/f'cache_policy004/unit{index:03d}', lambda:gate(plan))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit', type=int, required=True)
    parser.add_argument('command', nargs='?', default='audit',
        choices=('audit', 'record-map', 'evict', 'restore', 'ensure-materialized'))
    args = parser.parse_args(argv)
    if args.command == 'audit': result = audit(args.unit)
    elif args.command == 'record-map': result = record_map(args.unit)
    else:
        p = policy(args.unit)
        result = offline_readback(p,
            CAMPAIGN/f'unit{args.unit:03d}/export/B1_PREDECESSOR_ACCEPTANCE.json',
            CAMPAIGN/f'unit{args.unit+1:03d}/prepared/BINDING.json',
            CAMPAIGN/f'unit{args.unit+1:03d}/predecessor_operation/READBACK.json',
            release_cache=args.command == 'evict')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
