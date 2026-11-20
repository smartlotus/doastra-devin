"""Root-only finite archive cache controls for historical006..008; default audit."""
import argparse
import json
import os
from scripts.maintenance.b1_archive_cache_policy import CachePolicy, offline_readback
from scripts.maintenance.b1_archive_cache_policy_extra import MultiInodePolicy, inode_groups
from scripts.maintenance.b1_cache_reuse import ROOT, BASE, CAMPAIGN
from scripts.maintenance.verified_hardlink_dedup import checked_path
from research.b1_remaining_kaggle_20261025.archive_retention import binding, read

REPORT = ROOT/'reports/single_conversation_workflow_20261026/cache_policy002'
DOWNLOAD = {6:'301a0a8f5cb54ee29fe6ca8482d1eac0',
            7:'8c16862c97d14d49b7b8932b55b44acf',
            8:'88b113e237324275b8d0dde198599d80'}


def paths_for(index):
    if type(index) is not int or index not in DOWNLOAD:
        raise ValueError('Only fixed historical generations006..008')
    base='.runtime/b1_remaining_kaggle_20261025/formal_batch001'
    successor=f'{base}/unit{index+1:03d}'
    return [f'{base}/unit{index:03d}/export/state.pt',
            successor+'/predecessor_packet/state.pt',
            successor+'/predecessor_operation/readback/state.pt',
            successor+f'/predecessor_operation/readback/download-{DOWNLOAD[index]}/state.pt']


def eligible(index, next_index):
    paths_for(index)
    return index+1 < next_index-1  # Preserve the existing conservative successor-owner gate.


def gate(plan, *, inventory_only=False):
    index=plan['index']
    if plan['paths']!=paths_for(index) or plan['member']!='result/state.pt':
        raise ValueError('Exact aliases/member changed')
    if not inventory_only and not eligible(index,read(CAMPAIGN/'controller.json')['next_index']):
        raise ValueError('Current predecessor or active successor alias owner')
    current=binding(index,require_archive=True)
    binding(index+1,require_archive=True)
    for key in ('archive','source_acceptance_sha256','unit_id'):
        if current[key]!=plan[key]:raise ValueError('Committed generation changed')
    if current['sha256']!=plan['archive_sha256'] or current['bytes']!=plan['archive_bytes']:
        raise ValueError('Archive identity changed')
    receipt=read(CAMPAIGN/f'unit{index:03d}/export/B1_PREDECESSOR_ACCEPTANCE.json')
    packet=read(CAMPAIGN/f'unit{index+1:03d}/predecessor_packet/PACKET.json')
    rb=read(CAMPAIGN/f'unit{index+1:03d}/predecessor_operation/READBACK.json')
    expected=dict(bytes=plan['bytes'],sha256=plan['sha256'])
    if (receipt['capsule_sha256']!=plan['sha256'] or receipt['capsule_bytes']!=plan['bytes']
            or packet['predecessor_unit']!=plan['unit_id'] or packet['files']['state.pt']!=expected
            or rb['packet_id']!=packet['packet_id'] or rb['files']['state.pt']!=expected
            or rb['status']!='PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED'):
        raise ValueError('Exact raw/cache receipt differs')


def audit(index):
    names=paths_for(index);current=binding(index,require_archive=True)
    receipt=read(CAMPAIGN/f'unit{index:03d}/export/B1_PREDECESSOR_ACCEPTANCE.json')
    plan=dict(index=index,unit_id=current['unit_id'],archive=current['archive'],
        archive_sha256=current['sha256'],archive_bytes=current['bytes'],
        source_acceptance_sha256=current['source_acceptance_sha256'],paths=names,
        member='result/state.pt',sha256=receipt['capsule_sha256'],bytes=receipt['capsule_bytes'])
    gate(plan,inventory_only=True)
    groups=inode_groups([checked_path(BASE,ROOT/name) for name in names],plan['sha256'])
    plan.update(original_inode_groups=groups,
        potential_reclaim_bytes=sum(g['identity']['bytes'] for g in groups),
        eligible_at_observation=eligible(index,read(CAMPAIGN/'controller.json')['next_index']),
        minimum_controller_next_index=index+3,
        raw_aliases_verified=True,canonical_eviction_performed=False)
    CachePolicy(ROOT,ROOT/plan['archive'],plan,ROOT,BASE/f'cache_policy002/mid{index:03d}',
                lambda:gate(plan)).verify_archive()
    return plan


def policy(index):
    paths_for(index)
    plan=read(REPORT/f'UNIT{index:03d}.json')
    if plan['index']!=index:raise ValueError('Recorded map index differs')
    gate(plan)
    return MultiInodePolicy(ROOT,ROOT/plan['archive'],plan,ROOT,
                           BASE/f'cache_policy002/mid{index:03d}',lambda:gate(plan))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit',required=True,type=int,choices=(6,7,8))
    parser.add_argument('command',nargs='?',default='audit',choices=('audit','record-map','evict','restore','ensure-materialized'))
    args=parser.parse_args(argv)
    if args.command in ('audit','record-map'):
        result=audit(args.unit)
        if args.command=='record-map':
            REPORT.mkdir(parents=True,exist_ok=True)
            with (REPORT/f'UNIT{args.unit:03d}.json').open('x',encoding='utf-8') as stream:
                json.dump(result,stream,indent=2);stream.flush();os.fsync(stream.fileno())
    else:
        p=policy(args.unit)
        # Original export/packet/readback consumer executes UNDER the policy lock.
        # Eviction only follows a successful consumer readback and repeats gates.
        result=offline_readback(p,CAMPAIGN/f'unit{args.unit:03d}/export/B1_PREDECESSOR_ACCEPTANCE.json',
            CAMPAIGN/f'unit{args.unit+1:03d}/prepared/BINDING.json',
            CAMPAIGN/f'unit{args.unit+1:03d}/predecessor_operation/READBACK.json',
            release_cache=args.command=='evict')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
