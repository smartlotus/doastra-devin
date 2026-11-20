"""Authorized immutable unit001/003/004 caches only; never current predecessor."""
import argparse
import json
import os
import shutil
from scripts.maintenance.b1_cache_reuse import group_transaction, BASE, CAMPAIGN
from scripts.maintenance.verified_hardlink_dedup import ROOT, checked_path, verified, transaction, ntfs_check, now
from research.b1_remaining_kaggle_20261025.archive_retention import binding, read

REPORT=ROOT/'reports/single_conversation_workflow_20261026/B1_CACHE_REUSE_003.json'
SCOPE={1:('8c7315e409658faeee2be02c29f38c3b706dbe9ff7e3816b500337b03eb6c6fc','a139dd1b51f74638ab66216399e3cb1b'),
       3:('877e358fcd0cc84aa3642a3c8d719b2cdd45fdd5071e3386f4bfabce8dc772c4','7a51265d86794c76adb32e5a5ee76977'),
       4:('8623737b80aae33a4af765e5906aca468a702c2407c13785bc492d50920f893c','5029acf619d64dd3a5115f4153e63519')}

def old_boundary(index,next_index):
    if index not in SCOPE or index>=next_index-1:
        raise ValueError('Outside fixed old committed scope')

def prepare(index):
    old_boundary(index,read(CAMPAIGN/'controller.json')['next_index'])
    previous=binding(index-1,require_archive=True);binding(index,require_archive=True)
    unit=CAMPAIGN/f'unit{index:03d}'
    source=CAMPAIGN/f'unit{index-1:03d}/export/state.pt'
    expected,download=SCOPE[index]
    acceptance=read(source.parent/'B1_PREDECESSOR_ACCEPTANCE.json')
    packet=read(unit/'predecessor_packet/PACKET.json')
    rb=read(unit/'predecessor_operation/READBACK.json')
    if (acceptance['capsule_sha256']!=expected or packet['predecessor_unit']!=previous['unit_id']
        or packet['files']['state.pt']['sha256']!=expected
        or rb['status']!='PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED'
        or rb['packet_id']!=packet['packet_id'] or rb['files']['state.pt']!=packet['files']['state.pt']):
        raise ValueError('Receipt binding mismatch')
    aliases=[unit/'predecessor_operation/readback/state.pt',
             unit/f'predecessor_operation/readback/download-{download}/state.pt']
    packet_path=unit/'predecessor_packet/state.pt'
    for p in [source,packet_path,*aliases]:verified(checked_path(BASE,p),expected)
    return source,packet_path,aliases,expected

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');args=p.parse_args()
    ntfs_check(ROOT)
    prepared=[(i,prepare(i)) for i in SCOPE]
    inventory=[];seen=set();duplicate=0
    for index,(source,packet,aliases,expected) in prepared:
        for target in [packet,*aliases]:
            v=verified(target,expected);key=(v['device'],v['inode'])
            linked=os.path.samefile(source,target)
            inventory.append(dict(index=index,source=str(source),target=str(target),sha256=expected,identity=v,already_linked=linked))
            if not linked and key not in seen:duplicate+=v['bytes'];seen.add(key)
    if not args.execute:print(json.dumps(dict(duplicate_bytes=duplicate,inventory=inventory)));return
    if REPORT.exists():raise ValueError('Completed report exists; inspect it, do not replay')
    import msvcrt
    with REPORT.with_suffix('.lock').open('a+b') as lock:
        lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        before=shutil.disk_usage(ROOT).free;operations=[]
        for index,_ in prepared:
            source,packet,aliases,expected=prepare(index)
            operations.append(transaction(BASE,source,packet,expected,REPORT.with_suffix(f'.unit{index}.packet.jsonl')))
            operations.append(group_transaction(BASE,source,aliases,expected,REPORT.with_suffix(f'.unit{index}.group.jsonl')))
            for target in [packet,*aliases]:
                verified(target,expected)
                if not os.path.samefile(source,target):raise ValueError('Postcheck identity mismatch')
        after=shutil.disk_usage(ROOT).free
        result=dict(status='ALL_NINE_PATHS_HASH_AND_IDENTITY_VERIFIED',observed_utc=now(),inventory=inventory,
                    independent_duplicate_bytes=duplicate,free_before_bytes=before,free_after_bytes=after,
                    observed_free_delta_bytes=after-before,operations=operations,
                    excluded='unit005/unit006 and all other outputs; no unique bytes removed',
                    caveat='Free delta includes concurrent filesystem activity; aliases counted once per old inode.')
        with REPORT.open('x') as f:json.dump(result,f,indent=2);f.flush();os.fsync(f.fileno())
        print(json.dumps(dict(report=str(REPORT),duplicate_bytes=duplicate,free_bytes=after,free_delta=after-before)))

if __name__=='__main__':main()
