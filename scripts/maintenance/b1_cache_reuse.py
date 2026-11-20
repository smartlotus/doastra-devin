"""Exact old-unit002 predecessor caches and one verified restore copy only."""
import argparse
import json
import os
from pathlib import Path
import shutil

from scripts.maintenance.verified_hardlink_dedup import (
    ROOT, checked_path, verified, identity, append, transaction, ntfs_check, now)
from research.b1_remaining_kaggle_20261025.archive_retention import binding, read

BASE=ROOT/'.runtime/b1_remaining_kaggle_20261025'
CAMPAIGN=BASE/'formal_batch001'
REPORT=ROOT/'reports/single_conversation_workflow_20261026/B1_CACHE_REUSE_002.json'
STATE_SHA='c60c697997dfaf345c4bae378961908712785420fa269b566d6b6589b9c69ef0'
READBACK='unit002/predecessor_operation/readback'
ALIASES=[READBACK+'/state.pt',READBACK+'/download-487ff0e52ca6453285994186f637484b/state.pt']


def group_transaction(root,source,targets,expected,journal):
    """Replace all names of one audited inode; count release only at its last link.

    No original name is discarded until every replacement hash is verified.
    Interrupted cleanup can resume using remaining exact sibling backups.
    """
    source=checked_path(root,source);verified(source,expected)
    targets=[checked_path(root,p) for p in targets]
    backups=[checked_path(root,p.with_name(p.name+'.cache-reuse-original')) for p in targets]
    events=[json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    intents=[e for e in events if e.get('event')=='group_intent']
    if intents:
        intent=intents[0]
        if (intent['source']!=str(source) or intent['targets']!=list(map(str,targets))
                or intent['sha256']!=expected):raise ValueError('Journal scope mismatch')
        original=intent['original']
    else:
        if any(p.exists() for p in backups):raise ValueError('Unowned backup')
        if all(p.exists() and os.path.samefile(source,p) for p in targets):
            return dict(status='ALREADY_LINKED',released_bytes=0)
        ids=[verified(p,expected) for p in targets];original=ids[0]
        if (len(set((v['device'],v['inode']) for v in ids))!=1
                or original['links']!=len(targets) or original['device']!=identity(source)['device']):
            raise ValueError('Exact complete old inode alias group required')
        append(journal,dict(event='group_intent',source=str(source),targets=list(map(str,targets)),
                            sha256=expected,original=original))
    cleanup=False
    released=0
    try:
        for target,backup in zip(targets,backups):
            if backup.exists():
                value=verified(backup,expected)
                if value['inode']!=original['inode'] or value['device']!=original['device']:
                    raise ValueError('Retained backup identity differs')
            if target.exists() and os.path.samefile(source,target):continue
            if target.exists():
                value=verified(target,expected)
                if value['inode']!=original['inode']:raise ValueError('Public target changed')
                if backup.exists():raise ValueError('Occupied backup')
                target.rename(backup)
            elif not backup.exists():raise ValueError('Missing original and backup')
            os.link(source,target)
        for target in targets:
            verified(target,expected)
            if not os.path.samefile(source,target):raise ValueError('Replacement identity differs')
        append(journal,dict(event='all_links_verified',targets=list(map(str,targets))))
        cleanup=True
        for backup in backups:
            if backup.exists():
                old=verified(backup,expected)
                if old['links']==1:released+=old['bytes']
                checked_path(root,backup).unlink()
                append(journal,dict(event='exact_backup_removed',path=str(backup),prior_links=old['links']))
        append(journal,dict(event='group_committed',released_bytes=released))
        return dict(status='GROUP_LINKED',targets=list(map(str,targets)),original=original,released_bytes=released)
    except BaseException as error:
        if not cleanup:
            for target,backup in zip(targets,backups):
                if backup.exists():
                    if target.exists() and os.path.samefile(source,target):target.unlink()
                    if not target.exists():backup.rename(target)
        append(journal,dict(event='group_failed',error_type=type(error).__name__,cleanup_started=cleanup))
        raise


def preflight():
    state=read(CAMPAIGN/'controller.json')
    if state['next_index']<4:raise ValueError('unit002 is current/active boundary; wait')
    accepted=binding(1,require_archive=True);binding(2,require_archive=True)
    if accepted['sha256']!='f244d169422ef2479f220e29e9d7b5d5feb8bf260a2fc5dee3e44ad65ed2acd6':
        raise ValueError('Pinned accepted archive differs')
    source=CAMPAIGN/'unit001/export/state.pt';verified(checked_path(BASE,source),STATE_SHA)
    packet=read(CAMPAIGN/'unit002/predecessor_packet/PACKET.json')
    readback=read(CAMPAIGN/'unit002/predecessor_operation/READBACK.json')
    if (packet['predecessor_unit']!=accepted['unit_id'] or packet['files']['state.pt']['sha256']!=STATE_SHA
            or readback['status']!='PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED'
            or readback['packet_id']!=packet['packet_id'] or readback['files']['state.pt']!=packet['files']['state.pt']):
        raise ValueError('Committed old predecessor packet/readback differs')
    restored=BASE/'archive_restores/step1000_restore001'
    receipt=read(restored/'RESTORED.json')
    if receipt.get('status')!='ISOLATED_ARCHIVE_RESTORED_FULL_SHA_VERIFIED' or receipt['binding']!=accepted:
        raise ValueError('Restore receipt differs')
    return source,ROOT/accepted['archive'],restored/'RESULTS.tar',accepted


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');a=parser.parse_args()
    ntfs_check(ROOT);source,archive,restored,b=preflight()
    packet=CAMPAIGN/'unit002/predecessor_packet/state.pt';aliases=[CAMPAIGN/p for p in ALIASES]
    seen=set();reclaim=0
    for path,expected,retained in [(packet,STATE_SHA,source),*[(p,STATE_SHA,source) for p in aliases],(restored,b['sha256'],archive)]:
        info=verified(checked_path(BASE,path),expected)
        key=(info['device'],info['inode'])
        if key not in seen and not os.path.samefile(path,retained):reclaim+=info['bytes'];seen.add(key)
    if not a.execute:print(json.dumps(dict(unique_duplicate_bytes=reclaim)));return
    import msvcrt
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    with REPORT.with_suffix('.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            preflight();before=shutil.disk_usage(ROOT).free
            operations=[transaction(BASE,source,packet,STATE_SHA,REPORT.with_suffix('.journal.jsonl')),
                        group_transaction(BASE,source,aliases,STATE_SHA,REPORT.with_suffix('.group.jsonl')),
                        transaction(BASE,archive,restored,b['sha256'],REPORT.with_suffix('.journal.jsonl'))]
            preflight()
            for target in [packet,*aliases]:
                verified(target,STATE_SHA)
                if not os.path.samefile(source,target):raise ValueError('Final state identity differs')
            verified(restored,b['sha256'])
            if not os.path.samefile(archive,restored):raise ValueError('Final archive identity differs')
            after=shutil.disk_usage(ROOT).free
            result=dict(status='FOUR_PATHS_PRESERVED_THREE_OLD_INODES_RELEASED',observed_utc=now(),
                        free_before_bytes=before,free_after_bytes=after,observed_free_delta_bytes=after-before,
                        independent_duplicate_bytes=reclaim,operations=operations,
                        excluded='unit003,current predecessor; unit004 and all active/future units; unique results',
                        caveat='Free-space delta includes concurrent activity; two readback paths count as one old inode.')
            output=REPORT if not REPORT.exists() else REPORT.with_suffix('.recheck.json')
            with output.open('x',encoding='utf-8') as stream:
                json.dump(result,stream,indent=2);stream.flush();os.fsync(stream.fileno())
            print(json.dumps(dict(report=str(output),unique_duplicate_bytes=reclaim,free_bytes=after,observed_freed=after-before)))
        finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':main()
