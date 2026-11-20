"""Offline historical state reconstruction. No eviction or campaign mutation CLI."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tarfile
from scripts.maintenance.verified_hardlink_dedup import ROOT, checked_path, verified, identity, sha, append
from scripts.maintenance.b1_cache_reuse import CAMPAIGN, BASE
from scripts.maintenance.b1_cache_reuse003 import prepare
from research.b1_remaining_kaggle_20261025.archive_retention import binding, read

REPORT=ROOT/'reports/single_conversation_workflow_20261026/cache_retention001'

def inventory(index):
    # Only the two explicitly examined historical output generations.
    next_index=read(CAMPAIGN/'controller.json')['next_index']
    if index not in (2,3) or index+1>=next_index-1:
        raise ValueError('Reference/current predecessor/active or unaudited generation excluded')
    bound=binding(index,require_archive=True)
    source,packet,aliases,expected=prepare(index+1)
    receipt=read(source.parent/'B1_PREDECESSOR_ACCEPTANCE.json')
    paths=[source,packet,*aliases]
    ids=[verified(checked_path(BASE,p),expected) for p in paths]
    key={(v['device'],v['inode']) for v in ids}
    complete=len(key)==1 and ids[0]['links']==len(paths)
    return dict(index=index,unit_id=bound['unit_id'],archive=bound['archive'],archive_sha256=bound['sha256'],
                archive_bytes=bound['bytes'],source_acceptance_sha256=bound['source_acceptance_sha256'],
                member='result/state.pt',sha256=expected,bytes=receipt['capsule_bytes'],
                paths=[p.relative_to(ROOT).as_posix() for p in paths],identities=ids,
                all_inode_names_accounted=complete,potential_reclaim_bytes=ids[0]['bytes'] if complete else 0,
                consumers=['historical export reader','predecessor packet validation','dataset readback reconciliation'],
                eviction_enabled=False)

def restore(root,archive,plan,destination,*,after_link=None):
    import msvcrt
    destination=Path(destination).absolute()
    checked_path(root,destination/'RESTORE.lock')
    destination.mkdir(parents=True,exist_ok=True)
    with (destination/'RESTORE.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:return _restore(root,archive,plan,destination,after_link=after_link)
        finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)

def _restore(root,archive,plan,destination,*,after_link=None):
    """Restore a group beneath an isolated destination; never overwrite public files.

    Exact intent owns the temporary member. A partial member is retained and refused
    on reentry; interruption after extraction/publication resumes without another copy.
    """
    root=Path(root).resolve();archive=checked_path(root,archive)
    destination=Path(destination).absolute()
    # Check directory ancestry using a not-yet-created regular-file sentinel.
    checked_path(root,destination/'INTENT.json')
    archive_id=verified(archive,plan['archive_sha256'])
    if archive_id['bytes']!=plan['archive_bytes']:raise ValueError('Archive length differs')
    targets=[]
    for relative in plan['paths']:
        rel=Path(relative)
        if rel.is_absolute() or '..' in rel.parts or ':' in relative:raise ValueError('Unsafe alias path')
        targets.append(checked_path(root,destination/rel))
    if not targets or len(set(targets))!=len(targets):raise ValueError('Empty/duplicate alias set')
    if plan['member']!='result/state.pt':raise ValueError('Unexpected archive member')
    destination.mkdir(parents=True,exist_ok=True)
    if destination.stat().st_dev!=archive_id['device']:raise ValueError('Cross-volume reconstruction forbidden')
    intent=checked_path(root,destination/'INTENT.json');temporary=checked_path(root,destination/'member.partial')
    journal=checked_path(root,destination/'RESTORE.jsonl')
    if intent.exists():
        if read(intent)!=plan:raise ValueError('Recovery generation differs')
    else:
        if temporary.exists() or any(p.exists() for p in targets):raise ValueError('Unowned existing output')
        with intent.open('x') as out:json.dump(plan,out,sort_keys=True);out.flush();os.fsync(out.fileno())
    existing=[p for p in targets if p.exists()]
    for p in existing:
        if verified(p,plan['sha256'])['bytes']!=plan['bytes']:raise ValueError('Alias length differs')
    if len({(p.stat().st_dev,p.stat().st_ino) for p in existing})>1:raise ValueError('Aliases are not one recovered inode')
    if existing:
        retained=existing[0]
    else:
        if not temporary.exists():
            if shutil.disk_usage(destination).free<plan['bytes']+16*1024**2:raise ValueError('Insufficient reconstruction space')
            with tarfile.open(archive,'r:') as tar:
                matches=[m for m in tar.getmembers() if m.name==plan['member']]
                if len(matches)!=1 or not matches[0].isfile() or matches[0].size!=plan['bytes']:
                    raise ValueError('Exact unique regular member required')
                append(journal,dict(event='extract_intent',archive_identity=archive_id,member=plan['member']))
                with tar.extractfile(matches[0]) as inp,temporary.open('xb') as out:
                    shutil.copyfileobj(inp,out,1024**2);out.flush();os.fsync(out.fileno())
        if verified(temporary,plan['sha256'])['bytes']!=plan['bytes']:raise ValueError('Partial member differs; retained for inspection')
        retained=temporary
    if identity(archive)!=archive_id:raise ValueError('Archive changed during reconstruction')
    for p in targets:
        checked_path(root,p)
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():os.link(retained,p)
        if not os.path.samefile(retained,p):raise ValueError('Alias publication collision')
        append(journal,dict(event='alias_verified',path=str(p),sha256=plan['sha256']))
        if after_link:after_link(p)
    for p in targets:verified(p,plan['sha256'])
    # Only the owned redundant temporary name is removed after all public links pass.
    if temporary.exists():
        if not os.path.samefile(retained,temporary):raise ValueError('Unexpected temporary inode')
        temporary.unlink()
    append(journal,dict(event='all_aliases_restored',paths=list(map(str,targets)),sha256=plan['sha256']))
    return dict(status='ISOLATED_ALL_ALIASES_RESTORED',paths=list(map(str,targets)),
                identity=identity(targets[0]),sha256=sha(targets[0]),archive_identity=archive_id)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restore-unit002-isolated',action='store_true');args=parser.parse_args()
    plans=[inventory(i) for i in (2,3)]
    if not args.restore_unit002_isolated:print(json.dumps(plans,indent=2));return
    REPORT.mkdir(parents=True,exist_ok=True)
    plan=plans[0]
    destination=BASE/'archive_cache_restore001/unit002'
    result=restore(ROOT,ROOT/plan['archive'],plan,destination)
    output=dict(plans=plans,actual_restore=result,canonical_mutation=False,eviction_implemented=False)
    with (REPORT/'RESULT.json').open('x') as out:json.dump(output,out,indent=2)
    print(json.dumps(result))

if __name__=='__main__':main()
