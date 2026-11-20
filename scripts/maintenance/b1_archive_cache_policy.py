"""Finite archive-backed cache transactions; default dry-run, isolated trial only."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
from scripts.maintenance.b1_archive_cache import inventory, restore
from scripts.maintenance.verified_hardlink_dedup import ROOT,checked_path,verified,identity,append
from scripts.maintenance.b1_archive_compression001 import exclusive_probe
from scripts.maintenance.b1_cache_reuse import BASE
from scripts.maintenance.b1_cache_reuse import CAMPAIGN
from research.b1_remaining_kaggle_20261025.archive_retention import binding,read

REPORT=ROOT/'reports/single_conversation_workflow_20261026/cache_policy001'

class CachePolicy:
    def __init__(self,root,archive,plan,target_base,private,gate):
        self.root=Path(root).resolve();self.plan=plan;self.gate=gate
        self.archive=checked_path(self.root,archive);self.private=Path(private).absolute()
        checked_path(self.root,self.private/'intent.json')
        self.targets=[]
        for name in plan['paths']:
            p=Path(name)
            if p.is_absolute() or '..' in p.parts or ':' in name:raise ValueError('Unsafe alias')
            self.targets.append(checked_path(self.root,Path(target_base)/p))
        if not self.targets or len(set(self.targets))!=len(self.targets):raise ValueError('Invalid alias group')
        self.backups=[self.private/f'original-{i}.pt' for i in range(len(self.targets))]
        for p in self.backups:checked_path(self.root,p)
        self.journal=self.private/'transaction.jsonl'

    @contextlib.contextmanager
    def locked(self):
        import msvcrt
        self.private.mkdir(parents=True,exist_ok=True)
        lockpath=checked_path(self.root,self.private/'transaction.lock')
        with lockpath.open('a+b') as lock:
            lock.seek(0)
            if not lock.read(1):lock.write(b'0');lock.flush()
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            try:yield
            finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)

    def verify_archive(self):
        before=verified(self.archive,self.plan['archive_sha256'])
        if before['bytes']!=self.plan['archive_bytes']:raise ValueError('Archive size differs')
        with tarfile.open(self.archive,'r:') as tar:
            members=[m for m in tar.getmembers() if m.name==self.plan['member']]
            if len(members)!=1 or not members[0].isfile() or members[0].size!=self.plan['bytes']:
                raise ValueError('Exact regular archive member differs')
            h=hashlib.sha256()
            with tar.extractfile(members[0]) as stream:
                for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
            if h.hexdigest()!=self.plan['sha256']:raise ValueError('Retained member hash differs')
        if identity(self.archive)!=before:raise ValueError('Archive changed')
        return before

    def intent(self):
        path=checked_path(self.root,self.private/'intent.json')
        value=dict(plan=self.plan,targets=list(map(str,self.targets)),archive=str(self.archive))
        if path.exists():
            if json.loads(path.read_text())!=value:raise ValueError('Persistent transaction identity differs')
        else:
            if any(p.exists() for p in self.backups):raise ValueError('Unowned backup')
            with path.open('x') as out:json.dump(value,out,sort_keys=True);out.flush();os.fsync(out.fileno())

    def _ensure(self):
        self.gate();self.verify_archive();self.intent()
        survivors=[p for p in [*self.targets,*self.backups] if p.exists()]
        if survivors:
            for p in survivors:
                if verified(checked_path(self.root,p),self.plan['sha256'])['bytes']!=self.plan['bytes']:
                    raise ValueError('Retained raw bytes differ')
            if len({(p.stat().st_dev,p.stat().st_ino) for p in survivors})!=1:raise ValueError('Competing raw inode')
            source=survivors[0]
        else:
            small=dict(self.plan,paths=['state.pt'])
            recovered=restore(self.root,self.archive,small,self.private/'extraction')
            source=Path(recovered['paths'][0])
        for target in self.targets:
            checked_path(self.root,target);target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():os.link(source,target)
            if not os.path.samefile(source,target):raise ValueError('Alias collision')
            verified(target,self.plan['sha256'])
        source=self.targets[0]
        for extra in [*self.backups,self.private/'extraction/state.pt']:
            if extra.exists():
                checked_path(self.root,extra)
                if not os.path.samefile(source,extra):raise ValueError('Unexpected recovery inode')
                extra.unlink()
        append(self.journal,dict(event='materialized',paths=list(map(str,self.targets))))
        return dict(status='MATERIALIZED',identity=identity(self.targets[0]))

    @contextlib.contextmanager
    def ensure_materialized(self):
        """Hold the same lock THROUGH the historical consumer, preventing eviction races."""
        with self.locked():
            value=self._ensure()
            yield value

    def evict(self,*,after_event=None):
        """One group only. Reentry with partial originals rolls back, never resumes deletion."""
        with self.locked():
            self.gate();archive_id=self.verify_archive();self.intent()
            if any(p.exists() for p in self.backups):
                result=self._ensure();return dict(status='INTERRUPTED_EVICTION_ROLLED_BACK',restored=result)
            if not any(p.exists() for p in self.targets):return dict(status='ALREADY_EVICTED',released_bytes=0)
            ids=[verified(p,self.plan['sha256']) for p in self.targets]
            if (len({(v['device'],v['inode']) for v in ids})!=1 or ids[0]['links']!=len(ids)
                    or ids[0]['device']!=archive_id['device']):raise ValueError('Unaccounted aliases or volume differs')
            for p in self.targets:exclusive_probe(p)
            self.gate()
            append(self.journal,dict(event='evict_intent',original=ids[0],targets=list(map(str,self.targets)),archive=archive_id))
            for target,backup in zip(self.targets,self.backups):
                checked_path(self.root,target);checked_path(self.root,backup)
                target.rename(backup)
                if after_event:after_event('rename')
            # Recheck source and every retained name before deleting any redundant raw bytes.
            self.gate();self.verify_archive()
            for p in self.backups:verified(p,self.plan['sha256']);exclusive_probe(p)
            append(self.journal,dict(event='all_originals_staged'))
            released=0
            for backup in self.backups:
                old=identity(backup)
                if old['links']==1:released=old['bytes']
                backup.unlink()
                if after_event:after_event('unlink')
            append(self.journal,dict(event='evicted',released_bytes=released))
            return dict(status='EVICTED_ARCHIVE_RETAINED',released_bytes=released)

def canonical_policy(index):
    """Finite root-integration API. Call only after all historical readers use its lock.

    Revalidation deliberately does not require evicted raw files. Complete committed
    receipt/release/archive identity remains the authority, not cached availability.
    """
    if index not in (2,3):raise ValueError('Only reviewed generations002/003 allowed')
    saved=read(ROOT/'reports/single_conversation_workflow_20261026/cache_retention001/RESULT.json')
    plan=next(p for p in saved['plans'] if p['index']==index)
    def gate():
        if index+1>=read(CAMPAIGN/'controller.json')['next_index']-1:
            raise ValueError('Current predecessor or active alias owner')
        current=binding(index,require_archive=True);binding(index+1,require_archive=True)
        for key in ('archive','archive_sha256','source_acceptance_sha256'):
            actual=current['sha256'] if key=='archive_sha256' else current[key]
            if actual!=plan[key]:raise ValueError('Committed generation changed')
        packet=read(CAMPAIGN/f'unit{index+1:03d}/predecessor_packet/PACKET.json')
        rb=read(CAMPAIGN/f'unit{index+1:03d}/predecessor_operation/READBACK.json')
        if (packet['predecessor_unit']!=plan['unit_id'] or packet['files']['state.pt']!=dict(bytes=plan['bytes'],sha256=plan['sha256'])
                or rb['packet_id']!=packet['packet_id'] or rb['files']['state.pt']!=packet['files']['state.pt']
                or rb['status']!='PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED'):
            raise ValueError('Historical consumer receipt changed')
    return CachePolicy(ROOT,ROOT/plan['archive'],plan,ROOT,BASE/f'cache_policy001/canonical{index:03d}',gate)

def offline_readback(policy,export_receipt,successor_prepared,readback_receipt,*,release_cache=False):
    """One historical unit; original host bind/packet checks, local readback only.

    This never calls provider reconcile, constructs a model, or deserializes state.
    Optional release runs only after all consumers pass and the reader lock exits.
    """
    from research.b1_remaining_kaggle_20261025.predecessor_input import bind
    from research.b1_remaining_kaggle_20261025.dataset_transport import validate
    with policy.ensure_materialized() as materialized:
        prepared=read(successor_prepared)
        exported=bind(export_receipt,policy.targets[0],prepared['unit'],prepared['runtime_revision_sha256'])
        if exported['source_acceptance_sha256']!=policy.plan['source_acceptance_sha256']:
            raise ValueError('Export receipt differs from committed cache generation')
        packet=validate(policy.targets[1].parent)
        readback=read(readback_receipt)
        if (readback['status']!='PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED'
                or readback['packet_id']!=packet['packet_id']
                or readback['files']['state.pt']!=packet['files']['state.pt']
                or packet['files']['state.pt']!=dict(bytes=policy.plan['bytes'],sha256=policy.plan['sha256'])):
            raise ValueError('Original local readback commitment differs')
        for path in policy.targets[2:]:
            if verified(path,policy.plan['sha256'])['bytes']!=policy.plan['bytes']:
                raise ValueError('Local readback alias differs')
        result=dict(status='OFFLINE_EXPORT_PACKET_LOCAL_READBACK_PASS',materialized=materialized,
                    exported=exported,packet_id=packet['packet_id'],readback_aliases=len(policy.targets)-2,
                    provider_calls=0,model_execution=False,remote_readback_revalidated=False)
    if release_cache:result['release']=policy.evict()
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--trial-isolated-unit002',action='store_true')
    mode.add_argument('--offline-isolated-unit002',action='store_true')
    parser.add_argument('--release-cache',action='store_true');args=parser.parse_args()
    if args.release_cache and not args.offline_isolated_unit002:parser.error('--release-cache requires offline isolated mode')
    plans=[inventory(i) for i in (2,3)]
    if not (args.trial_isolated_unit002 or args.offline_isolated_unit002):print(json.dumps(plans,indent=2));return
    REPORT.mkdir(parents=True,exist_ok=True)
    if args.trial_isolated_unit002 and (REPORT/'TRIAL.json').exists():raise ValueError('Completed trial exists')
    # Use the original isolated intent, including its historical identities, unchanged.
    destination=BASE/'archive_cache_restore001/unit002'
    plan=json.loads((destination/'INTENT.json').read_text())
    def gate():
        fresh=inventory(2)
        for key in ('sha256','archive_sha256','paths','source_acceptance_sha256'):
            if fresh[key]!=plan[key]:raise ValueError('Canonical source generation differs')
    policy=CachePolicy(ROOT,ROOT/plan['archive'],plan,destination,BASE/'cache_policy001/unit002',gate)
    if args.offline_isolated_unit002:
        result=offline_readback(policy,CAMPAIGN/'unit002/export/B1_PREDECESSOR_ACCEPTANCE.json',
                                CAMPAIGN/'unit003/prepared/BINDING.json',
                                CAMPAIGN/'unit003/predecessor_operation/READBACK.json',release_cache=args.release_cache)
        append(REPORT/'OFFLINE_READBACK.jsonl',result)
        print(json.dumps(result));return
    before=shutil.disk_usage(ROOT).free
    eviction=policy.evict();after=shutil.disk_usage(ROOT).free
    from research.b1_remaining_kaggle_20261025.dataset_transport import validate
    with policy.ensure_materialized() as restored:
        packet=policy.targets[1].parent;accepted=validate(packet)
    value=dict(eviction=eviction,restored=restored,consumer_packet_id=accepted['packet_id'],
               free_before=before,free_after_eviction=after,free_after_restore=shutil.disk_usage(ROOT).free,
               canonical_eviction=False,archive_retained=True)
    with (REPORT/'TRIAL.json').open('x') as out:json.dump(value,out,indent=2)
    print(json.dumps(value))

if __name__=='__main__':main()
