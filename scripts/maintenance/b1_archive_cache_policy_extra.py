"""Fixed generations004/005, including only their successor predecessor caches."""
import argparse
import json
import os
from pathlib import Path
from scripts.maintenance.b1_archive_cache_policy import CachePolicy,offline_readback
from scripts.maintenance.b1_cache_reuse import ROOT,BASE,CAMPAIGN,group_transaction
from scripts.maintenance.verified_hardlink_dedup import checked_path,verified,identity,transaction
from scripts.maintenance.b1_archive_compression001 import exclusive_probe
from research.b1_remaining_kaggle_20261025.archive_retention import binding,read

REPORT=ROOT/'reports/single_conversation_workflow_20261026/cache_policy001'
DOWNLOAD={4:'2d45fe9ea7a34ff8833482305729a090',5:'300e8536c0694489b21eede095c0fa00'}

def paths_for(index):
    if index not in DOWNLOAD:raise ValueError('Only generations004/005')
    prefix=f'.runtime/b1_remaining_kaggle_20261025/formal_batch001/unit{index+1:03d}'
    return [f'.runtime/b1_remaining_kaggle_20261025/formal_batch001/unit{index:03d}/export/state.pt',
            prefix+'/predecessor_packet/state.pt',prefix+'/predecessor_operation/readback/state.pt',
            prefix+f'/predecessor_operation/readback/download-{DOWNLOAD[index]}/state.pt']

def gate(plan):
    index=plan['index']
    if plan['paths']!=paths_for(index):raise ValueError('Exact aliases/exclusion boundary differs')
    if index+1>=read(CAMPAIGN/'controller.json')['next_index']-1:raise ValueError('Active/predecessor alias owner')
    b=binding(index,require_archive=True);binding(index+1,require_archive=True)
    for key in ('archive','source_acceptance_sha256'):
        if b[key]!=plan[key]:raise ValueError('Commit generation differs')
    if b['sha256']!=plan['archive_sha256'] or b['bytes']!=plan['archive_bytes']:raise ValueError('Archive differs')
    receipt=read(CAMPAIGN/f'unit{index:03d}/export/B1_PREDECESSOR_ACCEPTANCE.json')
    packet=read(CAMPAIGN/f'unit{index+1:03d}/predecessor_packet/PACKET.json')
    rb=read(CAMPAIGN/f'unit{index+1:03d}/predecessor_operation/READBACK.json')
    expected=dict(bytes=plan['bytes'],sha256=plan['sha256'])
    if (receipt['capsule_sha256']!=plan['sha256'] or receipt['capsule_bytes']!=plan['bytes']
            or packet['predecessor_unit']!=b['unit_id'] or packet['files']['state.pt']!=expected
            or rb['packet_id']!=packet['packet_id'] or rb['files']['state.pt']!=expected
            or rb['status']!='PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED'):
        raise ValueError('Raw/cache receipt differs')

def inode_groups(paths,expected):
    groups={}
    for n,p in enumerate(paths):
        value=verified(p,expected);key=(value['device'],value['inode'])
        groups.setdefault(key,dict(identity=value,indices=[]))['indices'].append(n)
    values=list(groups.values())
    if any(g['identity']['links']!=len(g['indices']) for g in values):raise ValueError('Unlisted physical aliases')
    return values

def audit(index):
    paths=paths_for(index);b=binding(index,require_archive=True)
    receipt=read(CAMPAIGN/f'unit{index:03d}/export/B1_PREDECESSOR_ACCEPTANCE.json')
    plan=dict(index=index,unit_id=b['unit_id'],archive=b['archive'],archive_sha256=b['sha256'],archive_bytes=b['bytes'],
              source_acceptance_sha256=b['source_acceptance_sha256'],paths=paths,member='result/state.pt',
              sha256=receipt['capsule_sha256'],bytes=receipt['capsule_bytes'])
    gate(plan)
    groups=inode_groups([checked_path(BASE,ROOT/p) for p in paths],plan['sha256'])
    plan.update(original_inode_groups=groups,potential_reclaim_bytes=sum(g['identity']['bytes'] for g in groups),
                retained_archive_growth_bytes=b['bytes'])
    # Full positive archive-member binding, without creating a policy directory.
    CachePolicy(ROOT,ROOT/plan['archive'],plan,ROOT,BASE/f'cache_policy001/extra{index:03d}',lambda:gate(plan)).verify_archive()
    return plan

class MultiInodePolicy(CachePolicy):
    def _ensure(self):
        # Existing immutable duplicate inodes are acceptable for read-only consumption.
        if all(p.exists() for p in self.targets) and not any(p.exists() for p in self.backups):
            self.gate();self.verify_archive();self.intent()
            groups=inode_groups(self.targets,self.plan['sha256'])
            return dict(status='EXISTING_ALL_ALIASES_VERIFIED',physical_inodes=len(groups))
        return super()._ensure()

    def evict(self,*,after_event=None):
        # Normalize exact old duplicate groups with the proven path-preserving journals.
        normalized_bytes=0
        with self.locked():
            self.gate();self.verify_archive();self.intent()
            if all(p.exists() for p in self.targets) and not any(p.exists() for p in self.backups):
                before_groups=inode_groups(self.targets,self.plan['sha256'])
                for p in self.targets:exclusive_probe(p)
                source=self.targets[0]
                for n,group in enumerate(self.plan['original_inode_groups']):
                    if 0 in group['indices']:continue
                    targets=[self.targets[i] for i in group['indices']]
                    journal=self.private/f'normalize-{n}.jsonl'
                    if len(targets)==1:transaction(self.root,source,targets[0],self.plan['sha256'],journal)
                    else:group_transaction(self.root,source,targets,self.plan['sha256'],journal)
                normalized_bytes=sum(g['identity']['bytes'] for g in before_groups)-self.plan['bytes']
            elif not any(p.exists() for p in self.backups) and any(p.exists() for p in self.targets):
                raise ValueError('Incomplete normalization: inspect retained normalization journals before retry')
        # Reacquires the same reader lock and repeats latest gates before eviction.
        result=super().evict(after_event=after_event)
        result['normalized_duplicate_bytes']=normalized_bytes
        result['total_released_raw_bytes']=normalized_bytes+result.get('released_bytes',0)
        return result

def policy(index,target_base=ROOT,plan=None):
    plan=plan or read(REPORT/f'EXTRA_UNIT{index:03d}.json')
    return MultiInodePolicy(ROOT,ROOT/plan['archive'],plan,target_base,BASE/f'cache_policy001/extra{index:03d}',lambda:gate(plan))

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit',type=int,choices=(4,5),required=True)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--record-map',action='store_true')
    modes.add_argument('--offline-readback',action='store_true')
    parser.add_argument('--release-cache',action='store_true')
    args=parser.parse_args(argv)
    if args.release_cache and not args.offline_readback:parser.error('release requires successful offline readback')
    if args.offline_readback:
        p=policy(args.unit)
        result=offline_readback(p,CAMPAIGN/f'unit{args.unit:03d}/export/B1_PREDECESSOR_ACCEPTANCE.json',
                CAMPAIGN/f'unit{args.unit+1:03d}/prepared/BINDING.json',
                CAMPAIGN/f'unit{args.unit+1:03d}/predecessor_operation/READBACK.json',release_cache=args.release_cache)
    else:
        result=audit(args.unit)
        if args.record_map:
            REPORT.mkdir(parents=True,exist_ok=True)
            with (REPORT/f'EXTRA_UNIT{args.unit:03d}.json').open('x') as out:
                json.dump(result,out,indent=2);out.flush();os.fsync(out.fileno())
    print(json.dumps(result))

if __name__=='__main__':main()
