"""Explicit cloud-only bounded materialization for scope 005; never installs or launches.

Same body as the frozen student_forward073/cloud_materialize.py; it resolves `overlay` from
this directory, so the 091 constants in the sibling overlay.py are what it enforces.
`prepare` is retained for provenance only: under the 091 constants it refuses to verify any
older bundle, and the cloud entry point used by execute091 is `materialize-cloud`.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile
import overlay as o

PACKET_LOCAL=o.ROOT/'.runtime/b1_remaining_kaggle_20261025/paired_evaluation001/kaggle_input_dataset_bin001/INPUT_PACKET.tar.bin'
TRACE_LOCAL=o.ROOT/'.runtime/b1_remaining_20261024/integration003/package/evidence/predecessor/STUDENT_RESULT.tar'
MODEL_MEMBER='models/dose30_seed886101/model.safetensors'
PACKET_DATASET='lotus30/b1-paired-inputs-20261027-g002-bin'
TRACE_DATASET='lotus30/b1-historical886101-input008'
FLOOR=1024**3

def catalog(archive,required):
    """Read only selected members, verify exact payload SHA, retain their sizes."""
    result={}
    with tarfile.open(archive) as t:
        for member in t:
            if member.name not in required:continue
            o.require(member.name not in result and member.isfile(),'Duplicate or nonregular dependency')
            o.relative(member.name)
            with t.extractfile(member) as f:got=hashlib.file_digest(f,'sha256').hexdigest()
            o.require(got==required[member.name],'Member identity differs: '+member.name)
            result[member.name]=dict(bytes=member.size,sha256=got)
    o.require(set(result)==set(required),'Missing selected dependency')
    return result

def compact_size(rows):
    payload=0
    for name,row in rows.items():
        info=tarfile.TarInfo(name);info.size=row['bytes']
        o.require(len(info.tobuf(format=tarfile.USTAR_FORMAT))==512,'Path not representable in USTAR')
        payload+=512+math.ceil(row['bytes']/512)*512
    return math.ceil((payload+1024)/10240)*10240

def prepare(output):
    output=Path(output).resolve();output.relative_to(o.ROOT/'reports/b2_kaggle_20261026/student_forward073')
    o.require(not output.exists(),'New revision directory required')
    old=o.ROOT/'reports/b2_kaggle_20261026/student_forward073/build001';m=o.verify_bundle(old)
    model_name=next(k for k,v in m['reuse_dependencies'].items() if v['kind']=='file')
    archives=[(k,v) for k,v in m['reuse_dependencies'].items() if v['kind']=='tar_members']
    packet_name,packet=next((k,v) for k,v in archives if 'INPUT_PACKET' in k)
    trace_name,trace=next((k,v) for k,v in archives if 'STUDENT_RESULT' in k)
    pr=catalog(PACKET_LOCAL,{**packet['members'],MODEL_MEMBER:m['reuse_dependencies'][model_name]['sha256']})
    model=pr.pop(MODEL_MEMBER);tr=catalog(TRACE_LOCAL,trace['members'])
    small=sum(r['bytes'] for r in m['small_sources'].values())
    plan=dict(schema='student_forward073_cloud_materialization_v2',scope_sha256=o.SCOPE_SHA,
              overlay_manifest_sha256=o.sha(old/'OVERLAY.json'),model_target=model_name,model_member=MODEL_MEMBER,model=model,
              packet_target=packet_name,trace_target=trace_name,packet_members=pr,trace_members=tr,
              source_overlay_bytes=small,
              copy_bytes=dict(symlink=small+model['bytes'],compact=small+model['bytes']+compact_size(pr)+compact_size(tr)),
              compact_archive_bytes=dict(packet=compact_size(pr),trace=compact_size(tr)),
              consumed_payload_bytes=sum(r['bytes'] for r in pr.values())+sum(r['bytes'] for r in tr.values()),
              min_free_after_bytes=FLOOR,receipt_and_filesystem_overhead_reserve=1024**2,
              packet_dataset=PACKET_DATASET,packet_dataset_version=1,packet_dataset_version_status='ROOT077_METADATA_PINNED_BYTES_STILL_REQUIRE_VALIDATION',
              packet_filename='INPUT_PACKET.tar.bin',trace_dataset=TRACE_DATASET,trace_dataset_version=1,trace_filename='historical_evidence.bin',
              live_remote_verified=False,model_execution=False,
              sources={str(p.relative_to(o.ROOT)).replace('\\','/'):o.sha(p) for p in [Path(__file__),Path(o.__file__),old/'OVERLAY.json']})
    output.mkdir(parents=True)
    shutil.copyfile(old/'SOURCE_OVERLAY.tar',output/'SOURCE_OVERLAY.tar')
    shutil.copyfile(old/'OVERLAY.json',output/'OVERLAY.json')
    o.write(output/'MATERIALIZATION.json',plan)
    o.write(output/'MOUNTS_TEMPLATE.json',dict(packet_dataset=PACKET_DATASET,packet_dataset_version=1,
             packet_path='/kaggle/input/datasets/'+PACKET_DATASET+'/INPUT_PACKET.tar.bin',
             trace_dataset=TRACE_DATASET,trace_dataset_version=1,
             trace_path='/kaggle/input/datasets/'+TRACE_DATASET+'/historical_evidence.bin',
             root_live_dataset_version_confirmed=False))
    return plan

def bounded_copy(source,target,size,expected_sha,budget):
    o.require(size>=0 and budget['written']+size<=budget['cap'],'Explicit copy byte cap exceeded')
    digest=hashlib.sha256();count=0
    with Path(target).open('xb') as out:
        while block:=source.read(min(1024**2,size-count+1)):
            count+=len(block)
            o.require(count<=size,'Member longer than declared size')
            o.require(shutil.disk_usage(Path(target).parent).free-len(block)>=budget['floor'],'Disk floor reached')
            out.write(block);digest.update(block);budget['written']+=len(block)
    o.require(count==size and digest.hexdigest()==expected_sha,'Copied member identity differs')

def validate_plan(bundle):
    bundle=Path(bundle);m=o.verify_bundle(bundle);p=o.read(bundle/'MATERIALIZATION.json')
    o.require(p['scope_sha256']==o.SCOPE_SHA and p['overlay_manifest_sha256']==o.sha(bundle/'OVERLAY.json'),'Wrong cloud-plan scope')
    model=m['reuse_dependencies'][p['model_target']]
    o.require(p['model']==dict(bytes=model['bytes'],sha256=model['sha256']) and p['model_member']==MODEL_MEMBER,'Wrong model identity')
    for field,target in [('packet_members','packet_target'),('trace_members','trace_target')]:
        o.require({n:r['sha256'] for n,r in p[field].items()}==m['reuse_dependencies'][p[target]]['members'],'Wrong archive member identities')
    small=sum(r['bytes'] for r in m['small_sources'].values())
    exact=dict(symlink=small+model['bytes'],compact=small+model['bytes']+compact_size(p['packet_members'])+compact_size(p['trace_members']))
    o.require(p['copy_bytes']==exact and p['min_free_after_bytes']==FLOOR,'Cost/floor changed')
    return m,p

def cloud_guard(destination,mounts):
    o.require(sys.platform=='linux','Cloud materialization is forbidden on local Windows')
    destination=Path(destination).resolve();destination.relative_to('/kaggle/working')
    o.require(destination!=Path('/kaggle/working') and not destination.exists(),'Fresh scoped cloud directory required')
    for key in ('packet_path','trace_path'):
        source=Path(mounts[key]).resolve();source.relative_to('/kaggle/input')
        o.require(source.is_file(),'Mounted source absent')
    o.require(mounts['packet_dataset']==PACKET_DATASET and type(mounts['packet_dataset_version']) is int and mounts['packet_dataset_version']==1
              and mounts['trace_dataset']==TRACE_DATASET and mounts['trace_dataset_version']==1
              and mounts['root_live_dataset_version_confirmed'] is True,'Root must pin actual live dataset versions')
    return destination

def materialize(bundle,mounts_file,destination,mode,cap):
    m,p=validate_plan(bundle);mounts=o.read(mounts_file);destination=cloud_guard(destination,mounts)
    o.require(mode=='symlink','Explicit archive mode required')
    o.require(type(cap) is int and cap>=p['copy_bytes'][mode] and cap<=p['copy_bytes'][mode]+1024**2,'Copy cap must match computed cost plus <=1MiB')
    destination.parent.mkdir(parents=True,exist_ok=True)
    o.require(shutil.disk_usage(destination.parent).free>=cap+FLOOR+1024**2,'Insufficient cloud disk space')
    # Validate all inputs before writing anything. No whole-packet copy.
    got=catalog(mounts['packet_path'],{**{k:v['sha256'] for k,v in p['packet_members'].items()},MODEL_MEMBER:p['model']['sha256']})
    o.require(got.pop(MODEL_MEMBER)==p['model'] and got==p['packet_members'],'Measured packet sizes changed')
    o.require(catalog(mounts['trace_path'],{k:v['sha256'] for k,v in p['trace_members'].items()})==p['trace_members'],'Measured trace sizes changed')
    destination.mkdir();budget=dict(written=0,cap=cap,floor=FLOOR)
    with tarfile.open(Path(bundle)/'SOURCE_OVERLAY.tar') as t:
        for member in t:
            target=o.inside(destination,member.name);target.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(member) as f:bounded_copy(f,target,member.size,m['small_sources'][member.name]['sha256'],budget)
    model_target=o.inside(destination,p['model_target']);model_target.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(mounts['packet_path']) as t,t.extractfile(MODEL_MEMBER) as f:
        bounded_copy(f,model_target,p['model']['bytes'],p['model']['sha256'],budget)
    for targetkey,sourcekey,rowskey in [('packet_target','packet_path','packet_members'),('trace_target','trace_path','trace_members')]:
        target=o.inside(destination,p[targetkey]);target.parent.mkdir(parents=True,exist_ok=True)
        os.symlink(str(Path(mounts[sourcekey]).resolve()),target)
        o.require(catalog(target,{k:v['sha256'] for k,v in p[rowskey].items()})==p[rowskey],'Final archive view differs')
    o.validate_scope(destination/o.SCOPE)
    receipt=dict(status='CLOUD_MATERIALIZED_NO_RUNTIME_OR_MODEL_EXECUTION',archive_mode=mode,copied_payload_bytes=budget['written'],
                 scope_sha256=o.SCOPE_SHA,materialization_plan_sha256=o.sha(Path(bundle)/'MATERIALIZATION.json'),
                 root_mount_claim=mounts,root_mount_claim_sha256=o.sha(mounts_file),source_dataset_versions_are_root_claim_not_provider_attestation=True,
                 mount_lifetime_dependency=True,archives_read_only_no_write_through=True,model_calls=0,installs=0,provider_calls=0,automatic_launch=False)
    o.write(destination/'MATERIALIZED073_V2.json',receipt);return receipt

def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--output',type=Path,required=True)
    v=sub.add_parser('verify');v.add_argument('--bundle',type=Path,required=True)
    c=sub.add_parser('materialize-cloud');c.add_argument('--bundle',type=Path,required=True);c.add_argument('--mounts',type=Path,required=True);c.add_argument('--destination',type=Path,required=True);c.add_argument('--archive-mode',choices=['symlink'],required=True);c.add_argument('--max-copy-bytes',type=int,required=True)
    args=parser.parse_args()
    result=prepare(args.output) if args.command=='prepare' else validate_plan(args.bundle)[1] if args.command=='verify' else materialize(args.bundle,args.mounts,args.destination,args.archive_mode,args.max_copy_bytes)
    print(json.dumps(result.get('copy_bytes',dict(status=result['status'])) if 'copy_bytes' not in result else result['copy_bytes']))

if __name__=='__main__':main()
