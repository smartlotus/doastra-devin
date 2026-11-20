"""Source-only deployment overlay for scope 006 / analysis003; no network or model execution.

Derived from the frozen 2026-10-29 student_forward073/overlay.py by changing only the scope
path and hash, the plan path and hashes, and the frozen budget the scope must carry. The
073 original stays untouched because revision002/build001 artifacts record its bytes.
"""
import argparse
import hashlib
import json
import importlib.metadata
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import sys

ROOT=Path(__file__).resolve().parents[3]
SCOPE='reports/b2_kaggle_20261026/student_forward090/SCOPE_PREPARED_006.json'
SCOPE_SHA='a5097e89a9190fed83ce916a7e790bce10102b02af3326f9ce24388c070eb22a'
PLAN='reports/b2_kaggle_20261026/student_fit063/analysis003/REQUESTS.json'
PLAN_RAW_SHA='ecf6df865efb99f7d0852b8650f42570a6fd90b1557f0cc71a9b0e26b230bd1a'
PLAN_SHA='a26c5642eecd6b35501a34cf569d98d73f566035eab2d4204b63a15844e030ce'
EXPECTED_BUDGET=dict(max_queries=300,max_chunks=300,wall_seconds=900,retries=0,training=0,teacher=0,native=0,old_budget_changed=False)
LIMIT=2*1024**2

def require(ok,message):
    if not ok:raise ValueError(message)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def write(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False)
def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def relative(name):
    require(isinstance(name,str) and '\\' not in name and ':' not in name,'Nonportable path')
    p=PurePosixPath(name)
    require(bool(name) and not p.is_absolute() and all(x not in ('','..','.') for x in name.split('/')),'Unsafe relative path')
    return p.as_posix()
def inside(root,name):
    target=(Path(root)/relative(name)).resolve();target.relative_to(Path(root).resolve());return target

def validate_scope(scope_path):
    require(sha(scope_path)==SCOPE_SHA,'Original066 scope bytes required')
    s=read(scope_path)
    require(s['identity']['model_id']=='dose30_seed886101' and s['plan_sha256']==PLAN_SHA and s.get('plan_raw_sha256')==PLAN_RAW_SHA,'Wrong scientific identity')
    require(s['budget']==EXPECTED_BUDGET,'Budget changed')
    require(s['environment']['platform']=='linux' and s['environment']['device']=='cuda' and s['environment']['device_name']=='Tesla T4','Runtime changed')
    return s

def names_unique(names):
    cleaned=[relative(x) for x in names]
    require(len(cleaned)==len(set(cleaned)),'Duplicate deployment targets')
    return cleaned

def build(destination):
    destination=Path(destination).resolve()
    destination.relative_to(ROOT/'reports/b2_kaggle_20261026/student_forward092')
    require(not destination.exists(),'Fresh overlay directory required')
    s=validate_scope(ROOT/SCOPE);q=read(ROOT/PLAN)
    require(canonical(q)==PLAN_SHA,'Original003 plan changed')
    selected=dict(s['sources']);selected[SCOPE]=SCOPE_SHA
    small={};dependencies={}
    for name,expected in selected.items():
        source=inside(ROOT,name)
        require(source.is_file() and not source.is_symlink() and sha(source)==expected,'Source drift: '+name)
        record=dict(bytes=source.stat().st_size,sha256=expected)
        if source.stat().st_size>LIMIT:
            require(name.endswith('/model.safetensors'),'Unexpected large source')
            dependencies[name]=dict(kind='file',**record)
        else:small[name]=record
    for field in ('source_packet','trace_archive'):
        name=relative(q[field].replace('\\','/'))
        members={k:v for k,v in s['input_member_sha256'].items() if (k=='native/trace.npz')==(field=='trace_archive')}
        require(members,'Missing exact archive dependencies')
        dependencies[name]=dict(kind='tar_members',members=members,whole_archive_sha_not_claimed=True)
    names_unique(list(small)+list(dependencies))
    require(len(dependencies)==3,'Expected only model and two archive references')
    destination.mkdir(parents=True);payload=destination/'source';payload.mkdir()
    for name,row in small.items():
        p=inside(payload,name);p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:f.write(inside(ROOT,name).read_bytes())
        require(sha(p)==row['sha256'],'Source changed during copy')
    package=destination/'SOURCE_OVERLAY.tar'
    with tarfile.open(package,'x') as t:
        for name in sorted(small):t.add(inside(payload,name),arcname=name,recursive=False)
    m=dict(schema='student_forward073_source_overlay_v1',status='PREPARED_NOT_RESOURCE_AUTHORIZED_NOT_EXECUTED',
           scope_path=SCOPE,scope_sha256=SCOPE_SHA,plan_sha256=PLAN_SHA,small_sources=small,reuse_dependencies=dependencies,
           source_archive=dict(file='SOURCE_OVERLAY.tar',bytes=package.stat().st_size,sha256=sha(package)),
           original_environment=s['environment'],budget=s['budget'],
           source_only=True,automatic_launch=False,automatic_install=False,
           runtime_reuse='Existing host003 base/venv/bin/python AFTER original fixed-wheel restore; never run old cold.py for this overlay',
           requirement='All three reuse sources must already exist on the staging filesystem and support hard links; no cross-device copy fallback')
    write(destination/'OVERLAY.json',m)
    return m

def audit_dependency(source,record):
    source=Path(source)
    require(source.is_file() and not source.is_symlink(),'Missing or symlink dependency')
    if record['kind']=='file':
        require(source.stat().st_size==record['bytes'] and sha(source)==record['sha256'],'Wrong model bytes')
    else:
        require(record['kind']=='tar_members','Unsupported dependency kind')
        with tarfile.open(source) as t:
            by={}
            for m in t:
                if m.name in record['members']:
                    require(m.name not in by and m.isfile() and m.size<16*1024**2,'Duplicate/unsafe/oversized input member')
                    by[m.name]=m
            require(set(by)==set(record['members']),'Missing input member')
            for name,m in by.items():
                require(hashlib.sha256(t.extractfile(m).read()).hexdigest()==record['members'][name],'Input member drift: '+name)

def verify_bundle(bundle):
    bundle=Path(bundle);m=read(bundle/'OVERLAY.json')
    require(m['schema']=='student_forward073_source_overlay_v1' and m['scope_sha256']==SCOPE_SHA and m['plan_sha256']==PLAN_SHA,'Wrong overlay scope')
    names_unique(list(m['small_sources'])+list(m['reuse_dependencies']))
    archive=inside(bundle,m['source_archive']['file'])
    require(sha(archive)==m['source_archive']['sha256'] and archive.stat().st_size==m['source_archive']['bytes'],'Overlay archive drift')
    with tarfile.open(archive) as t:
        members=t.getmembers();names_unique([x.name for x in members])
        require(set(x.name for x in members)==set(m['small_sources']),'Overlay member set differs')
        for x in members:
            r=m['small_sources'][x.name]
            require(x.isfile() and x.size==r['bytes'] and x.size<=LIMIT and hashlib.sha256(t.extractfile(x).read()).hexdigest()==r['sha256'],'Overlay source mismatch')
        s=json.loads(t.extractfile(SCOPE).read())
        require(hashlib.sha256(t.extractfile(SCOPE).read()).hexdigest()==SCOPE_SHA,'Frozen scope mismatch')
        expected=dict(s['sources']);expected[SCOPE]=SCOPE_SHA
        actual={k:v['sha256'] for k,v in m['small_sources'].items()}
        actual.update({k:v['sha256'] for k,v in m['reuse_dependencies'].items() if v['kind']=='file'})
        require(actual==expected,'Overlay does not cover exact066 source closure')
        q=json.loads(t.extractfile(PLAN).read());require(canonical(q)==PLAN_SHA,'Wrong003 plan')
        archive_targets={q[k].replace('\\','/'): {n:h for n,h in s['input_member_sha256'].items() if (n=='native/trace.npz')==(k=='trace_archive')} for k in ('source_packet','trace_archive')}
        require({k:v['members'] for k,v in m['reuse_dependencies'].items() if v['kind']=='tar_members'}==archive_targets,'Archive dependency closure differs')
        require(m['budget']==s['budget'] and m['original_environment']==s['environment'],'Environment or budget drift')
    return m

def materialize(bundle,reuse,destination):
    m=verify_bundle(bundle);reuse=read(reuse);destination=Path(destination).resolve()
    require(set(reuse)==set(m['reuse_dependencies']),'Exactly three dependency mappings required')
    require(not destination.exists() and destination.parent.is_dir(),'Fresh staging root with existing parent required')
    require(not destination.is_relative_to(Path(bundle).resolve()) and not Path(bundle).resolve().is_relative_to(destination),'Staging overlaps source bundle')
    for name,record in m['reuse_dependencies'].items():
        source=Path(reuse[name]).resolve()
        require(not source.is_relative_to(destination) and not destination.is_relative_to(source),'Staging overlaps reuse source')
        audit_dependency(source,record)
        require(source.stat().st_dev==destination.parent.stat().st_dev,'Cross-device hardlink refused; no copy fallback')
    destination.mkdir()
    with tarfile.open(inside(bundle,m['source_archive']['file'])) as t:
        for member in t:
            target=inside(destination,member.name);target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as f:f.write(t.extractfile(member).read())
    for name,record in m['reuse_dependencies'].items():
        target=inside(destination,name);target.parent.mkdir(parents=True,exist_ok=True)
        os.link(Path(reuse[name]).resolve(),target)
        audit_dependency(target,record)
    # Root remains at parents[3] for unchanged066/063 modules. No source rewrite.
    validate_scope(destination/SCOPE)
    receipt=dict(status='STAGED_BYTES_ONLY_NO_MODEL_EXECUTION',scope_sha256=SCOPE_SHA,
                 overlay_manifest_sha256=sha(Path(bundle)/'OVERLAY.json'),reuse_map_canonical_sha256=canonical(reuse),
                 reuse_sources=reuse,worker=str(destination/'research/b2_kaggle_20261026/student_forward066/worker.py'),
                 command_template=['<verified-existing-linux-cuda-python>','-B','research/b2_kaggle_20261026/student_forward066/worker.py','--run',SCOPE,'--resource-receipt','<Root-issued-existing-receipt>','--output','<fresh-output-directory>'],
                 model_calls=0,provider_calls=0,installs=0)
    write(destination/'STAGING073.json',receipt);return receipt

def check_runtime(bundle):
    """Root-run independent runtime probe; imports torch but constructs no model."""
    m=verify_bundle(bundle);expected=m['original_environment']
    actual=dict(platform=sys.platform,python=list(sys.version_info[:2]),
                versions={k:importlib.metadata.version(k) for k in expected['versions']})
    require(all(actual[k]==expected[k] for k in ('platform','python','versions')),'Runtime package/platform mismatch; no fallback')
    import torch
    require(torch.cuda.is_available(),'CUDA unavailable')
    actual.update(cuda=torch.version.cuda,device_name=torch.cuda.get_device_name())
    require(actual['cuda']==expected['cuda'] and actual['device_name']==expected['device_name'],'Wrong CUDA/device')
    return dict(status='ACTUAL_RUNTIME_PROBE_ONLY_NO_MODEL',scope_sha256=SCOPE_SHA,actual=actual)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build');b.add_argument('--output',type=Path,required=True)
    v=sub.add_parser('verify');v.add_argument('--bundle',type=Path,required=True)
    e=sub.add_parser('check-runtime');e.add_argument('--bundle',type=Path,required=True);e.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('stage');a.add_argument('--bundle',type=Path,required=True);a.add_argument('--reuse-map',type=Path,required=True);a.add_argument('--destination',type=Path,required=True)
    args=p.parse_args()
    if args.command=='check-runtime':
        result=check_runtime(args.bundle);write(args.output,result)
    else:result=build(args.output) if args.command=='build' else verify_bundle(args.bundle) if args.command=='verify' else materialize(args.bundle,args.reuse_map,args.destination)
    print(json.dumps(dict(status=result['status'],model_calls=0,provider_calls=0)))

if __name__=='__main__':main()
