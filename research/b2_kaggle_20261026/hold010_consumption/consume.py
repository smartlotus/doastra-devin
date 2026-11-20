"""Small local handoff: exact Ops psutil object -> frozen hold009 notebook.

No download, credentials, provider actions, archive copies or scientific calls.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=HERE.parent/'hold009_binding'
REPORT=ROOT/'reports/b2_kaggle_20261026/hold010_consumption'
RECOVERY=ROOT/'.runtime/b2_kaggle_20261026/psutil_recovery002'
PSUTIL=dict(bytes=163840,sha256='ebc44f35ac2d8fe05df6cd0aa5d035fb8993a435e0d1632109626f447aec0932')
NATIVE=dict(bytes=34088960,sha256='6cf319965ab52bbeb48c49dd918c0f3e9496070478405921738956ec85057378')
NATIVE_PATH=ROOT/'.runtime/mx_kaggle_20261025/native001/native.tar'
MANIFEST_SHA='433510b1726d9008850ecfbe57452132f43454894090df9e91c3181d7e71ba25'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def save(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False)
def verify(p,expected):
    p=Path(p);before=p.stat()
    if before.st_size!=expected['bytes'] or sha(p)!=expected['sha256']:raise ValueError('ORIGINAL_FULL_SHA_REQUIRED')
    after=p.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('SOURCE_STILL_CHANGING')
    return dict(expected,path=str(p.resolve()))

def inspect_psutil(path):
    result=verify(path,PSUTIL)
    # Entire package is only160KiB; do not extract or install anything.
    with tarfile.open(path,'r:') as t:
        members={}
        for m in t:
            rel=PurePosixPath(m.name)
            if rel.is_absolute() or '..' in rel.parts or '\\' in m.name or m.name in members or not m.isfile():
                raise ValueError('UNSAFE_PSUTIL_MEMBER')
            if m.size>8*1024**2:raise ValueError('PSUTIL_MEMBER_CAP')
            members[m.name]=m
        if 'LOCK.json' not in members:raise ValueError('ORIGINAL_PSUTIL_LOCK_MISSING')
        lock=json.load(t.extractfile(members['LOCK.json']))
        if lock['package']!='psutil' or lock['version']!='7.2.2' or lock['file'] not in members:
            raise ValueError('ORIGINAL_PSUTIL_LOCK_IDENTITY')
        wheel=t.extractfile(members[lock['file']]).read()
        if len(wheel)!=lock['bytes'] or hashlib.sha256(wheel).hexdigest()!=lock['sha256']:
            raise ValueError('ORIGINAL_PSUTIL_INNER_HASH')
    return dict(result,inner_lock=lock,members=list(members),status='LOCAL_ORIGINAL_VERIFIED_NOT_CLOUD_CONSUMED')

def locate(directory):
    directory=Path(directory)
    if not directory.is_dir():return None
    candidates=[p for p in directory.iterdir() if p.is_file() and p.stat().st_size==PSUTIL['bytes']
                and not p.name.lower().endswith(('.partial','.part','.tmp'))]
    matches=[p for p in candidates if sha(p)==PSUTIL['sha256']]
    if len(matches)>1:raise ValueError('EXPLICIT_PSUTIL_PATH_REQUIRED_MULTIPLE_MATCHES')
    return matches[0] if matches else None

def load_frozen_builder():
    m=ROOT/'reports/b2_kaggle_20261026/hold009_binding/MANIFEST.json'
    if sha(m)!=MANIFEST_SHA:raise ValueError('FROZEN_009_MANIFEST_CHANGED')
    for row in read(m)['files']:
        if row['path'].startswith('research/'):
            verify(ROOT/row['path'],row)
    sys.path.insert(0,str(OLD))
    spec=importlib.util.spec_from_file_location('hold010_frozen009_build',OLD/'build.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def configuration(intent,mounts,assets):
    """No private input opened. Root supplies actual mount/namespace references."""
    missing=[]
    for name in ('nonce','ref','namespace_parent_id'):
        if not intent.get(name):missing.append('intent.'+name)
    config=intent.get('launch_config',{})
    paths={k:config.get(k) for k in ('python_root','native_environment','psutil_supplement','source_packet')}
    libraries=config.get('libraries',{})
    if set(libraries)!=set(assets['libraries']):missing.append('exact_original_library_set')
    paths.update({'library:'+k:v for k,v in libraries.items()})
    paths.update({'mounts.'+k:mounts.get(k) for k in ('bundle','intent','old_bundle','transport','bootstrap')})
    for k,v in paths.items():
        if not isinstance(v,str) or not PurePosixPath(v).is_relative_to('/kaggle/input') or '..' in PurePosixPath(v).parts:
            missing.append(k)
    if not re.fullmatch('[0-9a-f]{64}',str(mounts.get('bootstrap_sha256'))):missing.append('mounts.bootstrap_sha256')
    return missing

def prepare(destination,*,psutil=None,recovery=RECOVERY,intent_path=None,mounts_path=None):
    destination=Path(destination).resolve();destination.relative_to(REPORT.resolve())
    destination.mkdir(parents=True,exist_ok=False)
    builder=load_frozen_builder()
    original=psutil or locate(recovery)
    if original is None:
        result=dict(status='WAIT_OPS_ORIGINAL_PSUTIL',consumed=False,recovery_directory=str(recovery),expected=PSUTIL,
            stable_id='1hm3tt5KPttHoa-iC5S493UAQ-T8z9mkw',download_attempts=0)
        save(destination/'RESULT.json',result);return result
    psutil_receipt=inspect_psutil(original)
    native=verify(NATIVE_PATH,NATIVE)
    assets=read(HERE.parent/'hold008_launch/ASSETS.json')
    packet=verify(ROOT/assets['source_packet']['local_path'],assets['source_packet'])
    intent=read(intent_path or OLD/'INTENT.template.json')
    mounts=read(mounts_path or OLD/'MOUNTS.template.json')
    missing=configuration(intent,mounts,assets)
    save(destination/'LOCAL_INPUTS.json',dict(psutil_supplement=psutil_receipt,native_environment=native,source_packet=packet,
        local_full_sha_verified=True,cloud_indexed=False,publication_required=True,originals_copied=False))
    save(destination/'INTENT.json',intent);save(destination/'MOUNTS.json',mounts)
    if missing:
        result=dict(status='LOCAL_ORIGINAL_CONSUMED_WAIT_ROOT_CONFIG',consumed=True,
            consumption_scope='LOCAL_HASH_BOUND_INPUT_MANIFEST_ONLY',missing=missing,native_calls=0,provider_calls=0)
    else:
        builder.notebook(destination/'INTENT.json',mounts,destination/'notebook.ipynb')
        result=dict(status='LOCAL_NOTEBOOK_PREPARED_NOT_ADMITTED',consumed=True,notebook_sha256=sha(destination/'notebook.ipynb'),
            consumption_scope='LOCAL_HASH_BOUND_INPUT_MANIFEST_AND_NOTEBOOK',provider_calls=0,native_calls=0,
            next='Root publishes exact assets, creates original lifecycle2400, freezes intent, submits once, verifies actual source and publishes original Store envelope.')
    save(destination/'RESULT.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True);p.add_argument('--psutil');p.add_argument('--recovery',default=str(RECOVERY))
    p.add_argument('--intent');p.add_argument('--mounts');a=p.parse_args()
    print(json.dumps(prepare(a.destination,psutil=a.psutil,recovery=a.recovery,intent_path=a.intent,mounts_path=a.mounts),indent=2))
