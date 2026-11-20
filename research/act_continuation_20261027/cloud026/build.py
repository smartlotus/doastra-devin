"""Seal ACT025 sources plus cloud026 overlay and emit an executable notebook."""
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import tarfile
import shutil
import time

PACKET_SHA='b94017dd91db0074b5772db2282a592927fd5d53599e87f836f3a76b70a67e83'
ENV_SHA='008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c'
ROOT=Path(__file__).resolve().parents[3]


def sha(raw):return hashlib.sha256(raw).hexdigest()


def safe(name):
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or ':' in name or '\\' in name or p.as_posix()!=name:raise ValueError('UNSAFE_PATH')
    return name


BOOTSTRAP=r'''
import time
started=time.monotonic()
import hashlib,json,os,sys,tarfile
from pathlib import Path,PurePosixPath
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def unique(name,expected):
    found=[p for p in Path('/kaggle/input').rglob(name) if p.is_file() and digest(p)==expected]
    if len(found)!=1:raise ValueError('PINNED_INPUT_MISSING_OR_AMBIGUOUS')
    return found[0]
source=Path('/kaggle/temp/act019_source026');source.mkdir(parents=True,exist_ok=False)
binding_path=unique('BINDING026.json',BINDING_SHA)
binding=json.loads(binding_path.read_bytes());archive=binding_path.parent/'source026.bin'
if digest(archive)!=binding['archive_sha256'] or archive.stat().st_size!=binding['archive_bytes']:raise ValueError('SOURCE_SHA')
seen=set()
with tarfile.open(archive) as tar:
    for m in tar:
        if time.monotonic()>=started+890:raise TimeoutError('SOURCE_SETUP_DEADLINE')
        p=PurePosixPath(m.name)
        if not m.isfile() or m.name in seen or m.name not in binding['members'] or p.is_absolute() or '..' in p.parts or ':' in m.name or chr(92) in m.name:raise ValueError('SOURCE_MEMBER')
        raw=tar.extractfile(m).read()
        if hashlib.sha256(raw).hexdigest()!=binding['members'][m.name]:raise ValueError('SOURCE_MEMBER_SHA')
        out=source/m.name;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(raw);seen.add(m.name)
if seen!=set(binding['members']):raise ValueError('SOURCE_MEMBERS_MISSING')
environment=unique('manifest.json',ENV_SHA).parent
sys.path.insert(0,str(source))
from research.act_continuation_20261027.cloud026.entry import notebook_main
short_path=Path(binding['short_bootstrap']['mount_path'])
short_path.resolve().relative_to(Path('/kaggle/input'))
notebook_main(source,'/kaggle/temp/act019_runtime026','/kaggle/working/act019_results026',environment,started,short_path,binding['short_bootstrap']['sha256'])
'''


def build(packet,destination,root=ROOT):
    packet=Path(packet);destination=Path(destination);root=Path(root)
    raw=(packet/'PACKET.json').read_bytes()
    if sha(raw)!=PACKET_SHA:raise ValueError('ROOT025_PACKET_SHA')
    members={}
    for row in json.loads(raw)['files']:
        name=safe(row['path']);path=packet/name;content=path.read_bytes()
        if path.is_symlink() or len(content)!=row['bytes'] or sha(content)!=row['sha256']:raise ValueError('ROOT025_SOURCE_SHA')
        if name in members:raise ValueError('DUPLICATE_SOURCE')
        members[name]=content
    additions=['research/act_continuation_20261027/cloud026/entry.py',
               'research/kaggle_adapter_20261024/environment.py',
               'research/pusht_formal_act_20261024/runtime_assets/drive_transport.py']
    for name in additions:
        content=(root/name).read_bytes()
        if name in members and members[name]!=content:raise ValueError('OVERLAY_COLLISION')
        members[name]=content
        for parent in Path(name).parents:
            init=parent/'__init__.py'
            if (root/init).is_file():
                content=(root/init).read_bytes();key=init.as_posix()
                if key in members and members[key]!=content:raise ValueError('INIT_COLLISION')
                members[key]=content
    destination.mkdir(parents=True,exist_ok=False)
    archive=destination/'source026.bin'
    with tarfile.open(archive,'w') as tar:
        for name,content in sorted(members.items()):
            info=tarfile.TarInfo(name);info.size=len(content);info.mode=0o644;info.mtime=0
            tar.addfile(info,io.BytesIO(content))
    binding=dict(schema='ACT019_CLOUD026_SOURCE',root_packet_sha256=PACKET_SHA,archive_sha256=sha(archive.read_bytes()),
                 archive_bytes=archive.stat().st_size,members={k:sha(v) for k,v in sorted(members.items())},
                 environment_dataset='lotus30/doastra-original-cp313-environment-20261024-v2/1',environment_manifest_sha256=ENV_SHA,
                 total_seconds=2400,setup_seconds=900,inference_seconds=900,closeout_min_seconds=600)
    raw=(json.dumps(binding,indent=2)+'\n').encode();(destination/'BINDING026.json').write_bytes(raw)
    # No executable notebook until Root supplies a real private bootstrap
    # full-byte readback binding. Source-only construction needs no credential.
    binding['notebook_emitted']=False
    return binding


def emit_notebook(source_bundle,destination,*,readback_receipt,receipt_sha256,
                  dataset_ref,mount,expires_at_epoch,source_sha256):
    """Root-only local renderer; consumes real original private READBACK+INTENT.

    Does not acquire/read a token, publish a dataset or manufacture receipts.
    No notebook is emitted by the source-only builder above.
    """
    source_bundle=Path(source_bundle);destination=Path(destination)
    receipt_path=Path(readback_receipt);raw=receipt_path.read_bytes()
    if sha(raw)!=receipt_sha256:raise ValueError('ORIGINAL_READBACK_SHA')
    receipt=json.loads(raw);intent=json.loads((receipt_path.parent/'INTENT.json').read_bytes())
    if (receipt.get('version')!=1 or receipt.get('private') is not True
        or receipt.get('full_byte_readback_verified') is not True or set(receipt.get('files',{}))!={'access.json'}):
        raise ValueError('ORIGINAL_PRIVATE_READBACK_REQUIRED')
    if not dataset_ref.endswith('/1') or dataset_ref.count('/')!=2:raise ValueError('EXACT_DATASET_VERSION_REQUIRED')
    ref=dataset_ref[:-2]
    if 'b2' in ref.lower() or 'act' not in ref.lower():raise ValueError('OWN_ACT_BOOTSTRAP_REQUIRED')
    asset=receipt['files']['access.json']
    if (intent.get('ref')!=ref or intent.get('version')!=1 or intent.get('private') is not True
        or intent.get('sha256')!=asset['sha256'] or intent.get('bytes')!=asset['bytes']
        or intent.get('expires_at_epoch')!=expires_at_epoch or receipt.get('expires_at_epoch')!=expires_at_epoch):
        raise ValueError('ORIGINAL_INTENT_READBACK_BINDING')
    if expires_at_epoch<=time.time()+960:raise ValueError('BOOTSTRAP_LIFETIME')
    expected_mount='/kaggle/input/datasets/'+ref+'/access.json'
    if mount!=expected_mount:raise ValueError('EXACT_READONLY_MOUNT_REQUIRED')
    binding=json.loads((source_bundle/'BINDING026.json').read_bytes());archive=source_bundle/'source026.bin'
    if sha(archive.read_bytes())!=source_sha256 or binding['archive_sha256']!=source_sha256:raise ValueError('SOURCE_BINDING_SHA')
    entry_name='research/act_continuation_20261027/cloud026/entry.py'
    if binding['members'].get(entry_name)!=sha((ROOT/entry_name).read_bytes()):
        raise ValueError('REBUILD_CURRENT_ENTRY_REQUIRED')
    binding['short_bootstrap']=dict(dataset_ref=dataset_ref,mount_path=mount,sha256=asset['sha256'],bytes=asset['bytes'],
                                    expires_at_epoch=expires_at_epoch,readback_receipt_sha256=receipt_sha256)
    destination.mkdir(parents=True,exist_ok=False);shutil.copyfile(archive,destination/'source026.bin')
    raw=(json.dumps(binding,indent=2)+'\n').encode();(destination/'BINDING026.json').write_bytes(raw)
    code='BINDING_SHA='+repr(sha(raw))+'\nENV_SHA='+repr(ENV_SHA)+'\n'+BOOTSTRAP
    compile(code,'ACT019_cloud026','exec')
    notebook=dict(nbformat=4,nbformat_minor=5,
        metadata={'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'},
                  'language_info':{'name':'python'}},
        cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))])
    (destination/'act019_cloud026.ipynb').write_text(json.dumps(notebook,indent=1),encoding='utf8')
    return binding
