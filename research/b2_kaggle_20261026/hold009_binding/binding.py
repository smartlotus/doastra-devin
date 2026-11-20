"""Late root binding over existing immutable Store/DriveAPI, no grant issuer.

Host publication is explicit; VM only reads. No provider calls at import.
"""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import time

API='https://www.googleapis.com/drive/v3/'
TRANSPORT_SHA='442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1'
OLD_MANIFEST='640cec70deb60a172e3ff8b7f743f7a9b271fc1bd031f994e25b11a8802b74ce'
MAX_BYTES=65536

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def write(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False)

def load_old(path):
    path=Path(path)
    if sha(path/'SOURCE_SHA256.json')!=OLD_MANIFEST:raise ValueError('FROZEN_008_MANIFEST')
    for name,row in read(path/'SOURCE_SHA256.json')['files'].items():
        if Path(name).name!=name or sha(path/name)!=row['sha256'] or (path/name).stat().st_size!=row['bytes']:
            raise ValueError('FROZEN_008_SOURCE')
    sys.path.insert(0,str(path))
    spec=importlib.util.spec_from_file_location('hold008_frozen',path/'launch.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def validate_intent(v):
    if set(v)!={'schema','nonce','ref','namespace_parent_id','launch_config','hold008_manifest_sha256'}:
        raise ValueError('INTENT_SCHEMA')
    if (v['schema']!='b2.hold009.intent.v1' or not re.fullmatch('[a-f0-9]{32}',v['nonce'])
        or not re.fullmatch('lotus30/[a-z0-9-]+',v['ref'])
        or not re.fullmatch('[A-Za-z0-9_-]+',v['namespace_parent_id'])
        or v['hold008_manifest_sha256']!=OLD_MANIFEST
        or any(k in v['launch_config'] for k in ('provider','receipts'))):
        raise ValueError('PRE_SUBMISSION_INTENT_ONLY')
    return v

def generation(intent):return 'b2-hold009-'+digest(validate_intent(intent))

def host_envelope(intent, *, lifecycle, snapshot, notebook, receipts):
    """Pure adapter consuming ORIGINAL lifecycle + SDK snapshot (no API call).

    Root obtains snapshot via original provider_snapshot.snapshot(ref); START
    is root's actual/conservative timestamp, never inferred here from VM boot.
    """
    from research.b1_exposure_screen_20261025.provider_readback import code_identity
    validate_intent(intent); lifecycle=Path(lifecycle)
    frozen=read(lifecycle/'INTENT.json'); submission=read(lifecycle/'SUBMISSION.json')
    if (frozen['notebook_sha256']!=sha(notebook) or frozen['budget_seconds']!=2400
        or submission['ref']!=intent['ref'] or snapshot['status']['status'].upper()!='RUNNING'):
        raise ValueError('ROOT_LIFECYCLE_SOURCE_OR_BUDGET')
    expected=code_identity(read(notebook))
    # Ensure this exact intent actually occurs in submitted code, not merely an
    # unrelated notebook that root happened to have source-verified.
    if sha(lifecycle/'BINDING_INTENT.json')!=sha_json_intent(intent):
        raise ValueError('LIFECYCLE_BINDING_INTENT')
    if digest(intent) not in json.dumps(read(notebook)):
        raise ValueError('NOTEBOOK_MUST_BIND_INTENT_DIGEST')
    for side in ('before','after'):
        value=snapshot[side];m=value['metadata']
        if (m['id']!=submission['kernel_id'] or m['currentVersionNumber']!=submission['version']
            or m['ref'].removeprefix('/code/')!=intent['ref'] or m['isPrivate'] is not True
            or m.get('enableGpu',False) or m.get('enableTpu',False)
            or code_identity(json.loads(value['blob']['source']))!=expected):
            raise ValueError('ACTUAL_CPU_PRIVATE_PROVIDER_SOURCE')
    if set(receipts)!={'provider','resource','storage','short_grant'}:raise ValueError('RECEIPT_SET')
    keys={
        'provider':{'kind','owner','kernel_id','version','ref','source_verified','accelerator','observed_epoch','started_epoch','hard_deadline_epoch'},
        'resource':{'kind','owner','kernel_id','version','ref','cpu_only','render_slot_exclusive','hard_deadline_epoch'},
        'storage':{'kind','owner','kernel_id','version','ref','output_cap_bytes','persistence','hard_deadline_epoch'},
        'short_grant':{'kind','owner','kernel_id','version','ref','issued_epoch','expires_at_epoch','native_authorized','plan_sha256','freeze_sha256','source_packet_sha256'}}
    if any(set(receipts[k])!=v for k,v in keys.items()):raise ValueError('PUBLIC_RECEIPTS_ONLY')
    for r in receipts.values():
        if any(r[k]!=submission[k] for k in ('kernel_id','version','ref')):
            raise ValueError('ROOT_RECEIPT_PROVIDER_MISMATCH')
    return dict(schema='b2.hold009.binding.v1',intent_sha256=digest(intent),
        notebook_sha256=sha(notebook),provider=submission,receipts=receipts,
        source_snapshot_sha256=digest(snapshot))

def sha_json_intent(intent):
    # Canonical lifecycle sidecar; host freezes it before original save_once.
    return hashlib.sha256(json.dumps(intent,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def publish(store, intent, envelope_path):
    """Root calls with its ORIGINAL Store; refuses unbound namespace before put.

    Does not instantiate credentials, allocate namespaces, or submit a kernel.
    Original Store owns stable ID, write-intent and interrupted-upload handling.
    """
    record=read(Path(store.private)/'namespaces.json').get('b2',{})
    if record.get('status')!='READY' or record.get('id')!=intent['namespace_parent_id']:
        raise ValueError('ROOT_B2_NAMESPACE_NOT_BOUND')
    value=read(envelope_path)
    if value.get('intent_sha256')!=digest(validate_intent(intent)) or Path(envelope_path).stat().st_size>MAX_BYTES:
        raise ValueError('ENVELOPE_SCOPE_OR_SIZE')
    receipt=store.put(envelope_path,'b2',generation(intent),sha(envelope_path),Path(envelope_path).stat().st_size)
    if receipt.get('parent_id')!=intent['namespace_parent_id'] or receipt.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK':
        raise ValueError('ORIGINAL_STORE_COMMIT_REQUIRED')
    return receipt

def receive_once(api,intent):
    """Same immutable-generation listing/readback ABI as DriveContents.download."""
    parent=intent['namespace_parent_id'];gen=generation(intent)
    meta=api.metadata(parent)
    if meta.get('mimeType')!='application/vnd.google-apps.folder' or meta.get('appProperties',{}).get('doastra_line')!='b2':
        raise ValueError('B2_NAMESPACE_IDENTITY')
    r=api.request('GET',API+'files',params={'q':f"'{parent}' in parents and trashed = false and name contains '{gen}-'",
        'fields':'nextPageToken,files(id,name,size,parents,appProperties)','pageSize':100,'spaces':'drive'})
    try:listing=r.json()
    finally:r.close()
    rows=listing.get('files',[])
    if listing.get('nextPageToken') or len(rows)>1:raise ValueError('AMBIGUOUS_GENERATION_NO_LATEST')
    if not rows:raise FileNotFoundError('ROOT_BINDING_NOT_PUBLISHED')
    m=rows[0];h=m.get('appProperties',{}).get('sha256','');n=int(m.get('size',-1))
    if (not re.fullmatch('[a-f0-9]{64}',h) or m['name']!=gen+'-'+h or parent not in m.get('parents',[])
        or m.get('appProperties',{}).get('doastra_line')!='b2' or not 0<n<=MAX_BYTES):raise ValueError('STORE_OBJECT_IDENTITY')
    b=io.BytesIO()
    if api.verify_bytes(m['id'],h,n,b)!=n:raise ValueError('READBACK_LENGTH')
    return json.loads(b.getvalue())

def bind(old,intent,envelope,directory,now):
    if set(envelope)!={'schema','intent_sha256','notebook_sha256','provider','receipts','source_snapshot_sha256'} or envelope['schema']!='b2.hold009.binding.v1' or envelope['intent_sha256']!=digest(intent):
        raise ValueError('HOST_BINDING_SCOPE')
    if envelope['provider']['ref']!=intent['ref']:raise ValueError('EXACT_REF')
    c=dict(intent['launch_config'],provider=envelope['provider'],receipts={})
    for name,value in envelope['receipts'].items():
        if name not in ('provider','resource','storage','short_grant'):raise ValueError('SECRET_OR_EXTRA_FIELD')
        p=directory/(name+'.json');write(p,value)
        c['receipts'][name]=dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)
    allowed={Path(r['path']).resolve() for r in c['receipts'].values()}
    def mount(p):
        p=Path(p).resolve()
        return p if p in allowed else old.mounted(p)
    old.admission(c,old.read(old.HERE/'ASSETS.json'),now,mount=mount)
    return c,mount

def execute(old,intent,api,private,*,clock=time.time,mono=time.monotonic,sleep=time.sleep,runner=None):
    """Binding wait consumes setup360 and original provider window; no renewal."""
    validate_intent(intent);private=Path(private);private.mkdir(mode=0o700,parents=True,exist_ok=False)
    started=mono();write(private/'OPENED.json',dict(intent_sha256=digest(intent),no_replay=True))
    try:
        delay=3
        while True:
            if (private/'STOP').exists():raise RuntimeError('SCOPED_STOP')
            if mono()-started>=360:raise TimeoutError('BINDING_USED_SETUP_WINDOW')
            try:envelope=receive_once(api,intent);break
            except FileNotFoundError:
                sleep(min(delay,max(0,360-(mono()-started))));delay=min(15,delay*2)
        c,mount=bind(old,intent,envelope,private,clock())
        elapsed=mono()-started
        write(private/'BINDING_ACCOUNTING.json',dict(binding_elapsed_seconds=elapsed,setup_total_cap=360,
            source_snapshot_sha256=envelope['source_snapshot_sha256'],provider=envelope['provider']))
        if elapsed>=360:raise TimeoutError('BINDING_USED_SETUP_WINDOW')
        original=old.prepare_environment
        def prepare(*args,**kwargs):
            args=list(args);args[3]=min(args[3],started+360)
            result=original(*args,**kwargs)
            if mono()-started>360:raise TimeoutError('BINDING_PLUS_SETUP_EXCEEDED')
            return result
        return (runner or old.execute)(c,mount=mount,prepare=prepare)
    except BaseException as exc:
        write(private/'FAILED_NO_REPLAY.json',dict(error_type=type(exc).__name__,elapsed_seconds=mono()-started,no_replay=True))
        raise RuntimeError('HOLD009_FAILED_NO_REPLAY') from None
