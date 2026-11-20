"""B2 pre-Save access-v2 successor. Root-only calls; no I/O on import.

Known access-v1 and source-v1 remain immutable. No new science or replay.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'reports/b2_kaggle_20261026/renewal037'
OLD = ROOT/'reports/b2_kaggle_20261026/execution036/final001'
STATE = ROOT/'.runtime/b2_kaggle_20261026/renewal037/access_v2'
ACCESS = 'lotus30/b2-hold-eight-attempts011-access'
REF = 'lotus30/b2-hold-eight-attempts011'
AUTHORITY = 'USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016'
sys.path.insert(0,str(ROOT))


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''): h.update(b)
    return h.hexdigest()
def write(path,value):
    with Path(path).open('x',encoding='utf8') as f:
        json.dump(value,f,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module
def original():
    module=load('b2_execution036',ROOT/'research/b2_kaggle_20261026/execution036/root_actions.py')
    return module,module.interfaces()
def producer():
    route=ROOT/'reports/b2_kaggle_20261026/launch011_root_reentry001/bootstrap_route.py'
    if sha(route)!='a8efc3ba4ad58e7790df9647701c6426b92dc581d162afb253977c98d5f4c6ce':
        raise ValueError('ORIGINAL_BOOTSTRAP_ROUTE_CHANGED')
    return load('b2_original_bootstrap_route',route).configure()
def scoped(path):
    path=Path(path).resolve(); path.relative_to(OUT.resolve()); return path
def no_save():
    if any((p/'lifecycle').exists() or (p/'DISPATCH_CLOCK036.json').exists()
           for p in (OLD,ROOT/'reports/b2_kaggle_20261026/runtime024/final001',
                     ROOT/'reports/b2_kaggle_20261026/continuation012/final001',
                     ROOT/'reports/b2_kaggle_20261026/launch011/final001',OUT/'final001')):
        raise ValueError('EXISTING_SAVE_SCOPE_RECONCILE_ONLY')


def predecessor():
    """Root-only original known-success public receipt, no access bytes."""
    boot=read(OLD/'BOOTSTRAP_BINDING.json'); receipt=read(boot['readback_receipt'])
    if (boot['dataset_ref']!=ACCESS+'/1' or receipt.get('version')!=1
        or receipt.get('private') is not True or receipt.get('full_byte_readback_verified') is not True
        or set(receipt.get('files',{}))!={'access.json'}
        or receipt['files']['access.json']['sha256']!=boot['sha256']):
        raise ValueError('KNOWN_SUCCESSFUL_ACCESS_V1_REQUIRED')
    return boot,receipt


def source_proof():
    _,(_,actions,_,_)=original(); stage=actions.check(OLD)
    receipt=read(OLD/'upload/READBACK.json')
    if (receipt.get('status')!='PRIVATE_VERSION1_FULL_BYTES_VERIFIED'
        or receipt.get('ref')!=REF+'-input/1' or receipt.get('files')!=stage['files']
        or receipt.get('staging_sha256')!=sha(OLD/'STAGING.json')):
        raise ValueError('EXACT_ORIGINAL_SOURCE_V1_READBACK_REQUIRED')
    return stage,dict(original_stage=str(OLD),staging_sha256=sha(OLD/'STAGING.json'),
        readback_sha256=sha(OLD/'upload/READBACK.json'),files=stage['files'],ref=receipt['ref'])


def create_version_once(api,access):
    """Durable expected-v2 claim precedes one SDK mutation; no retry on UNKNOWN."""
    no_save(); predecessor(); source_proof()
    module=producer()
    path,digest,expiry=module.payload('private',access)
    if expiry<time.time()+3000: raise ValueError('FRESH_TOKEN_REQUIRED_BEFORE_V2')
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    if metadata(api,ACCESS)!=dict(private=True,version=1): raise ValueError('KNOWN_V1_CURRENT_REQUIRED')
    STATE.parent.mkdir(parents=True,exist_ok=True)
    # Protected original creator supplies Windows ACL and exclusive directory.
    op=module.protected_new(STATE)
    write(op/'INTENT.json',dict(ref=ACCESS,version=2,predecessor_version=1,private=True,
        sha256=digest,bytes=path.stat().st_size,expires_at_epoch=expiry,automatic_replay=False))
    stage=module.protected_new(op/'staging'); output=module.protected_new(op/'readback')
    temporary=module.protected_new(op/'temporary')
    module.write_bytes(stage/'access.json',path.read_bytes())
    module.write_bytes(stage/'dataset-metadata.json',json.dumps(dict(id=ACCESS,
        title=ACCESS.split('/')[1],licenses=[dict(name='other')])).encode())
    module.validate_upload(stage,'private',digest)
    old_retry,old_attempts,old_temp=api.with_retry,api.MAX_UPLOAD_RESUME_ATTEMPTS,tempfile.tempdir
    def once(func,*args,**kwargs):
        kwargs['max_retries']=1; return old_retry(func,*args,**kwargs)
    try:
        api.with_retry=once; api.MAX_UPLOAD_RESUME_ATTEMPTS=1; tempfile.tempdir=str(temporary)
        write(op/'ATTEMPT.json',dict(ref=ACCESS,expected_version=2,automatic_replay=False))
        with module.quiet():
            response=api.dataset_create_version(str(stage),
                version_notes='B2 pre-Save access renewal; unchanged eight-attempt science',
                quiet=True,convert_to_csv=False,delete_old_versions=False,dir_mode='skip')
        # Provider response may contain upload tokens: do not persist/print it.
        if response is None: raise ValueError('VERSION_RESPONSE_MISSING')
        if getattr(response,'error',None): raise ValueError('VERSION_RESPONSE_ERROR')
        write(op/'RETURNED.json',dict(status='VERSION_RETURNED_REQUIRES_FULL_READBACK'))
        return dict(status='VERSION_RETURNED_REQUIRES_FULL_READBACK',ref=ACCESS+'/2')
    except BaseException as exc:
        write(op/'UNKNOWN.json',dict(status='UNKNOWN_NO_REPLAY',error_type=type(exc).__name__)); raise
    finally:
        api.with_retry=old_retry; api.MAX_UPLOAD_RESUME_ATTEMPTS=old_attempts; tempfile.tempdir=old_temp


def readback_v2(api):
    module=producer(); intent=read(STATE/'INTENT.json')
    if intent['ref']!=ACCESS or intent['version']!=2 or not (STATE/'ATTEMPT.json').is_file():
        raise ValueError('ORIGINAL_V2_ATTEMPT_REQUIRED')
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata,indexed_files
    if metadata(api,ACCESS)!=dict(private=True,version=2): raise ValueError('EXACT_PRIVATE_V2_REQUIRED')
    if indexed_files(api,ACCESS+'/2')!={'access.json':intent['bytes']}: raise ValueError('EXACT_V2_INDEX_REQUIRED')
    destination=module.protected_new(STATE/'readback/full001')
    old_temp=tempfile.tempdir
    try:
        tempfile.tempdir=str(STATE/'temporary')
        with module.quiet():
            api.dataset_download_file(ACCESS+'/2','access.json',path=str(destination),quiet=True,force=False,unzip=False)
    finally: tempfile.tempdir=old_temp
    candidate=destination/'access.json'
    if not candidate.exists():
        with zipfile.ZipFile(destination/'access.json.zip') as archive:
            if archive.namelist()!=['access.json'] or archive.getinfo('access.json').file_size!=intent['bytes']:
                raise ValueError('EXACT_PRIVATE_ZIP_MEMBER_REQUIRED')
            module.write_bytes(candidate,archive.read('access.json'))
    os.chmod(candidate,0o600); module.protect(destination,verify=True)
    if candidate.stat().st_size!=intent['bytes'] or sha(candidate)!=intent['sha256']: raise ValueError('FULL_V2_BYTES_DIFFER')
    actual=module.credential(candidate,intent['sha256'],time.time()+2700)
    if actual['expires_at_epoch']!=intent['expires_at_epoch']: raise ValueError('ORIGINAL_V2_EXPIRY_CHANGED')
    if metadata(api,ACCESS)!=dict(private=True,version=2): raise ValueError('V2_METADATA_CHANGED')
    value=dict(ref=ACCESS+'/2',version=2,private=True,full_byte_readback_verified=True,
        files={'access.json':dict(bytes=intent['bytes'],sha256=intent['sha256'])},expires_at_epoch=intent['expires_at_epoch'])
    write(STATE/'READBACK.json',value)
    return dict(status='PRIVATE_V2_FULL_BYTES_VERIFIED',ref=ACCESS+'/2',expires_at_epoch=intent['expires_at_epoch'])


def validate_bootstrap(value,minimum):
    if (value.get('ref')!=ACCESS+'/2' or value.get('version')!=2 or value.get('private') is not True
        or value.get('full_byte_readback_verified') is not True or set(value.get('files',{}))!={'access.json'}
        or value.get('expires_at_epoch',0)<minimum): raise ValueError('ACTUAL_FRESH_PRIVATE_V2_READBACK_REQUIRED')
    return value


def prepare():
    no_save(); predecessor(); stage,proof=source_proof()
    receipt=validate_bootstrap(read(STATE/'READBACK.json'),time.time()+2500)
    dest=OUT/'final001'; dest.mkdir(parents=True,exist_ok=False)
    (dest/'input').mkdir()
    for p in (OLD/'input').iterdir(): os.link(p,dest/'input'/p.name)
    for name in ('INTENT.json','OPERATIONAL_REVISION.json','PUBLIC_ASSET_MAPPING.json','TRANSPORT_ALIAS.json'):
        with (dest/name).open('xb') as f: f.write((OLD/name).read_bytes())
    mounts=read(OLD/'MOUNTS.json'); mounts['bootstrap_sha256']=receipt['files']['access.json']['sha256']
    write(dest/'MOUNTS.json',mounts)
    write(dest/'BOOTSTRAP_BINDING.json',dict(dataset_ref=ACCESS+'/2',mount=mounts['bootstrap'],
        sha256=mounts['bootstrap_sha256'],readback_receipt=str(STATE/'READBACK.json')))
    host,(prior,_,_,stop)=original(); builder=prior.consume.load_frozen_builder()
    builder.notebook(dest/'INTENT.json',mounts,dest/'notebook.unoverlaid.json')
    previous=sys.modules.get('remote_stop'); sys.modules['remote_stop']=stop
    try: runtime=load('b2_runtime024_overlay',ROOT/'research/b2_kaggle_20261026/runtime024/prepare.py')
    finally:
        if previous is None: sys.modules.pop('remote_stop',None)
        else: sys.modules['remote_stop']=previous
    notebook=runtime.overlay(read(dest/'notebook.unoverlaid.json'),sha(ROOT/'research/b2_kaggle_20261026/runtime024/remote_stop.py'))
    write(dest/'notebook.ipynb',notebook)
    stage.update(input_directory=str(dest/'input'),notebook_sha256=sha(dest/'notebook.ipynb'),
        dataset_refs=[REF+'-input/1','lotus30/act-exact-runtime-cpu001-input/1',ACCESS+'/2'])
    write(dest/'STAGING.json',stage); write(dest/'SOURCE_V1_REUSE.json',proof)
    write(dest/'RENEWAL037.json',dict(original_notebook_sha256=sha(OLD/'notebook.ipynb'),
        notebook_sha256=stage['notebook_sha256'],intent_sha256=sha(dest/'INTENT.json'),
        access_version=2,source_version=1,attempts=8,provider_seconds=2400,automatic_replay=False))
    return check(dest)


def check(base):
    base=scoped(base); _,(_,actions,_,stop)=original(); value=actions.check(base)
    old,proof=source_proof()
    if read(base/'SOURCE_V1_REUSE.json')!=proof or value['files']!=old['files'] or value['dataset_ref']!=old['dataset_ref']:
        raise ValueError('UNCHANGED_SOURCE_V1_REQUIRED')
    if sha(base/'INTENT.json')!=sha(OLD/'INTENT.json') or sha(base/'OPERATIONAL_REVISION.json')!=sha(OLD/'OPERATIONAL_REVISION.json'):
        raise ValueError('ORIGINAL_SCIENCE_AND_STOP_REQUIRED')
    boot=read(base/'BOOTSTRAP_BINDING.json'); mounts=read(base/'MOUNTS.json')
    receipt=validate_bootstrap(read(boot['readback_receipt']),0)
    if (boot['dataset_ref']!=ACCESS+'/2' or boot['sha256']!=receipt['files']['access.json']['sha256']
        or mounts['bootstrap_sha256']!=boot['sha256']
        or value['dataset_refs']!=[REF+'-input/1','lotus30/act-exact-runtime-cpu001-input/1',ACCESS+'/2']):
        raise ValueError('EXACT_V2_DESCRIPTOR_REQUIRED')
    return value


def submit_once(api,base):
    base=scoped(base); no_save(); value=check(base)
    if base!=(OUT/'final001').resolve(): raise ValueError('ONE_EXACT_RENEWAL037_SUBMISSION_BASE')
    _,(_,actions,_,_)=original(); engine=actions.engine(base)
    boot=read(base/'BOOTSTRAP_BINDING.json')
    receipt=validate_bootstrap(read(boot['readback_receipt']),time.time()+2450)
    if engine.metadata(api,ACCESS)!=dict(private=True,version=2): raise ValueError('V2_CURRENT_METADATA_REQUIRED')
    if engine.indexed_files(api,ACCESS+'/2')!={'access.json':receipt['files']['access.json']['bytes']}: raise ValueError('V2_INDEX_CHANGED')
    if engine.metadata(api,REF+'-input')!=dict(private=True,version=1): raise ValueError('SOURCE_V1_CHANGED')
    engine.absent(api,'kernel',REF)
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    req=ApiSaveKernelRequest(); req.slug=REF; req.new_title=REF.split('/')[1]
    req.text=(base/'notebook.ipynb').read_text(encoding='utf8'); req.language='python'; req.kernel_type='notebook'
    req.is_private=True; req.enable_gpu=False; req.enable_tpu=False; req.enable_internet=True
    req.dataset_data_sources=value['dataset_refs']; req.kernel_data_sources=[]
    req.session_timeout_seconds=2400; req.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    start=time.time()
    write(base/'DISPATCH_CLOCK036.json',dict(started_epoch=start,hard_deadline_epoch=start+2400,
        provider_seconds=2400,automatic_replay=False))
    op=base/'lifecycle'
    engine.lifecycle.create(op,unit='B2_HOLD005_EIGHT_DEVELOPMENT_ATTEMPTS',kernel_ref=REF,
        notebook_sha256=value['notebook_sha256'],runtime_revision_sha256=sha(__file__),
        budget_seconds=2400,budget_snapshot_sha256=engine.digest(value))
    with (op/'BINDING_INTENT.json').open('x',encoding='utf8') as f:
        json.dump(read(base/'INTENT.json'),f,sort_keys=True,separators=(',',':'),allow_nan=False)
    engine.atomic(op/'REQUEST.json',req.to_dict())
    def send():
        with api.build_kaggle_client() as client,engine.single_save_transport(client):
            return client.kernels.kernels_api_client.save_kernel(req).to_dict()
    return engine.lifecycle.save_once(op,send)


def receipts_from_actual(base,snapshot,commitments,probe,destination,now=None):
    """Public Root projections + original source/admission validation, not grants from a third party."""
    base=scoped(base); check(base); destination=scoped(destination)
    now=time.time() if now is None else now
    _,(prior,_,_,_)=original(); binding=prior.consume.load_frozen_builder().binding
    intent=read(base/'INTENT.json'); submission=read(base/'lifecycle/SUBMISSION.json')
    clock=read(base/'DISPATCH_CLOCK036.json'); assets=read(prior.OLD/'ASSETS.json')
    access=validate_bootstrap(read(read(base/'BOOTSTRAP_BINDING.json')['readback_receipt']),clock['hard_deadline_epoch'])
    expected=dict(authority=AUTHORITY,owner=intent['launch_config']['owner'],ref=REF,
        kernel_id=submission['kernel_id'],version=submission['version'],
        cpu_render_exclusive=True,root_output_collection_committed=True,native_eight_attempts_authorized=True)
    if commitments!=expected: raise ValueError('EXPLICIT_EXACT_ROOT_COMMITMENTS_REQUIRED')
    actual=probe['receipt']; observed=probe['observed_epoch']
    if (probe['intent_sha256']!=binding.digest(intent) or not clock['started_epoch']<=observed<=now
        or actual.get('line')!='b2' or actual.get('parent_id')!=intent['namespace_parent_id']
        or actual.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not actual.get('file_id')):
        raise ValueError('ACTUAL_SAME_B2_DRIVE_FULL_READBACK_REQUIRED')
    if clock['provider_seconds']!=2400 or clock['hard_deadline_epoch']!=clock['started_epoch']+2400:
        raise ValueError('ORIGINAL_BEFORE_SAVE_CLOCK_REQUIRED')
    common=dict(owner=intent['launch_config']['owner'],**submission); hard=clock['hard_deadline_epoch']
    receipts=dict(
        provider=dict(common,kind='ROOT_ACTUAL_PROVIDER',source_verified=True,accelerator='none',
            observed_epoch=now,started_epoch=clock['started_epoch'],hard_deadline_epoch=hard),
        resource=dict(common,kind='ROOT_ACTUAL_RESOURCE',cpu_only=True,render_slot_exclusive=True,hard_deadline_epoch=hard),
        storage=dict(common,kind='ROOT_ACTUAL_STORAGE',output_cap_bytes=512*1024**2,
            persistence='KAGGLE_OUTPUT_ROOT_COLLECTION_REQUIRED',hard_deadline_epoch=hard),
        short_grant=dict(common,kind='ROOT_ACTUAL_SHORT_GRANT',issued_epoch=now,
            expires_at_epoch=min(access['expires_at_epoch'],hard),native_authorized=True,
            plan_sha256=assets['plan_sha256'],freeze_sha256=assets['freeze_sha256'],
            source_packet_sha256=assets['source_packet']['sha256']))
    envelope=binding.host_envelope(intent,lifecycle=base/'lifecycle',snapshot=snapshot,
        notebook=base/'notebook.ipynb',receipts=receipts)
    destination.mkdir(parents=True,exist_ok=False); (destination/'receipts').mkdir()
    binding.bind(binding.load_old(prior.OLD),intent,envelope,destination/'receipts',now)
    write(destination/'RECEIPTS.json',receipts); write(destination/'ENVELOPE.json',envelope)
    write(destination/'ROOT_COMMITMENTS.json',commitments); write(destination/'DRIVE_PROBE.json',probe)
    return dict(status='ACTUAL_SOURCE_AND_ORIGINAL_ADMISSION_VALIDATED_NOT_PUBLISHED',envelope=str(destination/'ENVELOPE.json'))


def drive_probe(base):
    base=scoped(base); check(base)
    host,(prior,_,_,_)=original(); binding=prior.consume.load_frozen_builder().binding
    intent=read(base/'INTENT.json'); clock=read(base/'DISPATCH_CLOCK036.json')
    if time.time()>clock['hard_deadline_epoch']-2040: raise ValueError('ORIGINAL_BINDING_MARGIN_EXHAUSTED')
    if os.name=='nt':
        from research.act_time_kaggle_20261026.revision005.windows_store_bridge import windows_transport
        tr=windows_transport()
    else:
        source=ROOT/'reports/act_time_kaggle_20261026/revision007_launch/source_closure001/drive_transport.py'
        if sha(source)!=binding.TRANSPORT_SHA: raise ValueError('ORIGINAL_TRANSPORT_CHANGED')
        tr=load('b2_transport037',source)
    # Actual short credential used by this VM, not unrelated LocalAuth capability.
    api=tr.DriveAPI(tr.ShortAuth(STATE/'readback/full001/access.json')); store=tr.Store(api)
    path=base/'DRIVE_PROBE_REQUEST037.json'
    write(path,dict(intent_sha256=binding.digest(intent),purpose='B2 original grant persistence readback',
        submission=read(base/'lifecycle/SUBMISSION.json')))
    receipt=store.put(path,'b2','b2-renewal037-probe-'+binding.digest(intent),sha(path),path.stat().st_size)
    value=dict(receipt=receipt,intent_sha256=binding.digest(intent),observed_epoch=time.time())
    write(base/'DRIVE_PROBE037.json',value); return value


def bind_live(base,accept_root_commitments):
    """Single prompt Root path inside original360s; actual snapshot + probe."""
    if accept_root_commitments is not True: raise ValueError('EXPLICIT_ROOT_COMMITMENTS_REQUIRED')
    base=scoped(base); check(base)
    submission=read(base/'lifecycle/SUBMISSION.json'); intent=read(base/'INTENT.json')
    from research.b1_remaining_kaggle_20261025.provider_snapshot import snapshot
    observed=snapshot(REF)
    write(base/'SOURCE_SNAPSHOT037.json',observed)
    probe=drive_probe(base)
    commitments=dict(authority=AUTHORITY,owner=intent['launch_config']['owner'],ref=REF,
        kernel_id=submission['kernel_id'],version=submission['version'],
        cpu_render_exclusive=True,root_output_collection_committed=True,native_eight_attempts_authorized=True)
    result=receipts_from_actual(base,observed,commitments,probe,OUT/'binding001')
    host,_=original(); host.OUT=OUT; host.check=check
    receipt=host.publish(base,envelope=result['envelope'])
    write(OUT/'binding001/PUBLISHED.json',receipt)
    return dict(status='ORIGINAL_STORE_BINDING_PUBLISHED',file_id=receipt['file_id'],sha256=receipt['sha256'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['version-once','readback-v2','prepare','check','submit-once','probe','receipts','bind-live','publish','stop','observe'])
    p.add_argument('--base',default=str(OUT/'final001'))
    p.add_argument('--accept-root-commitments',action='store_true',help='Explicitly reserve this CPU renderer, commit root collection, and invoke standing authority for the original eight attempts')
    for name in ('access','snapshot','commitments','probe','destination','envelope','provider-python','provider-cwd'): p.add_argument('--'+name)
    a=p.parse_args(); base=scoped(a.base)
    if a.command=='prepare': result=prepare()
    elif a.command=='check': result=check(base)
    elif a.command=='probe': result=drive_probe(base)
    elif a.command=='bind-live': result=bind_live(base,a.accept_root_commitments)
    elif a.command=='receipts':
        if not all((a.snapshot,a.commitments,a.probe,a.destination)): p.error('snapshot, commitments, probe, destination required')
        result=receipts_from_actual(base,read(a.snapshot),read(a.commitments),read(a.probe),a.destination)
    elif a.command in ('publish','stop','observe'):
        host,_=original(); host.OUT=OUT; host.check=check
        if a.command=='observe':
            if not a.provider_python or not a.provider_cwd: p.error('provider-python/cwd required')
            result=host.observe(base,a.provider_python,a.provider_cwd)
        else:
            if a.command=='publish' and not a.envelope: p.error('envelope required')
            result=host.publish(base,envelope=a.envelope,stop_request=a.command=='stop')
    else:
        from research.kaggle_adapter_20261024.account import authenticated_api
        api=authenticated_api()
        if a.command=='version-once':
            if not a.access: p.error('access required')
            result=create_version_once(api,a.access)
        elif a.command=='readback-v2': result=readback_v2(api)
        else: result=submit_once(api,base)
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
