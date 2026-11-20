"""ACT-only credential exchange at closed boundaries using the existing S exporter."""
import json
import io
import os
import math
from pathlib import Path
from pathlib import PurePosixPath
import re
import time
from .formal_contract import digest,file_sha,read
from .formal_ledger import durable_new

SCOPES={'https://www.googleapis.com/auth/drive.readonly','https://www.googleapis.com/auth/drive.file'}
PROTOCOL='ACT_BOUNDARY_ACCESS_R1'
OWNER='01a15f00-677a-7382-b9ae-2cfbdee04592'
IDENTITY_KEYS={'protocol','scope_id','owner_thread','contract_sha256','data_manifest_sha256',
               'model_manifest_sha256','endpoint','notebook_uuid','namespace_parent_id'}


class BoundaryPause(RuntimeError):pass


def validate_identity(identity):
    if (set(identity)!=IDENTITY_KEYS or identity['protocol']!=PROTOCOL
            or identity['scope_id']!='ACT-TIME-FORMAL36-001' or identity['owner_thread']!=OWNER
            or identity['namespace_parent_id']!='1XDCGsy9P7yiXsJpkWCkG40AdZX9qRlKO'):
        raise ValueError('Exact ACT identity required')
    for key in ('contract_sha256','data_manifest_sha256','model_manifest_sha256'):
        if not re.fullmatch('[0-9a-f]{64}',identity[key]):raise ValueError('UNBOUND identity: '+key)
    if not all(isinstance(identity[k],str) and identity[k] for k in ('endpoint','notebook_uuid')):
        raise ValueError('Actual owned endpoint/UUID required')


def request_id(value):
    if not isinstance(value,str) or not re.fullmatch(r'[0-9]{3}-[0-9a-f]{16}',value):
        raise ValueError('Invalid request id')
    return value


def remote(base,name):
    # Contents paths are POSIX even when the host runs on Windows.
    if not isinstance(base,str) or not base.startswith('/content/') or '..' in PurePosixPath(base).parts:
        raise ValueError('Owned cloud base required')
    return str(PurePosixPath(base)/name)


def publish_json(path,value):
    """Readers see either no envelope or the complete envelope; never overwrite."""
    path=Path(path);pending=path.with_name('.'+path.name+'.pending')
    with pending.open('x',encoding='utf8') as f:
        json.dump(value,f,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.link(pending,path)
    pending.unlink()


def replace_json(path,value):
    path=Path(path);temp=path.with_name('.'+path.name+'.pending')
    with temp.open('x',encoding='utf8') as f:
        json.dump(value,f,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def credential(path,sha,minimum):
    if file_sha(path)!=sha:raise ValueError('Immutable access bytes differ')
    value=read(path)
    if (set(value)!={'access_token','expires_at_epoch','scopes'}
            or not isinstance(value['access_token'],str) or not value['access_token']
            or type(value['expires_at_epoch']) not in (int,float) or not math.isfinite(value['expires_at_epoch'])
            or set(value['scopes'])!=SCOPES or value['expires_at_epoch']<minimum):
        raise ValueError('Access schema/scopes/lifetime differ')
    return value


def verify_envelope(value,expected,request_id):
    if any(value.get(k)!=v for k,v in expected.items()) or value.get('request_id')!=request_id:
        raise ValueError('Foreign/stale credential exchange')


class Worker:
    def __init__(self,base,identity,auth,probe,*,required_seconds,wait_seconds=180):
        validate_identity(identity)
        if type(required_seconds) is not int or not 120<=required_seconds<=3300:
            raise ValueError('Freeze next-unit validity within actual grant lifetime')
        if type(wait_seconds) is not int or not 1<=wait_seconds<=180:raise ValueError('Bounded exchange wait required')
        self.base=Path(base);self.identity=identity;self.auth=auth;self.probe=probe
        self.required_seconds=required_seconds;self.wait_seconds=wait_seconds;self.sequence=0

    def wait(self,path,request_id):
        end=time.monotonic()+self.wait_seconds
        while time.monotonic()<end:
            if path.is_file():
                value=read(path);verify_envelope(value,self.identity,request_id);return value
            if (self.base/'STOP').exists():raise BoundaryPause('STOP at credential boundary')
            time.sleep(.5)
        raise TimeoutError('ACT credential boundary exchange timeout')

    def resolve_slot(self,path):return Path(path).resolve()

    def boundary(self,unit):
        if (self.base/'STOP').exists():raise BoundaryPause('STOP at credential boundary')
        self.sequence+=1;request_id=f'{self.sequence:03d}-'+digest(unit)[:16]
        request=dict(self.identity,request_id=request_id,unit=unit,previous_sha256=file_sha(self.auth.path),
                     required_validity_seconds=self.required_seconds,pending_objects=0,
                     unit_open=False,scientific_write_inflight=False,valid_until=time.time()+self.wait_seconds)
        publish_json(self.base/('REQUEST_'+request_id+'.json'),request)
        replace_json(self.base/'ACCESS_REQUEST.json',request)
        offer=self.wait(self.base/('OFFER_'+request_id+'.json'),request_id)
        slot=self.resolve_slot(offer['path']);slot.relative_to((self.base/'private').resolve())
        if slot.name!='access-'+request_id+'-'+offer['sha256']+'.json':raise ValueError('Unexpected access slot name')
        actual=credential(slot,offer['sha256'],time.time()+self.required_seconds)
        if actual['expires_at_epoch']!=offer['expires_at_epoch']:raise ValueError('Offer expiry differs')
        self.auth.path=slot  # Same DriveAPI/Store; previous immutable slot remains.
        probe=self.probe(request_id)
        if (probe.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
                or probe.get('parent_id')!=self.identity['namespace_parent_id']):
            raise ValueError('Active credential probe failed')
        active=dict(self.identity,request_id=request_id,sha256=offer['sha256'],path=offer['path'],
                    expires_at_epoch=actual['expires_at_epoch'],provider_probe=probe)
        publish_json(self.base/('ACTIVE_'+request_id+'.json'),active)
        confirmed=self.wait(self.base/('CONFIRM_'+request_id+'.json'),request_id)
        if confirmed.get('sha256')!=active['sha256']:raise ValueError('Confirmed slot differs')
        credential(slot,active['sha256'],time.time()+self.required_seconds)
        publish_json(self.base/('CONFIRMED_'+request_id+'.json'),active)
        return active


def service(request,*,identity,base,private,guard_access,contents,drive,producer,protect_fn=None):
    """Run within the original host observation loop. producer is the pinned S export."""
    validate_identity(identity)
    rid=request_id(request.get('request_id'));folder=Path(private)/'access_exchange'/rid
    request_sha=digest(request)
    if (folder/'REQUEST.json').exists() and read(folder/'REQUEST.json')!=request:
        raise ValueError('Request id reused with different body')
    if (folder/'COMPLETE.json').exists():
        done=read(folder/'COMPLETE.json')
        if done['request_sha256']!=request_sha:raise ValueError('Completed request identity differs')
        return True
    if (any(request.get(k)!=v for k,v in identity.items())
            or type(request.get('valid_until')) not in (int,float) or not math.isfinite(request['valid_until'])
            or request['valid_until']<=time.time()
            or request.get('pending_objects')!=0 or request.get('unit_open') is not False
            or request.get('scientific_write_inflight') is not False):raise ValueError('Not a safe ACT boundary')
    required=request.get('required_validity_seconds')
    if type(required) is not int or not 120<=required<=3300:raise ValueError('Invalid next-unit validity')
    if not re.fullmatch('[0-9a-f]{64}',request.get('previous_sha256','')):raise ValueError('Previous slot identity missing')
    active_remote=remote(base,'ACTIVE_'+rid+'.json')
    if protect_fn is None:
        from scripts.colab_maintenance_20261021.runtime.capture import protect as protect_fn
    if not folder.exists():
        folder.mkdir(parents=True)
        protect_fn(folder)
        durable_new(folder/'REQUEST.json',request)
        durable_new(folder/'PRODUCER_ENTERED.json',dict(request_id=rid))
        # No automatic re-entry after an ambiguous OAuth POST or upload.
        if file_sha(guard_access)!=request['previous_sha256']:raise ValueError('Previous guard/worker slot differs')
        target=producer(folder/'EXPORT.json',required+60)
        candidate=folder/'CANDIDATE.json'
        with Path(target).open('rb') as src,candidate.open('xb') as out:
            out.write(src.read());out.flush();os.fsync(out.fileno())
        protect_fn(candidate)
        sha=file_sha(candidate);value=credential(candidate,sha,time.time()+required+30)
        slot=remote(base,'private/access-'+rid+'-'+sha+'.json')
        contents.upload(str(candidate),slot)
        back=folder/'READBACK.json';contents.download(slot,str(back))
        if file_sha(back)!=sha:raise ValueError('Actual credential upload readback differs')
        offer=dict(identity,request_id=rid,path=slot,sha256=sha,expires_at_epoch=value['expires_at_epoch'])
        durable_new(folder/'OFFER.json',offer)
        durable_new(folder/'OFFER_UPLOAD_ENTERED.json',dict(request_id=rid))
        contents.upload(str(folder/'OFFER.json'),remote(base,'OFFER_'+rid+'.json'))
        durable_new(folder/'OFFER_SENT.json',dict(request_id=rid))
    elif not (folder/'OFFER_SENT.json').exists():
        raise RuntimeError('Unresolved credential publication; no refresh/upload replay')
    if (folder/'CONFIRM_SENT.json').exists():
        try:contents.download(remote(base,'CONFIRMED_'+rid+'.json'),str(folder/'CONFIRMED.json'))
        except FileNotFoundError:return False
        confirmed=read(folder/'CONFIRMED.json');verify_envelope(confirmed,identity,rid)
        offer=read(folder/'OFFER.json')
        if confirmed.get('sha256')!=offer['sha256']:raise ValueError('Worker confirmation differs')
        durable_new(folder/'COMPLETE.json',dict(request_sha256=request_sha,sha256=confirmed['sha256']))
        return True
    if (folder/'CONFIRM_ENTERED.json').exists():raise RuntimeError('Confirmation outcome unknown; no upload replay')
    try:contents.download(active_remote,str(folder/'ACTIVE.json'))
    except FileNotFoundError:return False
    active=read(folder/'ACTIVE.json');verify_envelope(active,identity,rid)
    offer=read(folder/'OFFER.json')
    if active['sha256']!=offer['sha256'] or active['path']!=offer['path']:raise ValueError('Selected slot differs')
    probe=active['provider_probe']
    if (probe.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or probe.get('parent_id')!=identity['namespace_parent_id']):raise ValueError('Actual provider probe missing')
    payload=io.BytesIO()
    if drive.verify_bytes(probe['file_id'],probe['sha256'],probe['bytes'],payload)!=probe['bytes']:
        raise ValueError('Probe byte count differs')
    verify_envelope(json.loads(payload.getvalue()),identity,rid)
    contents.download(active['path'],str(folder/'ACTIVE_READBACK.json'))
    credential(folder/'ACTIVE_READBACK.json',active['sha256'],time.time()+required)
    # This file is the original guard's expiry source. Update only after ACTIVE and probe readback.
    temp=Path(guard_access).with_name('.active-access.pending')
    with temp.open('xb') as f:f.write((folder/'ACTIVE_READBACK.json').read_bytes());f.flush();os.fsync(f.fileno())
    os.replace(temp,guard_access)
    confirmation=dict(identity,request_id=rid,sha256=active['sha256'])
    durable_new(folder/'CONFIRM.json',confirmation)
    durable_new(folder/'CONFIRM_ENTERED.json',confirmation)
    contents.upload(str(folder/'CONFIRM.json'),remote(base,'CONFIRM_'+rid+'.json'))
    durable_new(folder/'CONFIRM_SENT.json',confirmation)
    return False
