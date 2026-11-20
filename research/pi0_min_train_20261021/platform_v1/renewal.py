"""pi0 safe-boundary offer/confirm protocol. No refresh or IO on import."""
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid
from research.pi0_min_train_20261021.core import read,sha

PROTOCOL='doastra.pi0.safe_boundary.renewal.v1'
OWNER='01a15efa-5115-7262-9b5e-9f2796bd831e'
PARENT='1NM0d_3xEb8J0PQ6syubuKtw69TwA9Wcf'
SCOPES={'https://www.googleapis.com/auth/drive.readonly','https://www.googleapis.com/auth/drive.file'}


def write(path,value,replace=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    target=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pending') if replace else path
    with target.open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    if replace:os.replace(target,path)


def credential(value,minimum,now):
    if (set(value)!={'access_token','expires_at_epoch','scopes'} or not value['access_token']
            or set(value['scopes'])!=SCOPES or type(value['expires_at_epoch']) not in (int,float)
            or not math.isfinite(value['expires_at_epoch']) or value['expires_at_epoch']<=now+minimum):
        raise ValueError('Exact access-only credential with sufficient actual validity required')


def request_valid(request,binding,now):
    if not binding['endpoint'] or not isinstance(binding['endpoint'],str):raise ValueError('Exact live endpoint required')
    uuid.UUID(binding['notebook_uuid'])
    for key in ('endpoint','notebook_uuid','science_contract_sha256'):
        if request[key]!=binding[key]:raise ValueError('Renewal runtime/scope differs')
    if (request['protocol']!=PROTOCOL or request['owner_thread']!=OWNER
            or request['namespace_parent_id']!=PARENT or request['force_refresh_required'] is not False
            or request['safe_boundary']['inflight'] is not False
            or request['safe_boundary']['pending_writes']!=0
            or request['safe_boundary']['kind'] not in ('phase','optimizer')
            or not 120<=request['minimum_validity_seconds']<=3500
            or not math.isfinite(request['deadline_epoch']) or now>=request['deadline_epoch']):raise ValueError('Invalid closed-boundary request')
    uuid.UUID(request['request_id'])
    return request['request_id']


def atomic_secret(path,raw):
    path=Path(path);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pending')
    with temp.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    if os.name!='nt':os.chmod(temp,0o600)
    os.replace(temp,path)
    if path.read_bytes()!=raw:raise ValueError('Active slot full-byte readback differs')


def wait_file(path,deadline):
    while not Path(path).is_file():
        if time.time()>=deadline:raise TimeoutError('Exact renewal event expired; no retry')
        time.sleep(.5)
    return read(path)


def worker_event(root,binding,storage,kind,minimum=3500):
    """Invoke only at actual phase/optimizer boundary, with the original Store."""
    root=Path(root);active=(root/'.private/access.json').resolve()
    old=active.read_bytes();old_value=json.loads(old);now=time.time()
    if old_value['expires_at_epoch']<=now+300:raise TimeoutError('Insufficient old grant to reconcile and save')
    api=storage.store.api
    if Path(api.auth.path).resolve()!=active:raise ValueError('Probe must use original same-file ShortAuth/client')
    rid=str(uuid.uuid4());folder=active.parent/'renewal'/rid;folder.mkdir(parents=True,exist_ok=False)
    if os.name!='nt':os.chmod(folder,0o700)
    req=dict(protocol=PROTOCOL,owner_thread=OWNER,namespace_parent_id=PARENT,request_id=rid,
       endpoint=binding['endpoint'],notebook_uuid=binding['notebook_uuid'],science_contract_sha256=binding['science_contract_sha256'],
       previous_slot_sha256=hashlib.sha256(old).hexdigest(),minimum_validity_seconds=minimum,
       deadline_epoch=min(now+240,old_value['expires_at_epoch']-60),force_refresh_required=False,
       safe_boundary=dict(kind=kind,inflight=False,pending_writes=0))
    # The mailbox pointer is replaceable; each event's request/intent is immutable.
    write(folder/'REQUEST.json',req);write(root/'RENEWAL_STATE.json',dict(request_id=rid,status='NEED_CREDENTIAL'),replace=True)
    promoted=False;confirmed=False
    try:
        offer=wait_file(folder/'OFFER.json',req['deadline_epoch'])
        if offer['request_id']!=rid or offer['endpoint']!=req['endpoint']:raise ValueError('Foreign offer')
        candidate=folder/'candidate.json';raw=candidate.read_bytes();checksum=hashlib.sha256(raw).hexdigest()
        if checksum!=offer['candidate_sha256'] or offer['previous_slot_sha256']!=sha(active):raise ValueError('Candidate/previous slot differs')
        credential(json.loads(raw),minimum,time.time());atomic_secret(folder/'previous.json',old)
        atomic_secret(active,raw);promoted=True
        probe=root/'credential_probes'/(rid+'.json');write(probe,dict(request_id=rid,endpoint=req['endpoint'],candidate_sha256=checksum))
        receipt=storage.commit(probe,'credential_same_client_probe')
        if receipt.get('line')!='pi0' or receipt.get('parent_id')!=PARENT or receipt['tier']!='PROVIDER_API_FULL_BYTE_SHA256_READBACK':
            raise ValueError('Original-client namespace/full readback probe failed')
        event=dict(request_id=rid,endpoint=req['endpoint'],candidate_sha256=checksum,probe=receipt)
        write(folder/'ACTIVE.json',event)
        confirm=wait_file(folder/'CONFIRM.json',req['deadline_epoch'])
        if confirm!=event:raise ValueError('Controller confirmation differs')
        confirmed=True
        write(folder/'TERMINAL.json',dict(event,status='ACTIVE_CONFIRMED'))
        ready=wait_file(folder/'READY.json',req['deadline_epoch'])
        if ready!=dict(request_id=rid,candidate_sha256=checksum):raise ValueError('Guard active acknowledgement differs')
        write(root/'RENEWAL_STATE.json',dict(request_id=rid,status='ACTIVE_CONFIRMED'),replace=True)
        return True
    except BaseException as error:
        # Never replay a provider POST of unknown outcome. Preserve both slots.
        if promoted and not confirmed:atomic_secret(active,old)
        write(folder/'FAILED.json',dict(error_type=type(error).__name__,promoted=promoted,
              previous_restored=promoted and not confirmed,controller_confirmed=confirmed,
              host_ready_unknown=confirmed))
        write(root/'RENEWAL_STATE.json',dict(request_id=rid,status='FAILED_STOP_NEW_WORK'),replace=True)
        return False


class HostEvent:
    """One event under the original host observer; producer stays S-owned."""
    def __init__(self,project,private,active_slot,remote_package,binding,contents,drive,protect):
        self.project=Path(project);self.private=Path(private);self.slot=Path(active_slot)
        self.remote=remote_package;self.binding=binding;self.contents=contents;self.drive=drive;self.protect=protect
        self.private.mkdir(parents=True,exist_ok=True);self.protect(self.private)
    def prepare(self,request):
        rid=request_valid(request,self.binding,time.time())
        if sha(self.slot)!=request['previous_slot_sha256']:raise ValueError('Host/worker active credential differs')
        folder=self.private/rid;folder.mkdir(parents=True,exist_ok=False);self.protect(folder)
        write(folder/'REQUEST.json',request);write(folder/'INTENT.json',dict(request_id=rid,refresh_outcome='NOT_YET_OBSERVED'))
        from scripts.colab_maintenance_20261021.storage import pi0_access_export
        if sha(pi0_access_export.__file__)!=self.binding['producer_sha256']:raise ValueError('Frozen S producer source differs')
        export=pi0_access_export.export
        canonical=self.project/'.runtime/drive_transport_20261021/private/short/access-pi0.json'
        audit=export(canonical,folder/'S_EXPORT.json',minimum=min(3500,request['minimum_validity_seconds']+120))
        if (audit['status']!='ACCESS_ONLY_EXPORTED_ACTUAL_PROVIDER_METADATA_PASS'
                or audit['provider_metadata_file_id']!=PARENT):raise RuntimeError('S producer not ready; no event replay')
        raw=canonical.read_bytes()
        if len(raw)!=audit['target_bytes'] or hashlib.sha256(raw).hexdigest()!=audit['target_sha256']:
            raise ValueError('Canonical producer bytes differ')
        credential(json.loads(raw),request['minimum_validity_seconds'],time.time())
        candidate=folder/'candidate.json';atomic_secret(candidate,raw);self.protect(folder,verify=True)
        remote=self.binding['remote_private']+'/renewal/'+rid
        self.contents.upload(str(candidate),remote+'/candidate.json')
        self.contents.download(remote+'/candidate.json',str(folder/'readback.json'))
        if sha(folder/'readback.json')!=sha(candidate):raise ValueError('Candidate VM full readback differs')
        offer=dict(request_id=rid,endpoint=request['endpoint'],candidate_sha256=sha(candidate),previous_slot_sha256=request['previous_slot_sha256'])
        write(folder/'OFFER.json',offer);self.contents.upload(str(folder/'OFFER.json'),remote+'/OFFER.json')
    def confirm(self,request):
        rid=request_valid(request,self.binding,time.time());folder=self.private/rid;remote=self.binding['remote_private']+'/renewal/'+rid
        self.contents.download(remote+'/ACTIVE.json',str(folder/'ACTIVE.json'));event=read(folder/'ACTIVE.json')
        if event['request_id']!=rid or event['endpoint']!=self.binding['endpoint'] or event['candidate_sha256']!=sha(folder/'candidate.json'):
            raise ValueError('Foreign active receipt')
        self.contents.download(self.binding['remote_private']+'/access.json',str(folder/'active_readback.json'))
        if sha(folder/'active_readback.json')!=event['candidate_sha256']:raise ValueError('Actual VM active slot differs')
        ref=event['probe']
        expected=(json.dumps(dict(request_id=rid,endpoint=request['endpoint'],candidate_sha256=event['candidate_sha256']),indent=2)+'\n').encode()
        if (ref['sha256']!=hashlib.sha256(expected).hexdigest() or ref['bytes']!=len(expected)
                or ref.get('line')!='pi0' or ref.get('parent_id')!=PARENT
                or self.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'])!=ref['bytes']):
            raise ValueError('Independent provider probe differs')
        write(folder/'CONFIRM.json',event);self.contents.upload(str(folder/'CONFIRM.json'),remote+'/CONFIRM.json')
    def finish(self,request):
        rid=request_valid(request,self.binding,time.time());folder=self.private/rid;remote=self.binding['remote_private']+'/renewal/'+rid
        self.contents.download(remote+'/TERMINAL.json',str(folder/'TERMINAL.json'));event=read(folder/'CONFIRM.json')
        if read(folder/'TERMINAL.json')!=dict(event,status='ACTIVE_CONFIRMED'):raise ValueError('Worker terminal differs')
        raw=(folder/'candidate.json').read_bytes();credential(json.loads(raw),120,time.time())
        atomic_secret(self.slot,raw);self.protect(self.slot.parent,verify=True)
        write(folder/'HOST_ACTIVE.json',dict(candidate_sha256=sha(self.slot),request_id=rid))
        write(folder/'READY.json',dict(request_id=rid,candidate_sha256=sha(self.slot)))
        self.contents.upload(str(folder/'READY.json'),remote+'/READY.json')


class Exchange:
    """Called by one existing host observer. Only missing/read errors are polled."""
    def __init__(self,bridge):
        self.bridge=bridge;self.events={};self.counter=0;self.failed=False
    def optional(self,remote):
        self.counter+=1;path=self.bridge.private/('observation_'+str(self.counter)+'.json')
        try:self.bridge.contents.download(remote,str(path))
        except (FileNotFoundError,OSError,RuntimeError):return None
        return read(path)
    def tick(self):
        if self.failed:return 'FAILED_NO_NEW_WORK'
        state=self.optional(self.bridge.remote+'/RENEWAL_STATE.json')
        if not state:return 'NO_EVENT_OBSERVED'
        rid=state['request_id'];uuid.UUID(rid)
        if state['status']=='FAILED_STOP_NEW_WORK':self.failed=True;return 'FAILED_NO_NEW_WORK'
        event=self.events.get(rid)
        if event and event['stage']=='DONE':return 'ALREADY_CONFIRMED'
        remote=self.bridge.binding['remote_private']+'/renewal/'+rid
        try:
            if event is None:
                request=self.optional(remote+'/REQUEST.json')
                if request is None:return 'WAIT_REQUEST'
                request_valid(request,self.bridge.binding,time.time())
                event={'request':request,'stage':'OFFER_ENTERED'};self.events[rid]=event
                self.bridge.prepare(request)  # Never replay producer POST or upload.
                event['stage']='OFFERED'
            request=event['request'];request_valid(request,self.bridge.binding,time.time())
            if event['stage']=='OFFERED':
                if self.optional(remote+'/ACTIVE.json') is None:return 'WAIT_ACTIVE'
                event['stage']='CONFIRM_ENTERED';self.bridge.confirm(request);event['stage']='CONFIRMED'
            if event['stage']=='CONFIRMED':
                if self.optional(remote+'/TERMINAL.json') is None:return 'WAIT_TERMINAL'
                event['stage']='FINISH_ENTERED';self.bridge.finish(request);event['stage']='DONE'
            return event['stage']
        except BaseException:
            self.failed=True
            raise  # Host signals scoped STOP and observes save/exit, not reassign.
