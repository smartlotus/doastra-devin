"""C4 allocation proof and finite recovery inside the existing owner pipeline."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid


def save(path,value):
    with Path(path).open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())


def ticks(pid):
    try:return int((Path('/proc')/str(pid)/'stat').read_text().rsplit(') ',1)[1].split()[19])
    except (FileNotFoundError,ProcessLookupError):return None


def guard_alive(report):
    p=Path(report)/'DEADLINE_OWNER.json'
    if not p.exists():return False
    value=json.loads(p.read_text())
    return value.get('start_ticks') is not None and ticks(value['pid'])==value['start_ticks']


def ensure_guard(root,report):
    report=Path(report);marker=report/'DEADLINE_LAUNCH_RESERVED.json'
    if guard_alive(report):return
    if marker.exists():raise RuntimeError('Prior guard launch is dead or unconfirmed; no duplicate native dispatch')
    save(marker,dict(epoch=time.time(),role='ExistingC4leasecontroller',no_new_observer=True))
    with (Path(root)/'.runtime/can_can_min_path_diag_v4_deadline.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-B',str(Path(root)/'extensions/can_r2/min_path_deadline_v4.py')],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(report/'DEADLINE_PROCESS.json',dict(pid=child.pid,start_ticks=ticks(child.pid),epoch=time.time()))
    until=time.monotonic()+5
    while time.monotonic()<until:
        if guard_alive(report):return
        if child.poll() is not None:break
        time.sleep(.05)
    raise RuntimeError('Lease guard not confirmed before allocation API; stop before new')


def bind_response(report,state,response,owner,session,proof):
    report=Path(report);intent=json.loads((report/'ALLOCATION_REQUEST.json').read_text())
    if intent['owner_chat']!=owner or intent['session']!=session:raise ValueError('Wrong allocation intent owner')
    endpoint=getattr(response,'endpoint',None);proxy=getattr(response,'runtime_proxy_info',None)
    if not endpoint or endpoint in intent['prior_endpoints'] or proxy is None:raise ValueError('No new owned assignment proof')
    call=json.loads((report/'ASSIGN_CALL.json').read_text())
    if proof['notebook_hash']!=call['notebook_hash'] or call['intent_nonce']!=intent['intent_nonce']:raise ValueError('Provider creation identity differs')
    existing=state.store.get(session)
    if existing is not None and existing.endpoint!=endpoint:raise ValueError('Private alias conflicts with provider proof; never steal another endpoint')
    preparation=report/'CPU_PREPARATION_CONTRACT.json'
    binding=dict(owner_chat=owner,session=session,endpoint=endpoint,hardware='CPU_REQUESTED',allocation_epoch=intent['epoch'],intent_nonce=intent['intent_nonce'],creation_identity_notebook_hash=call['notebook_hash'],ownership_proof=proof,contract_sha256=hashlib.sha256(preparation.read_bytes()).hexdigest())
    binding['actual_access_expires_epoch']=intent['actual_access_expires_epoch']
    binding['actual_runtime_proxy_expires_epoch']=proof['received_epoch']+response.runtime_proxy_info.token_expires_in_seconds
    binding['actual_provider_lease_expires_epoch']=None
    binding['provider_lease_status']='NOT_EXPOSED_BY_INSTALLED_SDK; proxy expiration is not VM lease'
    path=report/'CPU_BINDING.json'
    if path.exists():
        old=json.loads(path.read_text())
        if any(old[k]!=binding[k] for k in ['owner_chat','session','endpoint','allocation_epoch','intent_nonce','contract_sha256']):raise ValueError('Existing bound identity differs')
    else:save(path,binding)
    if existing is None:
        # Same real SDK SessionState as official new(); secrets stay private.
        from colab_cli.state import SessionState
        state.store.add(SessionState(name=session,token=proxy.token,url=proxy.url,endpoint=endpoint,token_expires_at=proxy.expires_at(),variant='DEFAULT',accelerator='NONE',machine_shape='STANDARD'))
    return binding


def install_capture(report,state,owner,session):
    report=Path(report);intent=json.loads((report/'ALLOCATION_REQUEST.json').read_text());original=state.client.assign
    def assign(notebook_hash,**kwargs):
        plain=lambda x:getattr(x,'value',x)
        params={k:plain(v) for k,v in kwargs.items()}
        if not guard_alive(report):raise RuntimeError('Existing lease guard must be alive before paid API request')
        if params.get('accelerator')!='NONE' or params.get('variant')!='DEFAULT' or params.get('shape') not in (None,0):raise ValueError('Only original standard CPU request admitted')
        call=dict(epoch=time.time(),pid=os.getpid(),start_ticks=ticks(os.getpid()),notebook_hash=str(notebook_hash),intent_nonce=intent['intent_nonce'],requested=params)
        save(report/'ASSIGN_CALL.json',call)  # Before the only real assign().
        response=original(notebook_hash,**kwargs)
        from extensions.can_r2.publication_evidence_r2 import capture_sdk_response
        captured=capture_sdk_response(report,response,'ASSIGN_RETURN',call['epoch'])
        proof=dict(source='AUTHENTICATED_ASSIGN_RESPONSE',notebook_hash=str(notebook_hash),endpoint=getattr(response,'endpoint',None),received_epoch=time.time(),private_sdk_capture=captured)
        save(report/'ASSIGN_RESPONSE_PROOF.json',proof)  # Never tokens/URLs.
        bind_response(report,state,response,owner,session,proof)
        return response
    state.client.assign=assign


def reconcile(report,state,owner,session,deadline):
    """GET the exact recorded notebook UUID, never allocate from inventory diff."""
    report=Path(report);intent=json.loads((report/'ALLOCATION_REQUEST.json').read_text());callpath=report/'ASSIGN_CALL.json'
    if intent['owner_chat']!=owner or intent['session']!=session:raise ValueError('Wrong recovery owner')
    if not callpath.exists():
        result=dict(status='ASSIGN_NOT_CALLED',epoch=time.time(),allocation_requested=False)
    else:
        call=json.loads(callpath.read_text());result=None;errors=[]
        from colab_cli.client import Variant,Accelerator,Shape
        params=call['requested'];kwargs=dict(variant=Variant(params['variant']),accelerator=Accelerator(params['accelerator']),shape=None if params['shape'] is None else Shape(params['shape']))
        for _ in range(3):
            if time.time()>=deadline:break
            try:
                requested_epoch=time.time()
                response=state.client._get_assignment(uuid.UUID(call['notebook_hash']),**kwargs)
                if getattr(response,'endpoint',None):
                    from extensions.can_r2.publication_evidence_r2 import capture_sdk_response
                    captured=capture_sdk_response(report,response,'EXACT_UUID_GET_RETURN',requested_epoch)
                    proof=dict(source='AUTHENTICATED_EXACT_NOTEBOOK_GET',notebook_hash=call['notebook_hash'],endpoint=response.endpoint,received_epoch=time.time(),private_sdk_capture=captured)
                    binding=bind_response(report,state,response,owner,session,proof)
                    result=dict(status='OWN_ALLOCATION_BOUND_SAME_ATTEMPT',epoch=time.time(),endpoint=binding['endpoint'],allocation_epoch=binding['allocation_epoch'],proof=proof);break
                # Inventory informs public reconciliation, not ownership proof.
                current=state.client.list_assignments();errors.append(dict(observed_endpoints=[x.endpoint for x in current],own_notebook_assignment='NOT_YET_OBSERVED'))
            except Exception as exc:errors.append(dict(error_type=type(exc).__name__))
            if time.time()+2<deadline:time.sleep(2)
        if result is None:
            result=dict(status='ALLOCATION_UNKNOWN_NO_REPLAY',epoch=time.time(),intent_nonce=intent['intent_nonce'],notebook_hash=call['notebook_hash'],observations=errors,no_new_or_stop_other_endpoint=True,public_action='Readinventory/creationevidence;do not infer ownership from a single new endpoint')
            if not (report/'ALLOCATION_UNKNOWN.json').exists():save(report/'ALLOCATION_UNKNOWN.json',result)
    save(report/('RECONCILIATION_'+str(time.time_ns())+'.json'),result)
    return result


def release_owned(report,state,owner,session):
    report=Path(report);binding=json.loads((report/'CPU_BINDING.json').read_text());intent=json.loads((report/'ALLOCATION_REQUEST.json').read_text());call=json.loads((report/'ASSIGN_CALL.json').read_text())
    if binding['owner_chat']!=owner or binding['session']!=session or binding['intent_nonce']!=intent['intent_nonce'] or binding['creation_identity_notebook_hash']!=call['notebook_hash'] or binding['endpoint'] in intent['prior_endpoints']:raise ValueError('No exact C4 creation/owner proof for release')
    if not (report/'RELEASE_READY.json').exists():raise ValueError('No C4 closeout readiness')
    active=state.client.list_assignments()
    if binding['endpoint'] not in [x.endpoint for x in active]:return dict(status='OWN_ENDPOINT_ABSENT',endpoint=binding['endpoint'])
    state.client.unassign(binding['endpoint'])
    return dict(status='OWN_STOP_REQUEST_RETURNED_INVENTORY_STILL_REQUIRED',endpoint=binding['endpoint'])
