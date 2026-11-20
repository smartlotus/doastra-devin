"""Task-local actual GPU SDK/transport; persistent UUID, no user time/CU ceilings."""
from pathlib import Path
import json
import os
import sys
import time
import uuid
import hashlib

from scripts.colab_cli_20261020.allocation_intent import record,read

ROOT=Path(__file__).resolve().parents[2]
PARENT_LOCAL=ROOT/'.runtime/pusht_min_train_20261021'
LOCAL=PARENT_LOCAL/'attempt004'
PLAN=ROOT/'plans/pusht_min_train_20261021'
ALIAS='pusht-mainline-min-act-t4-20261022-a4'


def configure():
    if sys.platform!='win32':raise RuntimeError('Native Windows consumer uses the observed existing user proxy')
    from types import SimpleNamespace
    from . import windows_route_r6 as windows_route
    windows_route.load_sdk()
    from colab_cli.state import SessionState
    private=PARENT_LOCAL/'private/sdk'
    token=private/'token.json'
    value=json.loads(token.read_text(encoding='utf8'))
    if not value:raise RuntimeError('Existing local SDK credential missing; no implicit login')
    class Store:
        def get(self,name):
            p=LOCAL/'private/session.json'
            if not p.exists():return None
            s=SessionState.model_validate(read(p))
            if s.name!=name:raise RuntimeError('Different alias in task-local session')
            return s
        def add(self,value):
            record(LOCAL/'private/session.json',value.model_dump(mode='json'))
    return SimpleNamespace(client=windows_route.client(token),store=Store())


def verify_owner(owner):
    from scripts.colab_cli_20261020.m2_v4.owner_identity import identity
    actual=identity(owner['pid'])
    if any(owner.get(k)!=v for k,v in actual.items()):raise RuntimeError('Exact same-OS Windows owner identity changed')


def grant():
    def sha(path):
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
        return h.hexdigest()
    def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    c=read(PLAN/'CONTRACT.json');t=read(PLAN/'PUBLIC_TICKET.json')
    if (c['contract_id']!=digest({k:v for k,v in c.items() if k!='contract_id'})
            or t['contract_id']!=c['contract_id'] or t['status']!='PUSHT_MIN_TRAIN_ADMITTED'
            or t['owner_thread']!='01a1425a-d16e-7612-a366-4d9ce6d6d060'
            or t['policy_mode']!='NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS'
            or t['user_CU_cap']!='NO_USER_CAP' or t['user_time_cap']!='NO_USER_CAP'):
        raise ValueError('Exact new minimal-loop source/input/resource admission required')
    for path,h in c['source_sha256'].items():
        if sha(ROOT/path)!=h:raise ValueError('Frozen source drift: '+path)
    return c


def assign_once(state):
    from colab_cli.client import Variant,Accelerator
    c=grant();owner=read(LOCAL/'OWNER.json')
    verify_owner(owner)
    intent=dict(contract_id=c['contract_id'],notebook_uuid=str(uuid.uuid4()),alias=ALIAS,
                accelerator='T4',requested_wall=time.time(),policy_mode=c['policy_mode'],
                provider_VM_lease='NOT_EXPOSED_BY_INSTALLED_SDK')
    record(LOCAL/'INTENT.json',intent)
    value=state.client.assign(uuid.UUID(intent['notebook_uuid']),variant=Variant.GPU,accelerator=Accelerator.T4,shape=None)
    record(LOCAL/'private/ASSIGNMENT_RETURN.json',value.model_dump(mode='json',by_alias=True))
    bind(state,intent,value)


def bind(state,intent,value):
    from colab_cli.client import Accelerator,Variant
    from colab_cli.state import SessionState
    matches=[a for a in state.client.list_assignments() if a.endpoint==value.endpoint]
    if len(matches)!=1 or matches[0].accelerator!=Accelerator.T4:raise ValueError('Exact response GPU is notT4')
    info=value.runtime_proxy_info
    state.store.add(SessionState(name=ALIAS,endpoint=value.endpoint,token=info.token,url=info.url,
                    token_expires_at=info.expires_at(),variant=Variant.GPU.value,
                    accelerator=Accelerator.T4.value,machine_shape=matches[0].machine_shape.name))
    record(LOCAL/'ALLOCATION.json',dict(intent,endpoint=value.endpoint,proxy_credential_expires_at=info.expires_at().timestamp()))
    print(json.dumps(dict(status='EXACT_GPU_BOUND',endpoint=value.endpoint)),flush=True)


def existing(state):
    a=read(LOCAL/'ALLOCATION.json');s=state.store.get(ALIAS)
    if s is None or s.endpoint!=a['endpoint']:raise ValueError('Own exact alias/endpoint absent')
    return a,s


def main():
    state=configure();command=sys.argv[1]
    if command=='preflight-local':
        token=json.loads((PARENT_LOCAL/'private/sdk/token.json').read_text(encoding='utf8'))
        if not token:raise ValueError('Empty SDK credential')
        current=state.store.get(ALIAS)
        if len(sys.argv)>2:verify_owner(read(Path(sys.argv[2])))
        print(json.dumps(dict(status='REAL_WSL_SDK_CONFIG_STORE_AND_WINDOWS_OWNER_PASS',existing_alias=current is not None)));return
    if command=='inventory':
        values=state.client.list_assignments()
        print(json.dumps(dict(status='READ_ONLY_TASK_SDK_CONFIGURED',assignments=[
            dict(endpoint=x.endpoint,accelerator=x.accelerator.value) for x in values])));return
    if command=='verify-final':
        import importlib.util
        c=read(PLAN/'CONTRACT.json');path=ROOT/c['transport_path']
        spec=importlib.util.spec_from_file_location('min_local_final_transport',path)
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        report=ROOT/'reports/pusht_min_train_20261021/attempt004';receipt=read(report/'FINAL_PROVIDER_RECEIPT.json')
        release=read(LOCAL/'RELEASE.json')
        if release['status']!='RELEASE_CONFIRMED':raise ValueError('Exact VM release not confirmed')
        from .windows_route_r6 import plain_session
        count=m.DriveAPI(m.ShortAuth(PARENT_LOCAL/'private/bootstrap_access.json'),session=plain_session()).verify_bytes(receipt['file_id'],receipt['sha256'],receipt['bytes'])
        if count!=receipt['bytes']:raise ValueError('Independent post-release provider length differs')
        record(report/'INDEPENDENT_FINAL_READBACK.json',dict(status='FULL_SHA_PROVIDER_READBACK_AFTER_VM_RELEASE',
            **{k:receipt[k] for k in ('file_id','sha256','bytes')},observed_wall=time.time()));return
    if command=='allocate':assign_once(state);return
    if command=='reconcile':
        from colab_cli.client import Variant,Accelerator,Assignment
        i=read(LOCAL/'INTENT.json');v=state.client._get_assignment(uuid.UUID(i['notebook_uuid']),variant=Variant.GPU,accelerator=Accelerator.T4,shape=None)
        record(LOCAL/'private/RECONCILE_RETURN.json',v.model_dump(mode='json',by_alias=True))
        if isinstance(v,Assignment) and (LOCAL/'ALLOCATION.json').exists():
            if read(LOCAL/'ALLOCATION.json')['endpoint']!=v.endpoint:raise ValueError('Same UUID returned another endpoint')
        elif isinstance(v,Assignment):bind(state,i,v)
        else:print(json.dumps(dict(status='NO_ADDITIONAL_ASSIGN_OR_GUESSED_BIND')))
        return
    a,s=existing(state)
    if command=='release':
        state.client.unassign(a['endpoint']);remaining=[x.endpoint for x in state.client.list_assignments()]
        record(LOCAL/'RELEASE.json',dict(status='RELEASE_CONFIRMED' if a['endpoint'] not in remaining else 'RELEASE_UNKNOWN',
                endpoint=a['endpoint'],observed_wall=time.time()));return
    from colab_cli.contents import ContentsClient
    client=ContentsClient(s)
    def bounded_request(method,path,params=None,json_data=None):
        from urllib.parse import quote
        import requests
        query={'authuser':'0','colab-runtime-proxy-token':s.token};query.update(params or {})
        try:
            from .windows_route_r6 import plain_session
            response=plain_session().request(method,s.url.rstrip('/')+'/api/contents/'+quote(path.strip('/'),safe='/'),
                params=query,json=json_data,timeout=(10,60))
            response.raise_for_status()
            return None if method=='DELETE' else response.json()
        except Exception as exc:raise RuntimeError('Owned Contents transport unavailable: '+type(exc).__name__) from None
    client._request=bounded_request
    if command in ('upload','download'):
        if command=='upload':client.upload(sys.argv[2],sys.argv[3])
        else:client.download(sys.argv[2],sys.argv[3])
        return
    if command=='observe':
        import requests
        present=any(x.endpoint==a['endpoint'] for x in state.client.list_assignments())
        states=[]
        if present:
            try:
                from .windows_route_r6 import plain_session
                response=plain_session().get(s.url.rstrip('/')+'/api/kernels',
                    params={'authuser':'0','colab-runtime-proxy-token':s.token},timeout=(10,30))
                response.raise_for_status();states=[x.get('execution_state','UNKNOWN') for x in response.json()]
            except Exception:states=['OBSERVATION_UNAVAILABLE']
        print(json.dumps(dict(endpoint_present=present,kernel_states=states,observed_wall=time.time())));return
    if command=='exec':
        from .windows_route_r6 import runtime as routed_runtime
        runtime=routed_runtime(s,LOCAL)
        try:
            probe=runtime.execute_code("print('PUSHT_WSS_READY_R6')",timeout=60)
            if (any(o.get('output_type')=='error' for o in probe)
                    or not any('PUSHT_WSS_READY_R6' in o.get('text','') for o in probe)):
                raise RuntimeError('Actual WSS execution probe failed; cloud payload not sent')
            record(LOCAL/'WSS_EXECUTION_PROBE.json',dict(status='ACTUAL_REMOTE_PRINT_RETURNED',
                   kernel_id=runtime.kernel_id,wall=time.time(),model_calls=0))
            record(LOCAL/'CLOUD_EXECUTE_INTENT.json',dict(kernel_id=runtime.kernel_id,
                   script_sha256=hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest(),wall=time.time(),
                   no_automatic_payload_replay=True))
            outputs=runtime.execute_code(Path(sys.argv[2]).read_text(),timeout=None,
                output_hook=lambda o: print(o.get('text',''),end='',flush=True))
            record(LOCAL/'CLOUD_EXECUTE_RETURN.json',dict(kernel_id=runtime.kernel_id,
                   error_outputs=sum(o.get('output_type')=='error' for o in outputs),wall=time.time()))
            if any(o.get('output_type')=='error' for o in outputs):raise RuntimeError('Remote minimal job failed; inspect exact outputs')
        finally:runtime.stop()
        return
    raise ValueError('Unsupported owned SDK operation')


if __name__=='__main__':main()
