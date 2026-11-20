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
LOCAL=PARENT_LOCAL/'attempt002'
PLAN=ROOT/'plans/pusht_min_train_20261021'
ALIAS='pusht-mainline-min-act-t4-20261022-a2'


def configure():
    if sys.platform!='linux':raise ValueError('Existing project WSL SDK runtime required')
    private=PARENT_LOCAL/'private/sdk';private.mkdir(parents=True,exist_ok=True);os.umask(0o077)
    token=private/'token.json'
    if not token.exists():
        with token.open('xb') as out:out.write((ROOT/'.runtime/colab_cli_20261020/private/token.json').read_bytes())
    json.loads(token.read_text(encoding='utf8'))  # Fail before any implicit interactive login on unreadable credentials.
    import colab_cli.auth as auth
    import colab_cli.common as common
    from colab_cli.history import HistoryLogger
    from colab_cli.state import SettingsStore,Settings
    auth._run_remote_flow=lambda *args,**kwargs: (_ for _ in ()).throw(RuntimeError('Existing SDK credential unavailable; explicit auth-owner repair required, no implicit login'))
    auth.TOKEN_CONFIG_PATH=str(token);common.state.config_path=str(private/'sessions.json')
    common.state._settings_store=SettingsStore(str(private/'settings.json'))
    if not (private/'settings.json').exists():common.state._settings_store.save(Settings(enable_update_check=False))
    common.state._history=HistoryLogger(str(private/'history'))
    return common.state


def verify_owner(owner):
    from scripts.colab_cli_20261020.m2_v4.owner_identity import identity
    if 'creation_epoch' not in owner:
        if any(owner.get(k)!=v for k,v in identity(owner['pid']).items()):raise ValueError('Exact Linux owner changed')
        return
    import subprocess
    pid=int(owner['pid'])
    command="$p=Get-CimInstance Win32_Process -Filter 'ProcessId="+str(pid)+"'; if($null -eq $p){exit 3}; @{pid=$p.ProcessId;creation_epoch=($p.CreationDate.ToUniversalTime().ToFileTimeUtc()/10000000.0-11644473600)} | ConvertTo-Json"
    observed=subprocess.run(['powershell.exe','-NoProfile','-Command',command],capture_output=True,text=True,check=True)
    value=json.loads(observed.stdout)
    if value['pid']!=pid or abs(value['creation_epoch']-owner['creation_epoch'])>0.00001:
        raise ValueError('Exact Windows owner creation identity changed')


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
        report=ROOT/'reports/pusht_min_train_20261021/attempt002';receipt=read(report/'FINAL_PROVIDER_RECEIPT.json')
        release=read(LOCAL/'RELEASE.json')
        if release['status']!='RELEASE_CONFIRMED':raise ValueError('Exact VM release not confirmed')
        count=m.DriveAPI(m.LocalAuth()).verify_bytes(receipt['file_id'],receipt['sha256'],receipt['bytes'])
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
            response=requests.request(method,s.url.rstrip('/')+'/api/contents/'+quote(path.strip('/'),safe='/'),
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
                response=requests.get(s.url.rstrip('/')+'/api/kernels',
                    params={'authuser':'0','colab-runtime-proxy-token':s.token},timeout=(10,30))
                response.raise_for_status();states=[x.get('execution_state','UNKNOWN') for x in response.json()]
            except Exception:states=['OBSERVATION_UNAVAILABLE']
        print(json.dumps(dict(endpoint_present=present,kernel_states=states,observed_wall=time.time())));return
    if command=='exec':
        from colab_cli.runtime import ColabRuntime
        runtime=ColabRuntime(s.url,s.token)
        try:
            outputs=runtime.execute_code(Path(sys.argv[2]).read_text(),timeout=None,
                output_hook=lambda o: print(o.get('text',''),end='',flush=True))
            if any(o.get('output_type')=='error' for o in outputs):raise RuntimeError('Remote minimal job failed; inspect exact outputs')
        finally:runtime.stop()
        return
    raise ValueError('Unsupported owned SDK operation')


if __name__=='__main__':main()
