"""Same pipeline's passive Contents observation, raw audit and release request.

No kernel execution, model call, allocation or endpoint stop occurs here.
The original deadline controller is the only VM release executor.
"""
from pathlib import Path
import base64
import hashlib
import importlib.util
import json
import os
import signal
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/branch3_can_r2_20261020/can_min_path_diag_v2'
REMOTE='/content/doastra_can_can_min_path_diag_v2'
SESSION='doastra-can-min-path-diag-v2-20261021'


def write(path,value,replace=False):
    raw=(json.dumps(value,indent=2)+'\n').encode()
    if replace:
        temp=path.with_suffix('.tmp');temp.write_bytes(raw);os.replace(temp,path)
    else:
        with path.open('xb') as f:f.write(raw)


def audit_archive(path,receipt):
    if path.stat().st_size!=receipt['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest()!=receipt['sha256']:raise ValueError('Downloaded final bytes differ')
    with tarfile.open(path) as t:
        members=t.getmembers()
        if len({x.name for x in members})!=len(members) or any(not x.isfile() or Path(x.name).is_absolute() or '..' in Path(x.name).parts for x in members):raise ValueError('Unsafe evidence archive')
        manifest=json.load(t.extractfile('EVIDENCE_MANIFEST.json'))
        if set(manifest)!={x.name for x in members}-{'EVIDENCE_MANIFEST.json'}:raise ValueError('Evidence membership differs')
        for name,row in manifest.items():
            h=hashlib.sha256();size=0
            with t.extractfile(name) as f:
                for block in iter(lambda:f.read(1024**2),b''):h.update(block);size+=len(block)
            if size!=row['bytes'] or h.hexdigest()!=row['sha256']:raise ValueError('Evidence member differs: '+name)
    return dict(status='FINAL_ARCHIVE_AND_EVERY_MEMBER_BYTE_VERIFIED',bytes=path.stat().st_size,sha256=receipt['sha256'],files=len(manifest))


def main():
    if sys.platform!='linux':raise RuntimeError('Use existing WSL official CLI runtime')
    # Reuse exactly the existing owned official client configuration, not a new
    # auth provider or a second runtime connection/controller.
    sys.argv=['cli.py','--can-min-path-diag-v2','status']
    spec=importlib.util.spec_from_file_location('can_owned_cli',ROOT/'extensions/can_r2/min_path_cli_v2.py');cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
    state=cli.configure()
    b=json.loads((REPORT/'CPU_BINDING.json').read_text())
    from extensions.can_r2.min_path_policy import actual_boundaries
    boundaries=actual_boundaries(json.loads((REPORT/'ALLOCATION_REQUEST.json').read_text()),b);hard=boundaries['hard_deadline_epoch'];end=boundaries['sync_deadline_epoch']
    if time.time()>=end:raise TimeoutError('Original observer operation deadline passed')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Original observer operation deadline')))
    signal.setitimer(signal.ITIMER_REAL,end-time.time())
    from extensions.can_r2.c4_read_budget_r2 import bind_read_budget
    from colab_cli.contents import ContentsClient
    import requests
    original_request=requests.request
    bounded_request=bind_read_budget(original_request,hard,operation_deadline=end)
    requests.request=bounded_request
    original_session_request=requests.sessions.Session.request
    bounded_session_request=bind_read_budget(original_session_request,hard,operation_deadline=end)
    requests.sessions.Session.request=bounded_session_request
    if b['session']!=SESSION or b['owner_chat']!=cli.OWNER:raise ValueError('Wrong observer owner')
    cache={};errors=0
    while time.time()<end and not (REPORT/'RELEASE_COMMAND.json').exists():
        try:
            session=state.get_session(SESSION)
            if session.endpoint!=b['endpoint']:raise ValueError('Wrong actual endpoint')
            assignments=state.client.list_assignments()
            if session.endpoint not in [a.endpoint for a in assignments]:raise RuntimeError('Endpoint absent; no restart')
            cli.invocation=REPORT/('CONTENTS_OBSERVATION_'+str(time.time_ns()));cli.invocation.mkdir()
            cli.owned_dns(session,assignments)
            contents=ContentsClient(session)
            listing=contents.list_dir(REMOTE);names={x['name'] for x in listing.get('content',[])}
            wanted=['SUPERVISOR_STARTED.json','STORAGE_PROBE.json','SOURCE_DRIVE_RECEIPT.json','ENVIRONMENT_RESTORED.json','SUPERVISOR_RESULT.json','final_LOCAL_EVIDENCE.json','final_DRIVE_RECEIPT.json','PERSISTENCE_RESULT.json','OWNER_EXIT.json']
            wanted += ['native_OWNER.json','native_EXIT.json','NATIVE_RESULT.json','NATIVE_LOCALITY_EXIT.json','small_final_LOCAL_EVIDENCE.json','FULL_MEMBER_INDEX.json']
            # Fetch newly listed immutable native terminal metadata too.
            for name in wanted:
                if name not in names or name in cache:continue
                data=contents._request('GET',REMOTE+'/'+name,params={'content':'1'})
                raw=base64.b64decode(data['content']) if data.get('format')=='base64' else str(data['content']).encode()
                try:value=json.loads(raw)
                except json.JSONDecodeError:continue
                cache[name]=value;write(REPORT/('CLOUD_'+name),value)
            phase=None
            if 'native_OWNER.json' in cache and 'native_EXIT.json' not in cache:
                try:
                    data=contents._request('GET',REMOTE+'/run/CURRENT_UNIT.json',params={'content':'1'})
                    raw=base64.b64decode(data['content']) if data.get('format')=='base64' else str(data['content']).encode()
                    if len(raw)>1024**2:raise ValueError('Native progress size cap')
                    phase=json.loads(raw)
                except FileNotFoundError:pass
            write(REPORT/'LOCAL_RUNTIME_STATUS.json',dict(observed_epoch=time.time(),endpoint=b['endpoint'],read_only_remote_contents=True,metadata=cache,last_phase=phase,errors=errors),replace=True)
            terminal=cache.get('OWNER_EXIT.json')
            if terminal and terminal.get('no_more_native'):
                receipt=cache.get('small_final_LOCAL_EVIDENCE.json')
                if receipt is None:time.sleep(2);continue
                verification=None
                if receipt is not None:
                    local=ROOT/'.runtime/can_can_min_path_diag_v2_final_evidence.tar'
                    contents.download(REMOTE+'/small_final.tar',str(local))
                    verification=audit_archive(local,receipt)
                    write(REPORT/'RAW_FINAL_VERIFICATION.json',verification)
                reason=dict(status='REMOTE_NATIVE_TERMINAL_CAPTURED_CLOSEOUT',epoch=time.time(),endpoint=b['endpoint'],owner_exit=terminal,final_receipt=cache.get('final_DRIVE_RECEIPT.json'),small_receipt=receipt,raw_verification=verification,full_raw_local_verification=False,persistence=cache.get('PERSISTENCE_RESULT.json'),own_fee='UNKNOWN',no_more_native=True)
                try:write(REPORT/'RELEASE_READY.json',reason)
                except FileExistsError:pass
                return
        except BaseException as exc:
            errors+=1
            write(REPORT/('OBSERVATION_ERROR_'+str(time.time_ns())+'.json'),dict(epoch=time.time(),type=type(exc).__name__,error=cli.redact(str(exc)),no_replay=True))
            if errors>=3 and cache.get('OWNER_EXIT.json',{}).get('no_more_native'):
                try:write(REPORT/'RELEASE_READY.json',dict(status='REMOTE_TERMINAL_LOCAL_CAPTURE_INCOMPLETE',epoch=time.time(),terminal=cache['OWNER_EXIT.json'],local_error_count=errors,no_replay=True))
                except FileExistsError:pass
                return
        time.sleep(20)
    write(REPORT/'CLOSEOUT_OBSERVATION_DEADLINE.json',dict(epoch=time.time(),no_replay=True,last_metadata=cache,release='Existing independent deadline controller handles exact bound endpoint'))


if __name__=='__main__':main()
