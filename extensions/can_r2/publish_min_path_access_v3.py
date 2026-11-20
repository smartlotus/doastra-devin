"""Publish one full-lease access-only slot; never uploads refresh credentials."""
from pathlib import Path
import base64
import hashlib
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from extensions.can_r2.publication_evidence_r2 import record_exception,mark_phase,phase_info
PUBLISHER_STARTED=time.time()
REPORT=ROOT/'reports/branch3_can_r2_20261020/can_min_path_diag_v3'
SESSION='doastra-can-min-path-diag-v3-20261021'
REMOTE='/content/.doastra_private/can_can_min_path_diag_v3/access_only.json'


def credential(path,minimum):
    path=Path(path)
    if path.stat().st_size>16384:raise ValueError('Bounded access-only input required')
    raw=path.read_bytes();v=json.loads(raw)
    if set(v)!={'access_token','expires_at_epoch','scopes'}:raise ValueError('Master credentials must stay local')
    if type(v['expires_at_epoch']) not in (int,float) or not math.isfinite(v['expires_at_epoch']):raise ValueError('Finite access-only expiry required')
    required={'https://www.googleapis.com/auth/drive.readonly','https://www.googleapis.com/auth/drive.file'}
    if not isinstance(v['access_token'],str) or not v['access_token'] or not isinstance(v['scopes'],list) or not required<=set(v['scopes']) or v['expires_at_epoch']<=minimum:raise ValueError('Full finite lease credential coverage required')
    return raw,v['expires_at_epoch']


def publish(contents,run_atomic,source,endpoint,hard_deadline):
    mark_phase(REPORT,'CREDENTIAL_VALIDATION')
    raw,expiry=credential(source,min(hard_deadline,time.time()+110));expected=hashlib.sha256(raw).hexdigest()
    staged=REMOTE+'.candidate'
    mark_phase(REPORT,'CANDIDATE_UPLOAD_PENDING')
    contents.upload(str(source),staged)
    def get(path):
        result=contents._request('GET',path,params={'content':'1'})
        return base64.b64decode(result['content']) if result.get('format')=='base64' else str(result['content']).encode()
    mark_phase(REPORT,'CANDIDATE_READBACK_PENDING')
    if hashlib.sha256(get(staged)).hexdigest()!=expected:raise ValueError('Candidate credential readback differs')
    code="from pathlib import Path\nimport hashlib,os\np=Path("+repr(staged)+");q=Path("+repr(REMOTE)+")\nassert hashlib.sha256(p.read_bytes()).hexdigest()=="+repr(expected)+"\nos.chmod(p,0o600);os.replace(p,q)\nprint('PRIVATE_ACCESS_SLOT_ATOMICALLY_PUBLISHED')\n"
    mark_phase(REPORT,'CANDIDATE_READBACK_CONFIRMED',candidate_confirmed=True)
    mark_phase(REPORT,'ACTIVE_SWITCH_PENDING',candidate_confirmed=True,active_requested=True)
    run_atomic(code)
    mark_phase(REPORT,'ACTIVE_SWITCH_COMMAND_RETURNED',candidate_confirmed=True,active_requested=True)
    mark_phase(REPORT,'ACTIVE_READBACK_PENDING',candidate_confirmed=True,active_requested=True)
    if hashlib.sha256(get(REMOTE)).hexdigest()!=expected:raise ValueError('Published private credential readback differs')
    mark_phase(REPORT,'ACTIVE_AND_READBACK_CONFIRMED',candidate_confirmed=True,active_requested=True,active_confirmed=True)
    return dict(activation_transport='NESTED_CLI_KERNEL_EXEC_UNCHANGED',endpoint=endpoint,remote_sha256=expected,verified_readback=True,atomic_publication=True,expires_at_epoch=expiry,contains_refresh_token=False)


def main():
    if sys.platform!='linux':raise RuntimeError('Use the existing WSL client')
    source=(ROOT/sys.argv[1]).resolve();source.relative_to((ROOT/'.runtime/drive_transport_20261021/private/short').resolve())
    binding=json.loads((REPORT/'CPU_BINDING.json').read_text())
    from extensions.can_r2.min_path_policy import actual_boundaries
    deadline=actual_boundaries(json.loads((REPORT/'ALLOCATION_REQUEST.json').read_text()),binding)['hard_deadline_epoch']
    if time.time()>=deadline:raise TimeoutError('Original hard deadline before private publication')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Private publication deadline')));signal.setitimer(signal.ITIMER_REAL,min(110,deadline-time.time()))
    sys.argv=['cli.py','--can-min-path-diag-v3','status']
    spec=importlib.util.spec_from_file_location('can_publication_cli',ROOT/'extensions/can_r2/min_path_cli_v3.py');cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
    state=cli.configure()
    import requests
    original=requests.sessions.Session.request
    from extensions.can_r2.c4_read_budget_r2 import bind_read_budget
    bounded=bind_read_budget(original,deadline,operation_deadline=min(time.time()+110,deadline))
    requests.sessions.Session.request=bounded
    session=state.get_session(SESSION)
    if session.endpoint!=binding['endpoint']:raise ValueError('Wrong publisher endpoint')
    cli.invocation=REPORT/('PUBLICATION_'+str(time.time_ns()));cli.invocation.mkdir()
    cli.owned_dns(session,state.client.list_assignments())
    from colab_cli.contents import ContentsClient
    contents=ContentsClient(session)
    def atomic(code):
        private=ROOT/'.runtime/can_can_min_path_diag_v3_transport/private';private.mkdir(parents=True,exist_ok=True);os.chmod(private,0o700)
        p=private/('publish_'+str(time.time_ns())+'.py');p.open('x').write(code);os.chmod(p,0o600)
        args=[sys.executable,'-B',str(ROOT/'extensions/can_r2/min_path_cli_v3.py'),'--can-min-path-diag-v3','exec','-s',SESSION,'-f',p.relative_to(ROOT).as_posix()]
        started=time.time()
        try:subprocess.run(args,cwd=ROOT,capture_output=True,text=True,timeout=min(35,deadline-time.time()),check=True)
        except BaseException as error:
            record_exception(REPORT,'ATOMIC_ACTIVATION',error,started)
            raise
    receipt=publish(contents,atomic,source,binding['endpoint'],deadline)
    print(json.dumps(receipt))


if __name__=='__main__':
    try:main()
    except BaseException as error:
        record_exception(REPORT,'PUBLISHER_TERMINAL',error,PUBLISHER_STARTED)
        print(json.dumps(dict(status='PRIVATE_ACCESS_UNCONFIRMED',error_type=type(error).__name__,**phase_info(REPORT))));sys.exit(1)
