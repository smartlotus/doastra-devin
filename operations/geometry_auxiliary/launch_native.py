"""Launch through the existing dispatcher with a verified native Python owner.

Windows PowerShell5 WMI wrappers exited before creating a log on this host;
the Python WMI probe succeeded. No experiment source or contract is changed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/geometry_auxiliary_baseline_20261018'
OUT=ROOT/'.runtime/geometry_auxiliary_baseline_20261018'
PYTHON=Path('C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/python.exe')
PWSH=Path('C:/Users/28389/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/powershell/pwsh.exe')


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['launch','resume','child']);parser.add_argument('--request');args=parser.parse_args()
    if args.action=='child':
        request=read(Path(args.request))
        with Path(request['log']).open('x',encoding='utf8') as log:
            log.write('Native Python wrapper entered; existing scripts/run.ps1 owns environment and module route.\n');log.flush()
            completed=subprocess.run(request['dispatcher_argv'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        Path(request['exit_receipt']).write_text(json.dumps(dict(exit_code=completed.returncode,ended_unix=time.time()))+'\n',encoding='utf8')
        raise SystemExit(completed.returncode)
    import psutil
    state=read(RUN/'BUDGET.json')
    expected='PREPARED' if args.action=='launch' else 'PAUSED'
    if state['status']!=expected or state['pending'] or state['session_open']:
        raise ValueError('Only an exact clean prepared/paused run may start')
    if (RUN/'owner.json').exists():raise ValueError('Existing owner record; inspect exact identity')
    # A retained request is not silently retried, even if the caller times out.
    active=OUT/'NATIVE_LAUNCH_REQUEST.json'
    if active.exists():raise FileExistsError('Retained native request exists; inspect, do not redispatch')
    OUT.mkdir(parents=True,exist_ok=True)
    action='run' if args.action=='launch' else 'resume'
    request=dict(contract_digest=state['contract_digest'],created_unix=time.time(),
        dispatcher_argv=[str(PWSH),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/run.ps1'),
                         'fte-module','research.geometry_auxiliary_20261018',action],
        log=str(OUT/'RUN_NATIVE.log'),exit_receipt=str(OUT/'NATIVE_EXIT.json'),
        launch_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        previous_wrapper=dict(pid=15860,observed_absent=True,worker_started=False,formal_updates=0),
        scope='Append-only launch transport identity; frozen model/data/hyperparameters/contract/entrypoint bytes unchanged')
    with active.open('x',encoding='utf8') as f:json.dump(request,f,indent=2)
    argv=[str(PYTHON),'-B',str(Path(__file__).resolve()),'child','--request',str(active)]
    cim_spec=OUT/'NATIVE_CIM_SPEC.json'
    with cim_spec.open('x',encoding='utf8') as f:json.dump(dict(command_line=subprocess.list2cmdline(argv),project_root=str(ROOT)),f,indent=2)
    result=subprocess.run([str(PWSH),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'tools/research_wait/detach.ps1'),'-Request',str(cim_spec)],capture_output=True,text=True,check=True)
    pid=int(result.stdout.strip().splitlines()[-1]);child=psutil.Process(pid)
    receipt=dict(status='NATIVE_WRAPPER_CREATED_NOT_COMPLETION',pid=pid,created=child.create_time(),request=str(active),log=request['log'])
    with (OUT/'NATIVE_DISPATCH.json').open('x',encoding='utf8') as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt))


if __name__=='__main__':main()
