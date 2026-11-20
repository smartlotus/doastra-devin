"""Named outcome-feedback qualification controls; native detached owner and read-only monitor."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/outcome_resource_measurement_20261018'
OUT=ROOT/'.runtime/outcome_resource_measurement_20261018'
PYTHON=Path('C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/python.exe')
PWSH=Path('C:/Users/28389/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/powershell/pwsh.exe')
MODULE='research.outcome_resource_20261018.measurement'


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def command(action):return [str(PWSH),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/run.ps1'),'fte-module',MODULE,action]


def status():
    import psutil
    state=read(RUN/'STATUS.json') if (RUN/'STATUS.json').exists() else (read(RUN/'BUDGET.json') if (RUN/'BUDGET.json').exists() else {'status':'NOT_PREPARED'})
    owner=read(RUN/'owner.json') if (RUN/'owner.json').exists() else None
    alive=bool(owner and psutil.pid_exists(owner['pid']) and abs(psutil.Process(owner['pid']).create_time()-owner['created'])<.01)
    print(json.dumps(dict(run=str(RUN),observed_unix=time.time(),worker=owner,live=alive,state=state),indent=2))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','launch','resume','pause','status','monitor','child']);parser.add_argument('--request');args=parser.parse_args()
    if args.action=='child':
        request=read(Path(args.request))
        with Path(request['log']).open('x',encoding='utf8') as log:
            log.write('Native wrapper entered; scripts/run.ps1 configures the project-contained runtime.\n');log.flush()
            p=subprocess.run(request['dispatcher_argv'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        Path(request['exit_receipt']).write_text(json.dumps(dict(exit_code=p.returncode,ended_unix=time.time()))+'\n',encoding='utf8')
        raise SystemExit(p.returncode)
    if args.action=='status':status();return
    if args.action=='monitor':
        import msvcrt
        while True:
            status()
            for _ in range(50):
                if msvcrt.kbhit():
                    key=msvcrt.getwch()
                    if key in ('\x00','\xe0'):
                        if msvcrt.kbhit():msvcrt.getwch()
                    elif key.lower()=='q':return
                time.sleep(.1)
    if args.action=='resume':
        import psutil
        state=read(RUN/'BUDGET.json');owner=read(RUN/'owner.json')
        if state['status']!='PAUSED_LIVE' or not psutil.pid_exists(owner['pid']) or abs(psutil.Process(owner['pid']).create_time()-owner['created'])>.01:
            raise ValueError('Resume requires the exact live paused worker; no crash replay')
        with (RUN/'RESUME').open('x',encoding='utf8') as f:json.dump(dict(worker=owner,requested_unix=time.time()),f)
        print('Resume request delivered to retained live worker');return
    if args.action in ('prepare','pause'):
        raise SystemExit(subprocess.run(command('prepare' if args.action=='prepare' else args.action),cwd=ROOT).returncode)
    import psutil
    raw=(RUN/'BUDGET.json').read_bytes();state=json.loads(raw)
    expected='PREPARED' if args.action=='launch' else 'PAUSED'
    if state['status']!=expected or state['pending'] or state['session_open'] or (RUN/'owner.json').exists():
        raise ValueError('Exact clean prepared/paused state, no owner/UNKNOWN required')
    key=args.action+'_'+hashlib.sha256(raw).hexdigest()[:16];OUT.mkdir(parents=True,exist_ok=True)
    request=OUT/f'{key}.json'
    values=dict(contract_digest=state['contract_digest'],paused_or_prepared_budget_sha256=hashlib.sha256(raw).hexdigest(),
        dispatcher_argv=command('run' if args.action=='launch' else 'resume'),log=str(OUT/f'{key}.log'),exit_receipt=str(OUT/f'{key}_EXIT.json'))
    with request.open('x',encoding='utf8') as f:json.dump(values,f,indent=2)
    spec=OUT/f'{key}_CIM.json'
    argv=[str(PYTHON),'-u','-B',str(Path(__file__).resolve()),'child','--request',str(request)]
    with spec.open('x',encoding='utf8') as f:json.dump(dict(command_line=subprocess.list2cmdline(argv),project_root=str(ROOT)),f)
    p=subprocess.run([str(PWSH),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'tools/research_wait/detach.ps1'),'-Request',str(spec)],capture_output=True,text=True,check=True)
    pid=int(p.stdout.strip().splitlines()[-1]);process=psutil.Process(pid)
    receipt=dict(status='WRAPPER_CREATED_NOT_COMPLETION',pid=pid,created=process.create_time(),run=str(RUN),request=str(request),log=values['log'])
    with (OUT/f'{key}_DISPATCH.json').open('x',encoding='utf8') as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt))


if __name__=='__main__':main()
