"""Resume only an explicitly clean paused baseline through the qualified launcher."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
import psutil

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/geometry_auxiliary_baseline_20261018'
OUT=ROOT/'.runtime/geometry_auxiliary_baseline_20261018'
PYTHON=Path('C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/python.exe')
PWSH=Path('C:/Users/28389/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/powershell/pwsh.exe')


def main():
    raw=(RUN/'BUDGET.json').read_bytes();state=json.loads(raw)
    if state['status']!='PAUSED' or state['pending'] or state['session_open'] or (RUN/'owner.json').exists():
        raise ValueError('Exact clean PAUSED state and no owner record required')
    identity=hashlib.sha256(raw).hexdigest()[:16]
    request_path=OUT/f'resume_{identity}.json'
    request=dict(contract_digest=state['contract_digest'],created_unix=time.time(),
        paused_budget_sha256=hashlib.sha256(raw).hexdigest(),
        dispatcher_argv=[str(PWSH),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/run.ps1'),
                         'fte-module','research.geometry_auxiliary_20261018','resume'],
        log=str(OUT/f'Resume_{identity}.log'),exit_receipt=str(OUT/f'Resume_{identity}_EXIT.json'))
    with request_path.open('x',encoding='utf8') as f:json.dump(request,f,indent=2)
    argv=[str(PYTHON),'-B',str(Path(__file__).with_name('launch_native.py')),'child','--request',str(request_path)]
    spec=OUT/f'resume_{identity}_CIM.json'
    with spec.open('x',encoding='utf8') as f:json.dump(dict(command_line=subprocess.list2cmdline(argv),project_root=str(ROOT)),f)
    p=subprocess.run([str(PWSH),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'tools/research_wait/detach.ps1'),'-Request',str(spec)],capture_output=True,text=True,check=True)
    pid=int(p.stdout.strip().splitlines()[-1]);process=psutil.Process(pid)
    receipt=dict(status='RESUME_WRAPPER_CREATED_NOT_COMPLETION',pid=pid,created=process.create_time(),request=str(request_path))
    with (OUT/f'resume_{identity}_DISPATCH.json').open('x',encoding='utf8') as f:json.dump(receipt,f)
    print(json.dumps(receipt))


if __name__=='__main__':main()
