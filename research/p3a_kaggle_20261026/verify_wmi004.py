"""Exactly one original-WMI launch; observe <=30s; no retries or cleanup kills."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
from .win_identity004 import identity
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'research/p3a_kaggle_20261026';OUT=ROOT/'reports/p3a_kaggle_20261026/wmi004'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,v):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(v,f,indent=2)
def stamp():return datetime.now(timezone.utc).isoformat()
def main():
    OUT.mkdir(exist_ok=False)
    scripts=OUT/'isolated/scripts';scripts.mkdir(parents=True)
    base=sha(ROOT/'scripts/fte_detached_worker.ps1')
    assert base=='873e9a47e231cbba6bc4d657708868e0860ea9c84f5e869dd62ce906c25d31a4'
    assert sha(ROOT/'scripts/fte_detach.ps1')=='61c599ae97cac569f36f6668d86933b738574fb77f86dbaacbd601fa3d9981f7'
    assert sha(SRC/'fte_detached_worker_candidate003.ps1')=='30224c4fbd4165283e5b2755b660e6fb69db9091a337178c47b50b5806c6035e'
    (scripts/'fte_detach.ps1').write_bytes((ROOT/'scripts/fte_detach.ps1').read_bytes())
    (scripts/'fte_detached_worker.ps1').write_bytes((SRC/'fte_detached_worker_candidate003.ps1').read_bytes())
    def literal(p):return "'"+str(p).replace("'","''")+"'"
    entry="param([string]$Command, [Parameter(ValueFromRemainingArguments=$true)][string[]]$Rest)\n$ErrorActionPreference='Stop'\nif ($Command -ne 'fte-module' -or $Rest.Count -ne 2 -or $Rest[0] -ne 'fixture.p3a.lifetime' -or $Rest[1] -ne 'observe') { throw 'Only fixed CPU fixture admitted' }\n& "+literal(sys.executable)+" -u -B "+literal(SRC/'lifetime_worker004.py')+"\nexit $LASTEXITCODE\n"
    (scripts/'run.ps1').write_text(entry,encoding='utf-8-sig')
    req=OUT/'REQUEST.json'
    save('REQUEST.json',{'module':'fixture.p3a.lifetime','args':['observe'],'log':str(OUT/'helper-entry.log')})
    save('SCOPE.json',{'authority':'Root explicit one finite real-WMI CPU lifecycle fixture request','max_observation_s':30,'worker_duration_s':8,'attempts':1,'no_retries':True,'scientific_calls':0,'candidate_sha256':sha(scripts/'fte_detached_worker.ps1'),'detacher_sha256':sha(scripts/'fte_detach.ps1'),'shared_base_sha256':base,'started_utc':stamp()})
    began=time.monotonic();deadline=began+30
    def remaining():return max(.01,deadline-time.monotonic())
    cmd=['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(scripts/'fte_detach.ps1'),'-Request',str(req)]
    parent=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    parent_identity=identity(parent.pid)
    try:
        stdout,stderr=parent.communicate(timeout=min(10,remaining()))
        save('PARENT_EXIT.json',{'identity':parent_identity,'command':cmd,'exit_code':parent.returncode,'observed_utc':stamp(),'stdout':stdout,'stderr':stderr})
        if parent.returncode!=0:
            save('RESULT.json',{'status':'WMI_DISPATCH_FAILED_NO_RETRY','elapsed_s':time.monotonic()-began,'exact_error':stderr,'worker_acceptance':False,'wmi_returncode':parent.returncode});return
        helper_pid=int(stdout.strip());save('WMI_PID.json',{'pid':helper_pid,'note':'Creation reply only, not acceptance','observed_utc':stamp()})
        while not (OUT/'WORKER_STARTED.json').exists() and time.monotonic()<deadline-1:time.sleep(.2)
        if not (OUT/'WORKER_STARTED.json').exists():
            save('RESULT.json',{'status':'NO_WORKER_ACCEPTANCE_WITHIN_WINDOW','elapsed_s':time.monotonic()-began,'helper':identity(helper_pid),'historical_root_cause':'UNKNOWN'});return
        started=json.loads((OUT/'WORKER_STARTED.json').read_text()); worker=started['identity'];wpid=worker['pid']
        helper_live=identity(helper_pid);worker_live=identity(wpid)
        query=f"Get-CimInstance Win32_Process -Filter 'ProcessId = {helper_pid} OR ProcessId = {wpid}' | Select-Object ProcessId,ParentProcessId,CreationDate,ExecutablePath,CommandLine | ConvertTo-Json -Depth 4"
        q=subprocess.run(['powershell.exe','-NoProfile','-Command',query],capture_output=True,text=True,timeout=min(5,remaining()))
        save('AFTER_PARENT_EXIT.json',{'observed_utc':stamp(),'parent_poll':parent.poll(),'parent_identity':parent_identity,'helper':helper_live,'worker':worker_live,'worker_receipt':started,'cim_returncode':q.returncode,'cim_stdout':q.stdout,'cim_stderr':q.stderr})
        assert parent.poll()==0 and helper_live.get('exit_code')==259 and worker_live.get('exit_code')==259
        assert worker_live['creation_filetime_100ns']==worker['creation_filetime_100ns']
        assert str(SRC/'lifetime_worker004.py') in q.stdout and str(scripts/'fte_detached_worker.ps1') in q.stdout,'Missing actual command identity'
        while time.monotonic()<deadline-1:
            if (OUT/'WORKER_FINISHED.json').exists() and list(OUT.glob('REQUEST.json.bootstrap.*.exit.json')):break
            time.sleep(.2)
        finished=json.loads((OUT/'WORKER_FINISHED.json').read_text());receipt=json.loads(next(OUT.glob('REQUEST.json.bootstrap.*.exit.json')).read_text())
        # Short bounded wait for the helper itself to leave after its exit receipt.
        while time.monotonic()<deadline-1 and identity(helper_pid).get('exit_code')==259:time.sleep(.1)
        final_h=identity(helper_pid);final_w=identity(wpid)
        logs=(OUT/'WORKER_HEARTBEAT.jsonl').read_text().splitlines()
        assert len(logs)==8 and receipt['details']['exit_code']==0
        assert final_h.get('exit_code')!=259 and final_w.get('exit_code')!=259
        save('RESULT.json',{'status':'PASS_REAL_WMI_FINITE_CPU_LIFECYCLE','observed_utc':stamp(),'elapsed_s':time.monotonic()-began,'parent_exit_code':parent.returncode,'helper_pid':helper_pid,'helper_identity_after_parent_exit':helper_live,'worker_identity_after_parent_exit':worker_live,'helper_final':final_h,'worker_final':final_w,'worker_finished':finished,'helper_exit_receipt':receipt,'persistent_log_lines':len(logs),'helper_entry_log_bytes':(OUT/'helper-entry.log').stat().st_size,'shared_helper_unchanged':sha(ROOT/'scripts/fte_detached_worker.ps1')==base,'historical_root_cause':'UNKNOWN','producer_calls':0,'scientific_launch_ready':False})
    except Exception as e:
        save('RESULT.json',{'status':'NOT_ACCEPTED_NO_RETRY','error':repr(e),'elapsed_s':time.monotonic()-began,'parent_poll':parent.poll(),'worker_expected_to_self_exit_after_s':8,'historical_root_cause':'UNKNOWN'})
    print((OUT/'RESULT.json').read_text())

if __name__=='__main__':main()
