"""Read-only reconciliation of the sole wmi004 attempt; never dispatches."""
import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
from .win_identity004 import identity
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/p3a_kaggle_20261026/wmi004'
def read(n):return json.loads((OUT/n).read_text(encoding='utf-8-sig'))
def main():
    prior=read('RESULT.json'); live=read('AFTER_PARENT_EXIT.json'); parent=read('PARENT_EXIT.json'); end=read('WORKER_FINISHED.json'); scope=read('SCOPE.json')
    rows={r['ProcessId']:r for r in json.loads(live['cim_stdout'])}
    hp=live['helper']['pid'];wp=live['worker']['pid']
    assert prior['status']=='NOT_ACCEPTED_NO_RETRY' and 'Missing actual command identity' in prior['error']
    assert str(OUT/'isolated/scripts/fte_detached_worker.ps1') in rows[hp]['CommandLine']
    assert str(ROOT/'research/p3a_kaggle_20261026/lifetime_worker004.py') in rows[wp]['CommandLine']
    assert str(OUT/'REQUEST.json') in rows[hp]['CommandLine']
    assert rows[wp]['ParentProcessId']==hp
    for pid,item in [(hp,live['helper']),(wp,live['worker'])]:
        cim_ms=int(rows[pid]['CreationDate'].split('(')[1].split(')')[0])
        filetime_ms=item['creation_filetime_100ns']//10000-11644473600000
        assert cim_ms==filetime_ms,(pid,cim_ms,filetime_ms)
    assert parent['exit_code']==0 and live['parent_poll']==0
    assert live['helper']['exit_code']==259 and live['worker']['exit_code']==259
    assert end['identity']['creation_filetime_100ns']==live['worker']['creation_filetime_100ns']
    ticks=[json.loads(s) for s in (OUT/'WORKER_HEARTBEAT.jsonl').read_text().splitlines()]
    assert [t['index'] for t in ticks]==list(range(8))
    assert all(t['pid']==wp and t['creation_filetime_100ns']==live['worker']['creation_filetime_100ns'] for t in ticks)
    terminal=json.loads(next(OUT.glob('REQUEST.json.bootstrap.*.exit.json')).read_text())
    assert terminal['identity']['pid']==hp and terminal['details']['exit_code']==0
    duration=(datetime.fromisoformat(terminal['observed_utc'].replace('Z','+00:00'))-datetime.fromisoformat(scope['started_utc'])).total_seconds()
    assert 0<duration<30 and 8<=end['elapsed_s']<30
    final={str(hp):identity(hp),str(wp):identity(wp)}
    for pid,state in final.items():
        # PID reuse is distinct from the admitted identity.
        prior_identity=live['helper'] if int(pid)==hp else live['worker']
        assert not(state.get('exists') and state.get('creation_filetime_100ns')==prior_identity['creation_filetime_100ns'] and state.get('exit_code')==259)
    log=(OUT/'helper-entry.log').read_text(encoding='utf-16')
    assert len(log.splitlines())==8
    result={'status':'PASS_SAVED_REAL_WMI_FINITE_CPU_EVIDENCE','observed_utc':datetime.now(timezone.utc).isoformat(),'attempts':1,'new_dispatches_during_reconciliation':0,'original_verifier_failure_preserved':prior,'cause_of_verifier_failure':'Compared unparsed JSON escaped command text with native path; parsing existing CIM JSON resolves comparison','parent_launch_identity':parent['identity'],'parent_actual_exit_code':0,'helper_identity_after_parent_exit':live['helper'],'worker_identity_after_parent_exit':live['worker'],'actual_commands':rows,'worker_elapsed_s':end['elapsed_s'],'scope_to_helper_exit_receipt_s':duration,'worker_exit_code_as_observed_by_helper':0,'final_readonly_process_snapshot':final,'durable_worker_ticks':8,'persistent_redirected_log_lines':8,'shared_helper_unchanged':hashlib.sha256((ROOT/'scripts/fte_detached_worker.ps1').read_bytes()).hexdigest()==scope['shared_base_sha256'],'wmi_window_style':0,'historical_root_cause':'UNKNOWN','old_producer_calls':0,'native_calls':0,'cloud_calls':0,'scientific_launch_ready':False}
    with (OUT/'RECONCILIATION.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    files=[p for p in OUT.rglob('*') if p.is_file()]
    files += [ROOT/'research/p3a_kaggle_20261026'/n for n in ['win_identity004.py','lifetime_worker004.py','verify_wmi004.py','reconcile_wmi004.py']]
    with (OUT/'FILE_SHA256.json').open('x',encoding='utf8') as f:json.dump({p.relative_to(ROOT).as_posix():{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files},f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k in ['status','attempts','worker_elapsed_s','scope_to_helper_exit_receipt_s','final_readonly_process_snapshot','shared_helper_unchanged']},indent=2))
if __name__=='__main__':main()
