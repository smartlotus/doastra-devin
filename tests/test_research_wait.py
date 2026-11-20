"""Observer qualification with owned dummy processes, no models or simulation."""
from pathlib import Path
import importlib.util
import json
import os
import subprocess
import sys
import time
import uuid

import psutil
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/research_wait/observe.py"
SPEC = importlib.util.spec_from_file_location("research_observer", SCRIPT)
M = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)
DIGEST = "a" * 64

PRODUCER = r'''
from pathlib import Path
import os,sys,json,time,psutil
p=Path(sys.argv[1]); seconds=float(sys.argv[2]); mode=sys.argv[3]
def put(n,v):
 t=p/(n+'.tmp');t.write_text(json.dumps(v),encoding='utf-8');os.replace(t,p/n)
put('MANIFEST.json',dict(contract_digest='a'*64))
put('PIPELINE_STATE.json',dict(status='RUNNING',contract_digest='a'*64))
put('budget_ledger.json',dict(session_open=True,contract_digest='a'*64,spent_seconds=0))
put('owner.json',dict(pid=os.getpid(),created=psutil.Process().create_time()))
time.sleep(seconds)
if mode=='unexpected':sys.exit(7)
status={'complete':'COMPLETE','failed':'FAILED_TECHNICAL','paused':'PAUSED'}[mode]
if mode=='complete':put('RESULT.json',dict(status='COMPLETE',contract_digest='a'*64))
put('budget_ledger.json',dict(session_open=False,contract_digest='a'*64,spent_seconds=seconds))
put('PIPELINE_STATE.json',dict(status=status,contract_digest='a'*64))
sys.exit(4 if mode=='failed' else 0)
'''


@pytest.fixture
def area():
    p = ROOT / ".runtime" / ("research_wait_test_" + uuid.uuid4().hex)
    p.mkdir(parents=True)
    return p


def producer(area, seconds=1, mode="complete"):
    run = area / "run with spaces"; run.mkdir()
    p = subprocess.Popen([sys.executable, "-B", "-c", PRODUCER, str(run), str(seconds), mode],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic()+5
    while not (run/"owner.json").exists():
        assert p.poll() is None
        assert time.monotonic() < deadline
        time.sleep(.01)
    return run, p


def spec(run, out, **extra):
    value = dict(run=str(run), output=str(out), contract_digest=DIGEST, worker=M.read(run/"owner.json"),
        expected_seconds=7200, min_interval_seconds=300, max_interval_seconds=3600,
        fallback_seconds=1800, max_observation_seconds=20, exit_grace_seconds=.05)
    value.update(extra); return value


def cleanup(p):
    if p.poll() is None: p.terminate()
    p.wait(timeout=5)


def test_budget_json_contract_and_terminal_without_pipeline_state(area):
    run=area/'budget-only';run.mkdir()
    (run/'BUDGET.json').write_text(json.dumps(dict(contract_digest=DIGEST,status='RUNNING',
        session_open='actual-session',spent_s={'preparation':2},actual={'queries':3})),encoding='utf8')
    s=M.snapshot(dict(run=str(run),contract_digest=DIGEST))
    assert s['identity_observed'] and M.terminal(s,False) is None
    (run/'RESULT.json').write_text(json.dumps(dict(contract_digest=DIGEST,status='COMPLETE')),encoding='utf8')
    value=M.read(run/'BUDGET.json');value['status']='COMPLETE'
    (run/'BUDGET.json').write_text(json.dumps(value),encoding='utf8')
    assert M.terminal(M.snapshot(dict(run=str(run),contract_digest=DIGEST)),True) is None
    value['session_open']=None
    (run/'BUDGET.json').write_text(json.dumps(value),encoding='utf8')
    s=M.snapshot(dict(run=str(run),contract_digest=DIGEST))
    assert M.terminal(s,True)=='COMPLETE'
    assert M.summary(s)['budget']['actual']=={'queries':3}


@pytest.mark.parametrize("elapsed,estimate,previous,expected", [
    (0,7200,None,3600),(3600,7200,3600,1800),(5400,7200,1800,900),
    (7199,7200,300,300),(7201,7200,300,600),(9000,7200,3600,3600),
    (100,None,None,1800),(0,600,None,300)])
def test_adaptive_timing(elapsed,estimate,previous,expected):
    assert M.delay(elapsed,estimate,previous)==expected


def test_native_exit_wakes_before_one_hour_timer(area):
    run,p=producer(area,1.5)
    try:
        started=time.monotonic(); report=M.observe(spec(run,area/"observation"))
        assert report["observer_status"]=="COMPLETE"
        assert report["snapshot_reads"]<=3 and time.monotonic()-started<8
        if os.name=="nt":assert report["worker_exit_code"]==0
        assert (area/"observation/REPORT.md").is_file()
    finally:cleanup(p)


@pytest.mark.parametrize("mode,outcome,code",[("failed","FAILED",10),("paused","PAUSED",11),("unexpected","PROCESS_EXITED",12)])
def test_terminal_outcomes_not_silent_restarts(area,mode,outcome,code):
    run,p=producer(area,.5,mode)
    try:
        report=M.observe(spec(run,area/"observation"))
        assert report["observer_status"]==outcome and report["observer_exit_code"]==code
        assert len(list(area.glob("run*")))==1
    finally:cleanup(p)


def test_observer_deadline_does_not_stop_worker(area):
    run,p=producer(area,5)
    try:
        report=M.observe(spec(run,area/"observation",max_observation_seconds=.15))
        assert report["observer_status"]=="OBSERVATION_TIMEOUT" and p.poll() is None
        assert M.read(run/"budget_ledger.json")["session_open"] is True
    finally:cleanup(p)


def test_pid_birth_mismatch_refused(area):
    run,p=producer(area,5)
    try:
        value=spec(run,area/"observation");value["worker"]["created"]-=50
        report=M.observe(value)
        assert report["observer_status"]=="IDENTITY_MISMATCH" and p.poll() is None
    finally:cleanup(p)


def test_contract_drift_refused(area):
    run,p=producer(area,5)
    try:
        value=spec(run,area/"observation");value["contract_digest"]="b"*64
        report=M.observe(value)
        assert report["observer_status"]=="IDENTITY_MISMATCH" and p.poll() is None
    finally:cleanup(p)


def test_duplicate_observer_retains_live_owner(area):
    run,p=producer(area,5);out=area/"observation";out.mkdir()
    own=dict(pid=os.getpid(),created=psutil.Process().create_time())
    M.write(out/"LOCK.json",own)
    try:
        result=M.observe(spec(run,out))
        assert result["observer_status"]=="ALREADY_WATCHING"
        assert M.read(out/"LOCK.json")==own and not (out/"REPORT.json").exists()
    finally:cleanup(p)


def test_completed_run_read_only_and_report_reused(area):
    run,p=producer(area,.05);p.wait(timeout=5)
    before={f.name:f.read_bytes() for f in run.iterdir()}
    value=spec(run,area/"observation")
    report=M.observe(value)
    assert report["observer_status"]=="COMPLETE"
    assert M.observe(value)==report
    assert {f.name:f.read_bytes() for f in run.iterdir()}==before


def test_result_without_contract_is_not_accepted(area):
    run,p=producer(area,.05);p.wait(timeout=5)
    M.write(run/"RESULT.json",dict(status="COMPLETE"))
    report=M.observe(spec(run,area/"observation"))
    assert report["observer_status"]=="IDENTITY_MISMATCH"


def test_dispatch_timeout_is_unknown_not_failure_or_retry(area,monkeypatch):
    run,p=producer(area,5)
    try:
        def timeout(*args,**kwargs): raise subprocess.TimeoutExpired("WMI observer dispatch",25)
        monkeypatch.setattr(M.subprocess,"run",timeout)
        value=M.start(spec(run,area/"observation"))
        assert value["observer_status"]=="DISPATCH_OUTCOME_UNKNOWN"
        assert Path(value["request"]).is_file() and p.poll() is None
        assert len(list((area/"observation").glob("REQUEST_*.json")))==1
    finally:cleanup(p)


@pytest.mark.skipif(os.name!="nt",reason="Real WMI detachment qualification is Windows-specific")
def test_wmi_observer_survives_launcher_exit(area):
    run,p=producer(area,10);out=area/"detached observation"
    caller=subprocess.Popen([sys.executable,"-B",str(SCRIPT),"start","--run",str(run),
        "--contract-digest",DIGEST,"--output",str(out),"--expected-seconds","7200","--max-wait","25"],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding="utf-8")
    try:
        stdout,stderr=caller.communicate(timeout=30)
        assert caller.returncode==0,(stdout,stderr)
        value=json.loads(stdout.strip().splitlines()[-1])
        assert value["observer_status"]=="DETACHED_OBSERVER_READY",value
        token=value["owner"]
        q=psutil.Process(token["pid"])
        assert abs(q.create_time()-token["created"])<.01 and q.ppid()!=caller.pid
        assert p.poll() is None
        event=M.ProcessEvent(token)
        try:assert event.wait(20)
        finally:event.close()
        report=M.read(out/"REPORT.json")
        assert report["observer_status"]=="COMPLETE" and report["snapshot_reads"]<=3
        assert caller.poll() is not None
    finally:cleanup(p)
