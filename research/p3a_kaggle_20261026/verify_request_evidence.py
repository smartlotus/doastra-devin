"""One bounded local CPU validation of the new request-evidence adapter."""
import hashlib,json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/p3a_kaggle_20261026/runtime003'
SOURCE=ROOT/'research/p3a_kaggle_20261026'

def main():
    OUT.mkdir(exist_ok=False)
    records=[]
    start=time.monotonic()
    cases=[('normal',{'module':'fixture.module','args':['supervise','space value','--run','exact run']},0,'entry_call'),
           ('nonzero',{'module':'fixture.module','args':['exit23']},23,'entry_call'),
           ('entry_throw',{'module':'fixture.module','args':['throw']},1,'entry_call'),
           ('malformed','{invalid',1,'request_parse'),
           ('wrong_args',{'module':'fixture.module','args':'supervise'},1,'request_validate'),
           ('missing',None,1,'request_read')]
    for name,payload,expected,stage in cases:
        req=OUT/(name+'.json')
        if payload is not None:req.write_text(payload if isinstance(payload,str) else json.dumps(payload),encoding='utf8')
        dest=OUT/name
        cmd=['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(SOURCE/'verify_request_fixture.ps1'),'-Request',str(req),'-EvidenceDirectory',str(dest)]
        run=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=15)
        (OUT/(name+'.stdout.txt')).write_text(run.stdout,encoding='utf8')
        (OUT/(name+'.stderr.txt')).write_text(run.stderr,encoding='utf8')
        began=json.loads((dest/'BOOTSTRAP_STARTED.json').read_text(encoding='utf-8-sig'))
        terminal=dest/('BOOTSTRAP_EXIT.json' if (dest/'BOOTSTRAP_EXIT.json').exists() else 'BOOTSTRAP_ERROR.json')
        receipt=json.loads(terminal.read_text(encoding='utf-8-sig'))
        assert run.returncode==expected,(name,run.returncode,run.stderr)
        assert receipt['exit_code']==expected and receipt['stage']==stage,(name,receipt)
        assert began['identity']['pid']==receipt['identity']['pid']
        assert began['identity']['created_utc']==receipt['identity']['created_utc']
        if name=='normal':
            forwarded=json.loads((dest/'entry.log').read_text(encoding='utf-16'))
            assert forwarded['command']=='fte-module'
            assert forwarded['rest']==['fixture.module',*payload['args']],forwarded
            assert Path(forwarded['cwd'])==ROOT
        records.append({'case':name,'exit_code':run.returncode,'stage':stage,'pid':began['identity']['pid'],'created_utc':began['identity']['created_utc'],'pass':True})
    # Refuse duplicate evidence identity without overwriting the accepted record.
    old=(OUT/'normal/BOOTSTRAP_STARTED.json').read_bytes()
    again=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(SOURCE/'verify_request_fixture.ps1'),'-Request',str(OUT/'normal.json'),'-EvidenceDirectory',str(OUT/'normal')],cwd=ROOT,capture_output=True,text=True,timeout=15)
    assert again.returncode!=0 and (OUT/'normal/BOOTSTRAP_STARTED.json').read_bytes()==old
    records.append({'case':'duplicate_evidence_refused','exit_code':again.returncode,'pass':True})
    sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [SOURCE/'request_evidence.ps1',SOURCE/'fixture_entry.ps1',SOURCE/'verify_request_fixture.ps1',Path(__file__)]}
    result={'status':'PASS_LOCAL_REQUEST_BOUNDARY_ONLY','cases':records,'source_sha256':sources,'elapsed_s':time.monotonic()-start,'historical_root_cause':'UNKNOWN','wmi_tested':False,'producer_invocations':0,'native_calls':0,'cloud_calls':0,'launch_ready':False}
    (OUT/'VALIDATION.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

