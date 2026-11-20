"""Generate an exact-base review patch and verify its isolated helper copy."""
from pathlib import Path
import difflib,hashlib,json,subprocess,time
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/p3a_kaggle_20261026/helper_patch003'
SOURCE=ROOT/'research/p3a_kaggle_20261026'
EXPECTED='873e9a47e231cbba6bc4d657708868e0860ea9c84f5e869dd62ce906c25d31a4'

def digest(data):return hashlib.sha256(data).hexdigest()

def main():
    before=(ROOT/'scripts/fte_detached_worker.ps1').read_bytes()
    assert digest(before)==EXPECTED,'Shared helper changed: stop and regenerate review patch'
    candidate=(SOURCE/'fte_detached_worker_candidate003.ps1').read_bytes()
    OUT.mkdir(exist_ok=False)
    (OUT/'BASE_fte_detached_worker.ps1').write_bytes(before)
    patch=''.join(difflib.unified_diff(before.decode('utf-8-sig').splitlines(True),candidate.decode('utf-8-sig').splitlines(True),fromfile='a/scripts/fte_detached_worker.ps1',tofile='b/scripts/fte_detached_worker.ps1'))
    (OUT/'fte_detached_worker.patch').write_text(patch,encoding='utf8',newline='')
    scripts=OUT/'isolated/scripts';scripts.mkdir(parents=True)
    (scripts/'fte_detached_worker.ps1').write_bytes(candidate)
    (scripts/'run.ps1').write_bytes((SOURCE/'fixture_entry.ps1').read_bytes())
    results=[];started=time.monotonic()
    cases=[('normal',{'module':'fixture.module','args':['supervise','space value','--run','exact run']},0,'entry_call'),('nonzero',{'module':'fixture.module','args':['exit23']},23,'entry_call'),('throw',{'module':'fixture.module','args':['throw']},1,'entry_call'),('malformed','{invalid',1,'request_read_parse'),('missing',None,1,'request_read_parse')]
    for name,payload,expected,stage in cases:
        folder=OUT/name;folder.mkdir();req=folder/'REQUEST.json'
        if isinstance(payload,dict):payload={**payload,'log':str(folder/'entry.log')}
        if payload is not None:req.write_text(payload if isinstance(payload,str) else json.dumps(payload),encoding='utf8')
        run=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(scripts/'fte_detached_worker.ps1'),'-Request',str(req)],cwd=ROOT,capture_output=True,text=True,timeout=15)
        (folder/'stdout.txt').write_text(run.stdout,encoding='utf8');(folder/'stderr.txt').write_text(run.stderr,encoding='utf8')
        receipts={p.name.rsplit('.',2)[-2]:json.loads(p.read_text(encoding='utf8')) for p in folder.glob('REQUEST.json.bootstrap.*.json')}
        terminal=receipts['error' if expected==1 else 'exit']
        assert run.returncode==expected,(name,run.stderr)
        assert terminal['stage']==stage
        assert receipts['started']['identity']==terminal['identity']
        if expected!=1:assert terminal['details']['exit_code']==expected
        if name=='normal':
            args=json.loads((folder/'entry.log').read_text(encoding='utf-16'))
            assert args['command']=='fte-module' and args['rest']==['fixture.module',*payload['args']]
            assert Path(args['cwd'])==scripts.parent
        results.append({'case':name,'exit_code':run.returncode,'stage':stage,'identity':terminal['identity'],'pass':True})
    assert (ROOT/'scripts/fte_detached_worker.ps1').read_bytes()==before
    result={'status':'PASS_ISOLATED_SHARED_HELPER_CANDIDATE_ONLY','elapsed_s':time.monotonic()-started,'tests':results,'base_sha256':EXPECTED,'candidate_sha256':digest(candidate),'patch_sha256':digest((OUT/'fte_detached_worker.patch').read_bytes()),'shared_helper_unchanged':True,'wmi_tested':False,'producer_calls':0,'scientific_launch_ready':False}
    (OUT/'VALIDATION.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
