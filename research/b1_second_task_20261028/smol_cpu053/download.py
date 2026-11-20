"""Final bounded retrieval: one request per missing artifact, stop at failure three."""
from pathlib import Path
import importlib.util,json,shutil,subprocess,time,zipfile
ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('previous',ROOT/'research/b1_second_task_20261028/smol_cpu051/download.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
CODE=Path(__file__).parent
OUT=ROOT/'reports/b1_second_task_20261028/smol_cpu053'
RUN=ROOT/'.runtime/smol_cpu053'
CAP=41943040
INHERITED=355860298
def dump(n,o): (OUT/n).write_text(json.dumps(o,indent=2)+'\n',encoding='utf8')
def disk(): return sum(((p.stat().st_size+4095)//4096)*4096 for b in (CODE,OUT,RUN) for p in b.rglob('*') if p.is_file())
def main():
    OUT.mkdir(parents=True,exist_ok=True);(RUN/'wheels').mkdir(parents=True,exist_ok=True)
    assert not (OUT/'DOWNLOAD.json').exists(),'ALREADY_EXECUTED'
    for name in ('smol_import048','smol_cpu050','smol_cpu051'):
        old=ROOT/'reports/b1_second_task_20261028'/name
        m.verify_manifest(old/'DELIVERY_SHA256.json')
        if (old/'RUNTIME_SHA256.json').exists(): m.verify_manifest(old/'RUNTIME_SHA256.json')
    old=ROOT/'reports/b1_second_task_20261028/smol_cpu051'
    assert json.loads((old/'BUDGET.json').read_text())['remaining_conservative_bytes']==INHERITED
    prior=json.loads((old/'DOWNLOAD.json').read_text())
    got={Path(x['path']).name for x in prior['verified']}
    rows=[r for r in prior['candidates'] if r['filename'] not in got]
    assert len(rows)==19 and sum(r['size'] for r in rows)==39090439
    evidence=json.loads((ROOT/'reports/b1_second_task_20261028/smol_import048/DIAGNOSIS.json').read_text())['packages']
    for r in rows:
        e=next(v for v in evidence.values() if v.get('filename')==r['filename'])['metadata_evidence'];p=ROOT/e['path']
        assert p.stat().st_size==e['bytes'] and m.sha(p)==e['sha256']
        assert any(x['filename']==r['filename'] and x['size']==r['size'] and x['url']==r['url'] and x['digests']['sha256']==r['sha256'] and not x.get('yanked') for x in json.loads(p.read_text())['urls'])
    history={r['filename']:0 for r in prior['candidates']}
    for phase in ('smol_cpu050','smol_cpu051'):
        d=json.loads((ROOT/'reports/b1_second_task_20261028'/phase/'DOWNLOAD.json').read_text())
        for a in d['attempts']:
            filename=next(r['filename'] for r in prior['candidates'] if r['name']==a['name']);history[filename]+=1
    result=dict(status='RUNNING',candidates=rows,verified=prior['verified'].copy(),attempts=[],historical_artifact_requests=history,network_charge_bytes=0,failures=0,inherited_remaining_bytes=INHERITED,network_cap_bytes=CAP,absolute_window_seconds=300,initial_free_bytes=shutil.disk_usage('C:/').free)
    dump('DOWNLOAD.json',result)
    print('PREFLIGHT',len(rows),sum(r['size'] for r in rows),result['initial_free_bytes'],INHERITED,flush=True)
    began=time.monotonic();deadline=began+300
    try:
        for r in rows:
            assert result['failures']<3,'THREE_FAILURES'
            assert result['network_charge_bytes']+r['size']+1<=CAP,'NETWORK_CAP'
            assert result['network_charge_bytes']+disk()+2*r['size']+1048576<INHERITED,'ORIGINAL_BUDGET'
            assert shutil.disk_usage('C:/').free-r['size']-1048576>=m.FLOOR+m.RESERVE,'DISK_FLOOR'
            timeout=min(60,deadline-time.monotonic()-1);assert timeout>0,'ABSOLUTE_DEADLINE'
            part=RUN/'wheels'/(r['filename']+'.single.partial');header=OUT/(r['name']+'.headers.bin')
            command=['curl.exe','--fail','--proto','=https','--connect-timeout','10','--max-time',str(timeout),'--max-filesize',str(r['size']),'--dump-header',str(header),'--output',str(part),'--write-out','%{size_download}',r['url']]
            started=time.monotonic()
            try: cp=subprocess.run(command,capture_output=True,timeout=min(timeout+0.5,deadline-time.monotonic()))
            except subprocess.TimeoutExpired as ex: cp=subprocess.CompletedProcess(command,124,ex.stdout or b'',ex.stderr or b'')
            for key,raw in (('stdout',cp.stdout),('stderr',cp.stderr)): (OUT/(r['name']+'.'+key+'.bin')).write_bytes(raw)
            rec=dict(name=r['name'],command=command,stage_request_number=1,historical_request_number=history[r['filename']]+1,returncode=cp.returncode,stdout=cp.stdout.decode('utf8','backslashreplace'),stderr=cp.stderr.decode('utf8','backslashreplace'),saved_bytes=part.stat().st_size if part.exists() else 0,elapsed_seconds=time.monotonic()-started,charged_upper_bytes=r['size']+1,verified=False)
            result['attempts'].append(rec);result['network_charge_bytes']+=rec['charged_upper_bytes']
            try:
                rec['http_status'],rec['headers']=m.response(header.read_bytes(),0,r['size'])
                assert cp.returncode==0,'CURL_FAILED'
                assert part.stat().st_size==r['size'] and m.sha(part)==r['sha256'],'SIZE_OR_SHA_FAILED'
                with zipfile.ZipFile(part) as z:
                    infos=z.infolist();assert all(not i.filename.startswith(('/','\\')) and '..' not in Path(i.filename).parts for i in infos)
                dest=RUN/'wheels'/r['filename'];part.rename(dest)
                rec['verified']=True;rec['charged_upper_bytes']=r['size'];result['network_charge_bytes']-=1
                result['verified'].append(dict(path=dest.relative_to(ROOT).as_posix(),bytes=r['size'],sha256=r['sha256'],zip_expanded_bytes=sum(i.file_size for i in infos),zip_members=len(infos)))
            except Exception as ex:
                rec['failure']=repr(ex);result['failures']+=1
            dump('DOWNLOAD.json',result);print(r['name'],cp.returncode,rec['verified'],result['failures'],flush=True)
        result['status']='CANDIDATE_SEQUENCE_COMPLETE'
    except Exception as ex: result['status']='STOPPED';result['reason']=repr(ex)
    finally:
        result['elapsed_seconds']=time.monotonic()-began;result['final_free_bytes']=shutil.disk_usage('C:/').free;result['phase_closed']=True
        dump('DOWNLOAD.json',result)
    print(result['status'],result.get('reason',''),flush=True)
if __name__=='__main__': main()
