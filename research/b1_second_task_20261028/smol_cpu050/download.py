"""Bounded official candidate retrieval; no installer or target imports."""
from pathlib import Path
import hashlib,json,shutil,subprocess,time,zipfile
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/b1_second_task_20261028/smol_cpu050'
RUN=ROOT/'.runtime/smol_cpu050'
OLD=ROOT/'reports/b1_second_task_20261028/smol_import048'
CAP=89128960
FLOOR=3221225472
RESERVE=36450000
def sha(p): return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def dump(n,d): (OUT/n).write_text(json.dumps(d,indent=2)+'\n',encoding='utf8')
def main():
    assert not (OUT/'DOWNLOAD.json').exists(), 'Single download phase only'
    d=json.loads((OLD/'DIAGNOSIS.json').read_text())
    remaining=json.loads((OLD/'BUDGET.json').read_text())['adjusted_remaining_conservative_bytes']
    rows=[x for x in d['packages'].values() if x['source']=='official-pypi-wheel']
    rows.sort(key=lambda x:(x['name']!='transformers',x['name']))
    for r in rows:
        e=r['metadata_evidence']; p=ROOT/e['path']
        assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256']
        j=json.loads(p.read_text())
        assert any(x['filename']==r['filename'] and x['size']==r['size'] and x['url']==r['url'] and x['digests']['sha256']==r['sha256'] and not x.get('yanked') for x in j['urls'])
        assert r['url'].startswith('https://files.pythonhosted.org/')
    result=dict(inherited_remaining_bytes=remaining,network_cap_bytes=CAP,download_deadline_seconds=300,initial_free_bytes=shutil.disk_usage('C:/').free,candidates=[{k:r[k] for k in ('name','filename','size','sha256','url')} for r in rows],attempts=[],verified=[],network_charge_bytes=0,status='RUNNING')
    dump('DOWNLOAD.json',result)
    start=time.monotonic()
    try:
        for index,r in enumerate(rows):
            dest=RUN/'wheels'/r['filename']
            if dest.exists() and sha(dest)==r['sha256']:
                pass
            else:
                for attempt in range(2):
                    still=sum(x['size'] for x in rows[index:])
                    assert result['network_charge_bytes']+still<=CAP, 'NETWORK_CAP_NO_COMPLETE_CANDIDATE_ROOM'
                    disk=sum(((p.stat().st_size+4095)//4096)*4096 for base in (RUN,OUT,Path(__file__).parent) for p in base.rglob('*') if p.is_file())
                    assert result['network_charge_bytes']+disk+2*r['size']+1048576<remaining, 'CUMULATIVE_BUDGET'
                    assert time.monotonic()-start<300, 'ABSOLUTE_DOWNLOAD_DEADLINE'
                    assert shutil.disk_usage('C:/').free-r['size']>=FLOOR+RESERVE, 'C_FLOOR'
                    part=dest.with_suffix(dest.suffix+f'.attempt{attempt+1}.partial')
                    timeout=min(45,300-(time.monotonic()-start))
                    command=['curl.exe','--fail','--location','--proto','=https','--proto-redir','=https','--connect-timeout','10','--max-time',str(timeout),'--max-filesize',str(r['size']),'--output',str(part),'--write-out','%{size_download}',r['url']]
                    t=time.monotonic()
                    try:
                        cp=subprocess.run(command,capture_output=True,text=True,timeout=timeout+2)
                    except subprocess.TimeoutExpired as exc:
                        cp=subprocess.CompletedProcess(command,124,str(exc.stdout),str(exc.stderr))
                    ok=cp.returncode==0 and part.stat().st_size==r['size'] and sha(part)==r['sha256']
                    charge=r['size'] if ok else r['size']+1
                    result['network_charge_bytes']+=charge
                    rec=dict(name=r['name'],attempt=attempt+1,command=command,returncode=cp.returncode,stdout=cp.stdout,stderr=cp.stderr,elapsed_seconds=time.monotonic()-t,saved_bytes=part.stat().st_size if part.exists() else 0,charged_upper_bytes=charge,verified=ok)
                    result['attempts'].append(rec);dump('DOWNLOAD.json',result)
                    print(r['name'],cp.returncode,rec['saved_bytes'],flush=True)
                    if ok: part.rename(dest);break
                    if result['network_charge_bytes']+still>CAP: raise RuntimeError('FAILED_ATTEMPT_UPPER_BOUND_LEAVES_INSUFFICIENT_NETWORK_CAP')
                else: raise RuntimeError('TWO_ATTEMPTS_EXHAUSTED')
            with zipfile.ZipFile(dest) as z:
                infos=z.infolist()
                assert all(not n.filename.startswith(('/', '\\')) and '..' not in Path(n.filename).parts for n in infos)
                expanded=sum(n.file_size for n in infos)
            result['verified'].append(dict(path=str(dest.relative_to(ROOT)),sha256=sha(dest),bytes=dest.stat().st_size,zip_expanded_bytes=expanded,zip_members=len(infos)))
            dump('DOWNLOAD.json',result)
        result['status']='CANDIDATES_DOWNLOADED_NOT_INSTALL_ADMITTED'
    except Exception as ex:
        result['status']='STOPPED';result['reason']=repr(ex)
    finally:
        result['elapsed_seconds']=time.monotonic()-start
        result['final_free_bytes']=shutil.disk_usage('C:/').free
        dump('DOWNLOAD.json',result)
    print(result['status'],result.get('reason',''),flush=True)
if __name__=='__main__':main()
