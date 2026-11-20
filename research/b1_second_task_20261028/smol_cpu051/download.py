"""One request per missing artifact, strict Range and immutable previous evidence."""
from pathlib import Path
import hashlib,json,re,shutil,subprocess,time,zipfile
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).parent
OUT=ROOT/'reports/b1_second_task_20261028/smol_cpu051'
RUN=ROOT/'.runtime/smol_cpu051'
OLD=ROOT/'reports/b1_second_task_20261028/smol_cpu050'
CAP=75497472
FLOOR=3221225472
RESERVE=36450000
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def dump(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')
def disk(): return sum(((p.stat().st_size+4095)//4096)*4096 for base in (CODE,OUT,RUN) for p in base.rglob('*') if p.is_file())
def response(raw,start,total):
    blocks=[b for b in re.split(rb'\r?\n\r?\n',raw) if b.startswith(b'HTTP/')]
    assert blocks,'MISSING_HTTP_RESPONSE'
    lines=blocks[-1].decode('iso8859-1').splitlines(); status=int(lines[0].split()[1])
    headers={}
    for line in lines[1:]:
        if ':' in line:
            k,v=line.split(':',1); k=k.lower(); assert k not in headers,'DUPLICATE_HEADER'; headers[k]=v.strip()
    if start:
        assert status==206,'RANGE_REQUIRES_206'
        assert headers.get('content-range')==f'bytes {start}-{total-1}/{total}','WRONG_CONTENT_RANGE'
    else: assert status==200,'FULL_REQUIRES_200'
    if 'content-length' in headers: assert int(headers['content-length'])==total-start,'WRONG_CONTENT_LENGTH'
    return status,headers
def combine(prefix,suffix,dest,total,digest):
    assert prefix.stat().st_size+suffix.stat().st_size==total,'WRONG_COMBINED_SIZE'
    with dest.open('xb') as out:
        for p in (prefix,suffix):
            with p.open('rb') as src: shutil.copyfileobj(src,out,1024*1024)
    assert sha(dest)==digest,'WRONG_COMBINED_SHA256'
def verify_manifest(path):
    for r in json.loads(path.read_text())['files']:
        p=ROOT/r['path']; assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],str(p)
def main():
    OUT.mkdir(parents=True,exist_ok=True); (RUN/'wheels').mkdir(parents=True,exist_ok=True)
    assert not (OUT/'DOWNLOAD.json').exists(),'PHASE_ALREADY_EXECUTED'
    verify_manifest(OLD/'DELIVERY_SHA256.json'); verify_manifest(OLD/'RUNTIME_SHA256.json')
    verify_manifest(ROOT/'reports/b1_second_task_20261028/smol_import048/DELIVERY_SHA256.json')
    inherited=json.loads((OLD/'BUDGET.json').read_text())['remaining_conservative_bytes']
    rows=[r for r in json.loads((ROOT/'reports/b1_second_task_20261028/smol_import048/DIAGNOSIS.json').read_text())['packages'].values() if r['source']=='official-pypi-wheel']
    rows.sort(key=lambda r:r['name'])
    for r in rows:
        e=r['metadata_evidence']; p=ROOT/e['path']; assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256']
        assert any(x['filename']==r['filename'] and x['size']==r['size'] and x['url']==r['url'] and x['digests']['sha256']==r['sha256'] and not x.get('yanked') for x in json.loads(p.read_text())['urls'])
        assert r['url'].startswith('https://files.pythonhosted.org/')
    previous=json.loads((OLD/'DOWNLOAD.json').read_text())['verified']
    acquired={Path(r['path']).name:r for r in previous}
    result=dict(inherited_remaining_bytes=inherited,network_cap_bytes=CAP,deadline_seconds=300,initial_free_bytes=shutil.disk_usage('C:/').free,attempts=[],verified=previous.copy(),network_charge_bytes=0,status='RUNNING',candidates=[{k:r[k] for k in ('name','filename','url','size','sha256')} for r in rows])
    dump('DOWNLOAD.json',result); began=time.monotonic()
    try:
        for r in rows:
            if r['filename'] in acquired: continue
            prefix=ROOT/'.runtime/smol_cpu050/wheels'/f"{r['filename']}.attempt1.partial"
            start=prefix.stat().st_size if r['name']=='av' else 0
            needed=r['size']-start
            assert result['network_charge_bytes']+r['size']+1<=CAP,'NETWORK_CAP'
            assert result['network_charge_bytes']+disk()+needed+r['size']+r['size']+1048576<inherited,'CUMULATIVE_BUDGET'
            assert shutil.disk_usage('C:/').free-needed-r['size']-1048576>=FLOOR+RESERVE,'DISK_FLOOR'
            timeout=min(120,300-(time.monotonic()-began)); assert timeout>0,'PHASE_DEADLINE'
            part=RUN/'wheels'/f"{r['filename']}.single.partial"
            header=OUT/f"{r['name']}.headers.bin"
            command=['curl.exe','--fail','--proto','=https','--connect-timeout','10','--max-time',str(timeout),'--max-filesize',str(needed),'--dump-header',str(header),'--output',str(part),'--write-out','%{size_download}']
            if start: command+=['--range',f'{start}-{r["size"]-1}']
            command.append(r['url']); t=time.monotonic()
            try: cp=subprocess.run(command,capture_output=True,timeout=timeout+2)
            except subprocess.TimeoutExpired as ex: cp=subprocess.CompletedProcess(command,124,ex.stdout or b'',ex.stderr or b'')
            (OUT/f"{r['name']}.stdout.bin").write_bytes(cp.stdout)
            (OUT/f"{r['name']}.stderr.bin").write_bytes(cp.stderr)
            rec=dict(name=r['name'],command=command,returncode=cp.returncode,stdout=cp.stdout.decode('utf8','backslashreplace'),stderr=cp.stderr.decode('utf8','backslashreplace'),elapsed_seconds=time.monotonic()-t,start=start,saved_bytes=part.stat().st_size if part.exists() else 0,charged_upper_bytes=r['size']+1,verified=False)
            result['attempts'].append(rec); result['network_charge_bytes']+=rec['charged_upper_bytes']; dump('DOWNLOAD.json',result)
            # Validate response even on curl failure so a 200 Range response is explicitly rejected.
            status,headers=response(header.read_bytes(),start,r['size']); rec['http_status']=status;rec['headers']=headers
            assert cp.returncode==0,'CURL_FAILED'
            assert part.stat().st_size==needed,'INCOMPLETE_BODY'
            dest=RUN/'wheels'/r['filename']
            if start: combine(prefix,part,dest,r['size'],r['sha256'])
            else:
                assert sha(part)==r['sha256'],'WRONG_SHA256';part.rename(dest)
            result['network_charge_bytes']-=rec['charged_upper_bytes']-needed; rec['charged_upper_bytes']=needed;rec['verified']=True
            with zipfile.ZipFile(dest) as z:
                infos=z.infolist(); expanded=sum(i.file_size for i in infos)
            result['verified'].append(dict(path=dest.relative_to(ROOT).as_posix(),bytes=dest.stat().st_size,sha256=sha(dest),zip_expanded_bytes=expanded,zip_members=len(infos)))
            dump('DOWNLOAD.json',result);print(r['name'],'SHA_PASS',needed,flush=True)
        result['status']='ALL_CANDIDATES_DOWNLOADED_INSTALL_NOT_ADMITTED'
    except Exception as ex:
        result['status']='STOPPED_FIRST_FAILURE';result['reason']=repr(ex)
    finally:
        result['elapsed_seconds']=time.monotonic()-began;result['final_free_bytes']=shutil.disk_usage('C:/').free
        dump('DOWNLOAD.json',result)
    print(result['status'],result.get('reason',''),flush=True)
if __name__=='__main__': main()
