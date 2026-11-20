"""Bounded official metadata resolution; no installer or third-party imports beyond packaging."""
from pathlib import Path
import importlib.metadata as md
import json, subprocess, hashlib, shutil, sys, zipfile, email, traceback, time
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.tags import sys_tags
from packaging.version import Version

ROOT=Path(__file__).resolve().parents[3]
REP=ROOT/'reports/b1_second_task_20261028/smol_cpu047'
RUN=ROOT/'.runtime/smol_cpu047'
WHEEL=ROOT/'webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/environment_payload/lerobot-0.4.4-1doastra565be0384b32-py3-none-any.whl'
OLD=json.loads((ROOT/'reports/b1_second_task_20261028/smol_cpu044/BUDGET.json').read_text())['charged_download_plus_cluster_upper_bytes']
LIMIT=536870912; FLOOR=3221225472; RESERVE=36450000
PINS=json.loads((ROOT/'reports/b1_second_task_20261028/smol_cpu044/CANDIDATE_PINS.json').read_text())['pins']
PINS={canonicalize_name(k):v for k,v in PINS.items()}
PINS.update({'cmake':'4.1.3','opencv-python-headless':'4.12.0.88','av':'15.1.0','wandb':'0.24.0','rerun-sdk':'0.26.2','num2words':'0.5.14','setuptools':'80.9.0','pynput':'1.8.1','imageio':'2.37.0','imageio-ffmpeg':'0.6.0'})
TAGS=set(sys_tags()); fetched=0; chosen={}; constraints={}; extras={}; queue=[]
DEADLINE=time.monotonic()+max(0,300-(time.time()-(REP/'RESOLVE_RECOVERY002_LOG.txt').stat().st_ctime))
PINS.pop('wandb',None) # Candidate0.24.0 withdrawn; original >=0.24,<0.25 constraints retained.
MEMORY_CACHE={}

def write(name,obj): (REP/name).write_text(json.dumps(obj,indent=2),encoding='utf8')
def guard():
    free=shutil.disk_usage(ROOT).free
    if free < FLOOR+RESERVE+16*1024**2: raise RuntimeError(f'Disk floor reserve: {free}')
    return free
def fetch(name,version=None):
    global fetched
    cap=2_000_000 if version else 8_000_000
    guard()
    path=REP/f'metadata_{name}_{version or "index"}.json'
    url=f'https://pypi.org/pypi/{name}/'+(f'{version}/' if version else '')+'json'
    if url in MEMORY_CACHE: return MEMORY_CACHE[url]
    evidence=json.loads((REP/'SOURCE_SHA256.json').read_text())
    for record in evidence['metadata_files']:
        cached=ROOT/record['path']
        if cached.name.startswith(path.stem) and cached.suffix=='.json':
            success=any(json.loads(line)['returncode']==0 and str(cached) in json.loads(line)['command'] for line in (REP/'COMMANDS.jsonl').read_text().splitlines())
            if success:
                assert hashlib.sha256(cached.read_bytes()).hexdigest()==record['sha256'], 'Cached metadata hash conflict'
                value=json.loads(cached.read_bytes());MEMORY_CACHE[url]=value;return value
    if name=='datasets' and version=='4.0.0':
        manifest=json.loads((REP/'attempt001/DELIVERY_SHA256.json').read_text())
        record=next(r for r in manifest['files'] if r['path'].endswith('/'+path.name))
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256'], 'Cached metadata hash conflict'
        return json.loads(path.read_bytes())
    for attempt in range(3):
        prior=[json.loads(line) for line in (REP/'COMMANDS.jsonl').read_text().splitlines()]
        if sum(c.get('attempt')=='recovery002' and c['command'][-1]==url for c in prior)>=3:
            raise RuntimeError(f'Per-resource recovery request cap exhausted: {url}')
        if attempt:
            delay=(5,15)[attempt-1]
            if time.monotonic()+delay>=DEADLINE: raise RuntimeError('300s recovery network wall deadline')
            time.sleep(delay)
        remaining=DEADLINE-time.monotonic()
        if remaining<1: raise RuntimeError('300s recovery network wall deadline')
        actual=path if attempt==0 else path.with_name(path.stem+f'_retry{attempt}'+path.suffix)
        cmd=['curl.exe','--fail','--silent','--show-error','--connect-timeout','8','--max-time',str(min(15,remaining)),'--max-filesize',str(cap),'-o',str(actual),url]
        result=subprocess.run(cmd,capture_output=True,text=True)
        size=actual.stat().st_size if actual.exists() else 0
        charge=size if result.returncode==0 else cap+1
        fetched+=charge
        with (REP/'COMMANDS.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(attempt='recovery002',request_try=attempt+1,command=cmd,returncode=result.returncode,stderr=result.stderr,saved_bytes=size,charged_payload_upper=charge,free_bytes=guard()))+'\n')
        if result.returncode==0:
            value=json.loads(actual.read_bytes());MEMORY_CACHE[url]=value;return value
        if result.returncode not in (5,6,7,18,28,35,52,55,56): raise RuntimeError(f'Non-transient metadata failure {name}: {result.returncode}')
    raise RuntimeError(f'Official metadata exhausted three attempts: {name}: {result.stderr}')
def add(text,parent):
    r=Requirement(text); name=canonicalize_name(r.name)
    ex=extras.get(parent,{''})|{''}
    if r.marker and not any(r.marker.evaluate({'extra':e}) for e in ex): return
    constraints.setdefault(name,[])
    if str(r.specifier) not in constraints[name]: constraints[name].append(str(r.specifier))
    prev=set(extras.get(name,{''})); extras.setdefault(name,{''}).update(r.extras)
    if (name not in chosen or prev!=extras[name] or not valid(name,chosen[name]['version'])) and name not in queue: queue.append(name)
def valid(name,version):
    return all(Requirement(name+c).specifier.contains(version,prereleases=False) for c in constraints[name])
def select(name):
    if name=='lerobot': return chosen[name]
    try:
        dist=md.distribution(name)
        if valid(name,dist.version):
            path=Path(dist._path)/'METADATA'
            return dict(name=name,version=dist.version,source='readonly-host',requires=dist.requires or [],metadata_path=str(path),metadata_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    except md.PackageNotFoundError: pass
    if name in ('torch','numpy') or name.startswith('nvidia-'): raise RuntimeError(f'Forbidden replacement dependency: {name}')
    v=PINS.get(name)
    if not v or not valid(name,v):
        index=fetch(name)
        versions=sorted((Version(v) for v,fs in index['releases'].items() if any(not f.get('yanked') and f['packagetype']=='bdist_wheel' and parse_wheel_filename(f['filename'])[3]&TAGS for f in fs) and valid(name,v)),reverse=True)
        if not versions: raise RuntimeError(f'No compatible release {name}')
        v=str(versions[0])
    data=fetch(name,v)
    candidates=[]
    for f in data['urls']:
        if f['packagetype']!='bdist_wheel' or f.get('yanked'): continue
        try: compat=parse_wheel_filename(f['filename'])[3]&TAGS
        except ValueError: continue
        if compat: candidates.append(f)
    if not candidates: raise RuntimeError(f'No genuine compatible Windows CP311 wheel for {name}=={v}; no source build admitted')
    f=min(candidates,key=lambda x:x['size'])
    return dict(name=name,version=v,source='official-pypi-wheel',requires=data['info']['requires_dist'] or [],filename=f['filename'],url=f['url'],size=f['size'],sha256=f['digests']['sha256'])
def main():
    assert sys.flags.isolated and sys.dont_write_bytecode
    start=guard()
    with zipfile.ZipFile(WHEEL) as z:
        raw=z.read('lerobot-0.4.4.dist-info/METADATA')
        req=email.message_from_bytes(raw).get_all('Requires-Dist')
        chosen['lerobot']=dict(name='lerobot',version='0.4.4',source='existing-project-wheel',path=str(WHEEL),size=WHEEL.stat().st_size,sha256=hashlib.sha256(WHEEL.read_bytes()).hexdigest(),expanded_bytes=sum(i.file_size for i in z.infolist()),requires=req)
    constraints['lerobot']=[];extras['lerobot']={'','smolvla','transformers-dep'};queue.append('lerobot')
    status='FAIL';failure=None
    try:
        iterations=0
        while queue:
            iterations+=1
            if iterations>200: raise RuntimeError('Bounded resolver work limit')
            name=queue.pop(0)
            selected=select(name);chosen[name]=selected
            for req in selected['requires']: add(req,name)
            write('PARTIAL_CLOSURE.json',dict(packages=chosen,constraints=constraints,extras={k:sorted(v) for k,v in extras.items()},pending=queue,download_charged=fetched))
            print(name,selected['version'],selected['source'],flush=True)
        status='METADATA_CLOSURE_RESOLVED'
    except Exception as e:
        failure=str(e);traceback.print_exc()
    new=[x for x in chosen.values() if x['source']=='official-pypi-wheel']
    write('RESOLUTION.json',dict(status=status,failure=failure,packages=chosen,constraints=constraints,extras={k:sorted(v) for k,v in extras.items()},pending=queue,old044_charge=OLD,metadata_download_charge=fetched,wheel_download_bytes=sum(x['size'] for x in new),expanded_bytes=None,initial_free=start,final_free=shutil.disk_usage(ROOT).free,install_attempts=0))
    print(status,failure,flush=True)
    return 0 if status=='METADATA_CLOSURE_RESOLVED' else 2
if __name__=='__main__':sys.exit(main())
