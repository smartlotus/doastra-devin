"""Bounded genuine-wheel CPU dependency preparation; never installs torch/CUDA."""
import json, pathlib, urllib.request, zipfile, hashlib, shutil, sys, subprocess
from packaging.tags import sys_tags

ROOT = pathlib.Path(__file__).resolve().parents[3]
RUN = ROOT / '.runtime/smol_cpu044'
REPORT = ROOT / 'reports/b1_second_task_20261028/smol_cpu044'
PINS = dict(datasets='4.0.0', pyarrow='20.0.0', pandas='2.2.3', huggingface_hub='0.35.3',
 transformers='4.57.6', tokenizers='0.22.2', safetensors='0.6.2', torchvision='0.25.0',
 draccus='0.10.0', einops='0.8.1', diffusers='0.35.2', gymnasium='1.1.1',
 packaging='25.0', dill='0.3.8', multiprocess='0.70.16', fsspec='2025.3.0',
 typing_inspect='0.9.0', deepdiff='8.6.1', orderly_set='5.5.0',
 termcolor='3.2.0', jsonlines='4.0.0', accelerate='1.10.1',
 pytz='2025.2', tzdata='2025.2', farama_notifications='0.0.4')
LIMIT=512*1024**2
FLOOR=3*1024**3
RESERVE=36_450_000

def fetch(url, maximum):
    name=url.split('/')[-3]
    dest=REPORT/f'metadata_{name}.json'
    command=['curl.exe','--fail','--silent','--show-error','--max-time','45','--max-filesize',str(maximum),'-o',str(dest),url]
    p=subprocess.run(command,capture_output=True,text=True)
    with (REPORT/'COMMANDS.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(dict(command=command,returncode=p.returncode,stderr=p.stderr,bytes=dest.stat().st_size if dest.exists() else None))+'\n')
    if p.returncode: raise RuntimeError(p.stderr)
    value=dest.read_bytes()
    if len(value)>maximum: raise RuntimeError('Response exceeds cap')
    return value

def plan():
    tags={str(t): i for i,t in enumerate(sys_tags())}
    rows=[]; received=2_000_001 # failed urllib response: charged strict upper bound, not measured
    for name,version in PINS.items():
        raw=fetch(f'https://pypi.org/pypi/{name}/{version}/json', 2_000_000)
        received+=len(raw)
        data=json.loads(raw)
        choices=[]
        for f in data['urls']:
            if f['packagetype']!='bdist_wheel': continue
            bits=f['filename'][:-4].split('-')[-3:]
            rank=min((tags.get(f'{a}-{b}-{c}',999999) for a in bits[0].split('.') for b in bits[1].split('.') for c in bits[2].split('.')),default=999999)
            if rank<999999: choices.append((rank,f))
        if not choices: raise RuntimeError(f'No compatible wheel: {name}')
        f=min(choices,key=lambda x:x[0])[1]
        rows.append(dict(name=name,version=version,filename=f['filename'],url=f['url'],
                         size=f['size'],sha256=f['digests']['sha256'],requires=data['info']['requires_dist']))
    out=dict(packages=rows,metadata_download_bytes=received,wheel_download_bytes=sum(r['size'] for r in rows),
             expanded_bytes=None,budget_limit=LIMIT,disk_floor=FLOOR,root_output_reserve=RESERVE,
             free_bytes=shutil.disk_usage(ROOT).free)
    (REPORT/'PLAN.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in out.items() if k!='packages'},indent=2))
    for r in rows: print(r['filename'],r['size'])

if __name__=='__main__': plan()
