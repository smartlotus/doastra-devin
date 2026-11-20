from pathlib import Path
import email.parser
import importlib.metadata
import json
import subprocess
import zipfile

base=Path('/content/doastra_can_c1_prepare_v1/dependency_revision')
site=base/'venv/lib/python3.13/site-packages'
installed={d.metadata['Name'].lower().replace('_','-'):d.version for d in importlib.metadata.distributions(path=[str(site)])}
rows=[]
for p in sorted((base/'wheelhouse').glob('*.whl')):
    with zipfile.ZipFile(p) as z:
        names=[n for n in z.namelist() if n.count('/')==1 and n.endswith('.dist-info/METADATA')]
        m=email.parser.BytesParser().parsebytes(z.read(names[0]))
    rows.append(dict(name=m['Name'],version=m['Version'],filename=p.name,installed_version=installed.get(m['Name'].lower().replace('_','-'))))
counts={}
for r in rows:counts.setdefault(r['name'].lower().replace('_','-'),[]).append(r['version'])
disk=subprocess.run(['du','-sb',str(base)],capture_output=True,text=True,timeout=20)
print(json.dumps(dict(installed=installed,duplicate_cached_versions={k:v for k,v in counts.items() if len(v)>1},forbidden=[k for k in installed if k in ('torch','torchvision','lerobot','tensorflow','transformers')],rows=rows,cache_bytes_du=disk.stdout,osmesa_preinstalled=Path('/usr/lib/x86_64-linux-gnu/libOSMesa.so.6').exists()),indent=2))
