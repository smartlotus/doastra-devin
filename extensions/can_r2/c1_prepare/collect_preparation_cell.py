"""Small terminal environment evidence; excludes environments/data/wheels."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

base=Path('/content/doastra_can_c1_prepare_v1')
current=base/'dependency_revision/run_buildtools_revision/FINAL_RESULT.json'
if not current.exists():raise RuntimeError('Preparation still has no terminal record; do not replay')
files=[]
for prefix in (base,base/'bootstrap_revision',base/'dependency_revision'):
    files += [p for p in prefix.glob('*.json') if p.is_file()]
    for run in sorted(prefix.glob('run*')):
        if run.is_dir():files += [p for p in run.rglob('*') if p.is_file() and p.suffix in ('.json','.log','.py')]
    log=prefix/'worker.log'
    if log.exists():files.append(log)
    files += [p for p in prefix.glob('*worker.log') if p.is_file()]
files=sorted(set(files));assert sum(p.stat().st_size for p in files)<32*1024**2
manifest={p.relative_to(base).as_posix():dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for p in files:z.writestr(p.relative_to(base).as_posix(),p.read_bytes())
    z.writestr('EVIDENCE_MANIFEST.json',json.dumps(manifest,indent=2))
raw=buffer.getvalue();path=base/'PREPARATION_EVIDENCE.zip'
with path.open('xb') as f:f.write(raw)
print(json.dumps(dict(status='TERMINAL_SMALL_ENVIRONMENT_EVIDENCE',path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),files=len(files),final=json.loads(current.read_text())),indent=2))
