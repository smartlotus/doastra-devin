from pathlib import Path
import hashlib
import io
import json
import zipfile

b=Path('/content/doastra_can_c1_recovery_v3')
assert (b/'run/FINAL_RESULT.json').exists()
files=[p for p in b.glob('*.json') if p.is_file()]
files += [p for p in (b/'run').rglob('*') if p.is_file() and p.suffix in ('.json','.log')]
if (b/'worker.log').exists():files.append(b/'worker.log')
assert sum(p.stat().st_size for p in files)<16*1024**2
manifest={p.relative_to(b).as_posix():dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for p in files:z.writestr(p.relative_to(b).as_posix(),p.read_bytes())
    z.writestr('EVIDENCE_MANIFEST.json',json.dumps(manifest,indent=2))
raw=buf.getvalue();path=b/'EVIDENCE.zip'
with path.open('xb') as f:f.write(raw)
print(json.dumps(dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),files=len(files))))
