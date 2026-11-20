"""Collect small C0 evidence only, never alter the attempt or restart it."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

base=Path('/content/doastra_can_r2/file_entry_v1')
terminal=base/'attempt/FINAL_RESULT.json'
failed=base/'attempt/FINAL_FAILURE.json'
if not terminal.exists() and not failed.exists():raise RuntimeError('No terminal record; inspect, never replay')
files=[p for p in base.rglob('*') if p.is_file() and p.name!='EVIDENCE.zip']
if sum(p.stat().st_size for p in files)>16*1024**2:raise RuntimeError('Evidence exceeds frozen output cap')
manifest={p.relative_to(base).as_posix():dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for p in files:z.writestr(p.relative_to(base).as_posix(),p.read_bytes())
    z.writestr('EVIDENCE_MANIFEST.json',json.dumps(manifest,indent=2))
payload=buffer.getvalue()
with (base/'EVIDENCE.zip').open('xb') as f:f.write(payload)
print(json.dumps(dict(status='SMALL_C0_EVIDENCE_ONLY',archive=str(base/'EVIDENCE.zip'),bytes=len(payload),
      sha256=hashlib.sha256(payload).hexdigest(),files=len(files),
      terminal=json.loads((terminal if terminal.exists() else failed).read_text())),indent=2))
