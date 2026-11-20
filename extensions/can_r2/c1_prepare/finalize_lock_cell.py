"""Bounded metadata-only lock repair; old failed preparation remains immutable."""
from pathlib import Path
import email.parser
import hashlib
import importlib.metadata
import json
import time
import zipfile

deadline = 1792541427.4926486
assert time.time() < deadline - 15, 'Closeout reserve reached'
base = Path('/content/doastra_can_c1_prepare_v1/dependency_revision')
out = base / 'lock_finalization'
out.mkdir()
site = base / 'venv/lib/python3.13/site-packages'
installed = {d.metadata['Name'].lower().replace('_', '-'): d.version
             for d in importlib.metadata.distributions(path=[str(site)])}
assert not set(installed).intersection(('torch','torchvision','lerobot','tensorflow','transformers'))
selected = {}; excluded = []
for p in sorted((base / 'wheelhouse').glob('*.whl')):
    assert time.time() < deadline - 10
    with zipfile.ZipFile(p) as z:
        names = [n for n in z.namelist() if n.count('/') == 1 and n.endswith('.dist-info/METADATA')]
        assert len(names) == 1
        m = email.parser.BytesParser().parsebytes(z.read(names[0]))
    name = m['Name'].lower().replace('_', '-')
    row = dict(name=name,version=m['Version'],filename=p.name,bytes=p.stat().st_size,
               sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    if installed.get(name) != row['version']:
        excluded.append(row)
        continue
    assert name not in selected
    selected[name] = row
assert set(selected) == set(installed)
result = dict(status='INSTALLED_METADATA_LOCKED_ONLY',epoch=time.time(),
              installed=installed,selected=list(selected.values()),excluded_cache_versions=excluded,
              native_calls=0,osmesa_qualified=False,environment_archive_created=False,
              drive_persistence='NOT_ESTABLISHED',prior_failure_preserved=True)
with (out / 'LOCK_RESULT.json').open('x') as f: json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
