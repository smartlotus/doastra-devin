"""Install the original selection bytes from a verified dataset TAR, never regenerate them."""
import hashlib
from pathlib import Path
import tarfile
from research.act_time_20261021.formal_contract import read, file_sha


def restore(archive, manifest_path, destination, expected_archive):
    archive, destination = Path(archive), Path(destination)
    if (archive.stat().st_size != expected_archive['bytes']
            or file_sha(archive) != expected_archive['sha256']):
        raise ValueError('Original full dataset TAR identity required')
    m=read(manifest_path)
    name=m['data']['selection_asset']
    if name!='data/SELECTION_24_96.json':raise ValueError('Original selection asset required')
    rows=[r for r in m['assets'] if r['relative_path']==name]
    if len(rows)!=1:raise ValueError('Unique original selection identity required')
    row=rows[0]
    if not 0<row['size_bytes']<=1024**2:raise ValueError('Bounded selection metadata required')
    with tarfile.open(archive) as tf:
        members=[v for v in tf.getmembers() if v.name==name]
        if len(members)!=1 or not members[0].isfile() or members[0].size!=row['size_bytes']:
            raise ValueError('Unique regular selection member required')
        raw=tf.extractfile(members[0]).read()
    if hashlib.sha256(raw).hexdigest()!=row['sha256']:
        raise ValueError('Original selection bytes differ')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('xb') as f:f.write(raw)
    return dict(status='ORIGINAL_SELECTION_BYTES_RESTORED',bytes=len(raw),sha256=row['sha256'])
