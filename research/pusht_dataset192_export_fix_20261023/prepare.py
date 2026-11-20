"""Freeze only the successor runtime; original scientific packet stays unchanged."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = ('download.py', 'boundary.py', 'cloud_job.py', 'host.py', 'entry.py', 'prepare.py', 'launch.py', 'failure.py', 'metadata.py', 'sharded.py', 'verify_saved.py', 'readback_boundary.py')


def prepare(destination):
    destination = Path(destination).resolve()
    destination.relative_to(ROOT / 'reports/pusht_dataset192_export_fix_20261023')
    destination.mkdir(parents=True, exist_ok=False)
    members = {name: HERE / name for name in FILES}
    members['common.py'] = ROOT / 'research/pusht_dataset192_cloud_20261022/common.py'
    manifest = {name: dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                for name, p in members.items()}
    archive = destination / 'RUNTIME.tar'
    with tarfile.open(archive, 'x') as tar:
        for name, p in members.items():
            info = tarfile.TarInfo(name); raw = p.read_bytes(); info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
        raw = json.dumps(manifest, sort_keys=True).encode()
        info = tarfile.TarInfo('RUNTIME_MANIFEST.json'); info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
    proof = dict(archive=str(archive), sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                 members=manifest, scientific_packet_changed=False, VM=0)
    (destination / 'PREPARED.json').write_text(json.dumps(proof, indent=2), encoding='utf8')
    return proof


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--destination', required=True)
    print(json.dumps(prepare(p.parse_args().destination)))
