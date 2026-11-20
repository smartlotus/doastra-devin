"""Small offline packet: verified existing sources and seven exact inputs only."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT/'reports/can_kaggle_20261026/cloud026'
PREFIX = 'research/can_kaggle_20261026/'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(destination):
    destination = Path(destination).resolve()
    destination.relative_to(REPORT.resolve())
    if destination == REPORT.resolve() or destination.exists():
        raise ValueError('Fresh cloud026 report child required')
    old = ROOT/'reports/can_kaggle_20261026/resume_20261028/successor021'
    candidate_path = old/'CONTRACT_CANDIDATE.json'
    if sha(candidate_path) != '96e57fc47f58f4c9547a3365fbbb3d53093d2d164fc35ebfb58b55832020427c':
        raise ValueError('Successor021 candidate changed')
    contract = json.loads(candidate_path.read_bytes())
    files = {}
    for rel, digest in contract['source_files'].items():
        path = old/'source'/rel
        if sha(path) != digest:
            raise ValueError('Successor source changed')
        files['source/'+rel] = path.read_bytes()
    for rel in ('controller021/owned_controller.py', 'lifecycle022/transport.py',
                'lifecycle023/lifecycle.py', 'cloud025/controller.py',
                'cloud026/bootstrap.py'):
        files['source/'+PREFIX+rel] = (ROOT/PREFIX/rel).read_bytes()
    restore = ROOT/PREFIX/'runtime011_cloud'
    manifest = json.loads((restore/'SOURCE_SHA256.json').read_bytes())
    for row in manifest['files']:
        path = restore/row['path']
        if sha(path) != row['sha256'] or path.stat().st_size != row['bytes']:
            raise ValueError('Original bootstrap bytes changed')
        files['source/'+PREFIX+'runtime011_cloud/'+row['path']] = path.read_bytes()
    files['source/'+PREFIX+'runtime011_cloud/SOURCE_SHA256.json'] = (restore/'SOURCE_SHA256.json').read_bytes()
    for name in ('PARENT_REFERENCE.json','DRIVE_NAMESPACE_CAN.json'):
        files[name] = (old/name).read_bytes()
    if len(contract['input_files']) != 7:
        raise ValueError('Exact seven inputs required')
    for name, row in contract['input_files'].items():
        path = old/'inputs'/name
        if sha(path) != row['sha256'] or path.stat().st_size != row['bytes']:
            raise ValueError('Frozen input differs')
        files['inputs/'+name] = path.read_bytes()
    contract['source_files'] = {k.removeprefix('source/'):hashlib.sha256(v).hexdigest()
                               for k,v in files.items() if k.startswith('source/')}
    files['CONTRACT_CANDIDATE.json'] = (json.dumps(contract,indent=2)+'\n').encode()
    destination.mkdir(parents=True)
    for name, raw in files.items():
        path = destination/'packet'/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(raw)
    inventory = {k:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for k,v in files.items()}
    (destination/'packet/PACKET.json').write_text(json.dumps(dict(files=inventory),indent=2)+'\n')
    with tarfile.open(destination/'source026.tar','x') as tar:
        for path in sorted((destination/'packet').rglob('*')):
            if path.is_file():
                tar.add(path,arcname=path.relative_to(destination/'packet').as_posix(),recursive=False)
    receipt = dict(status='OFFLINE_SOURCE_PACKET_ONLY',files=len(files),
        payload_bytes=sum(map(len,files.values())),archive_sha256=sha(destination/'source026.tar'),
        archive_bytes=(destination/'source026.tar').stat().st_size,
        packet_sha256=sha(destination/'packet/PACKET.json'),
        candidate_sha256=sha(destination/'packet/CONTRACT_CANDIDATE.json'),
        native_executed=False,provider_calls=0)
    (destination/'BUILD.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


if __name__ == '__main__':
    print(json.dumps(build(REPORT/'packet001'),indent=2))
