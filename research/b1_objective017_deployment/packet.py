"""Build only a deterministic source overlay; no allocation, upload or training."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

ROOT = Path(__file__).resolve().parents[2]
BASE_BINDING_SHA = '0e7c9df44b412e65341dae2e4a084433caa1ee5a933fda93670b9196ab92fe39'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def safe_name(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
        raise ValueError('Unsafe member name')
    return name


def collect(root=ROOT):
    from research.b1_objective_pair_20261028.entry import load_contract
    root = Path(root)
    contract_path = root / 'reports/project_status_20261028/b1_objective017/CONTRACT_CANDIDATE.json'
    contract = load_contract(contract_path)
    base = root / '.runtime/b1_exposure_screen_20261025/qualification_packet001'
    raw = (base / 'BINDING.json').read_bytes()
    if digest(raw) != BASE_BINDING_SHA:
        raise ValueError('Historical binding changed')
    binding = json.loads(raw)
    source = (base / 'source.bin').read_bytes()
    expected = binding['assets']['source.bin']
    if len(source) != expected['bytes'] or digest(source) != expected['sha256']:
        raise ValueError('Historical source archive changed')
    members = {}
    with tarfile.open(fileobj=io.BytesIO(source)) as archive:
        for member in archive:
            name = safe_name(member.name)
            if not member.isfile() or name in members or name not in binding['source_members']:
                raise ValueError('Unexpected or repeated source member')
            data = archive.extractfile(member).read()
            if digest(data) != binding['source_members'][name]:
                raise ValueError('Historical member changed: ' + name)
            members[name] = data
    if set(members) != set(binding['source_members']):
        raise ValueError('Missing original source member')
    for name, expected_sha in contract['source_binding'].items():
        safe_name(name)
        if not name.startswith('research/') or not name.endswith('.py'):
            raise ValueError('Non-source path in source binding')
        data = (root / name).read_bytes()
        if digest(data) != expected_sha:
            raise ValueError('Frozen pair source changed: ' + name)
        # The frozen candidate binds the namespace-package initializer added
        # after the historical screen. No other reused source may drift.
        if name in members and members[name] != data and name != 'research/__init__.py':
            raise ValueError('Unexpected change to reused source: ' + name)
        members[name] = data
    if digest(members['SCHEDULE.json']) != contract['schedule']['sha256']:
        raise ValueError('Schedule differs')
    members['PAIR_CONTRACT.json'] = contract_path.read_bytes()
    return members, contract, binding


def build(destination, root=ROOT):
    members, contract, original = collect(root)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    archive_path = destination / 'pair_source.bin'
    with tarfile.open(archive_path, 'x', format=tarfile.USTAR_FORMAT) as archive:
        for name, raw in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            info.mode = 0o644
            info.mtime = 0
            archive.addfile(info, io.BytesIO(raw))
    with tarfile.open(archive_path) as archive:
        actual = {m.name: digest(archive.extractfile(m).read()) for m in archive}
    hashes = {name: digest(raw) for name, raw in members.items()}
    if actual != hashes:
        raise ValueError('Packet readback mismatch')
    receipt = {
        'status': 'SOURCE_PACKET_ONLY_NOT_LAUNCHED',
        'candidate_id': contract['candidate_id'],
        'original_binding_sha256': BASE_BINDING_SHA,
        'source_members': hashes,
        'source_bytes': archive_path.stat().st_size,
        'source_sha256': digest(archive_path.read_bytes()),
        'reuse_remote_assets': {n: original['assets'][n] for n in ('training.bin', 'state.bin')},
        'data_bytes_copied': 0,
        'provider_operations': 0,
        'budget': contract['budget'],
    }
    (destination / 'PAIR_BINDING.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    result = build(parser.parse_args().destination)
    print(json.dumps({k: result[k] for k in ('status', 'source_bytes', 'source_sha256', 'data_bytes_copied')}))
