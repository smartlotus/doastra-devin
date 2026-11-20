"""Offline, immutable run006 continuation packet; no provider or torch calls."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import io
import json
import tarfile

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'reports/smolvla_kaggle_20261026'
SOURCE = ROOT / 'reports/smolvla_base250_20261023_readback_fix/source'
META = ROOT / 'reports/smolvla_partial_resume_20261023/metadata_read_001'
SAVED = ROOT / '.runtime/smolvla_recovery_20261025/restored'
PAYLOAD = ROOT / '.runtime/smolvla_colab_20261021/payload'

def read(path):
    return json.loads(Path(path).read_bytes())

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def encoded(value):
    return json.dumps(value, indent=2, allow_nan=False).encode()

def safe_name(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
        raise ValueError('Unsafe archive path')
    return p

def build(destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    receipt = read(ROOT / 'reports/smolvla_recovery_20261025/READBACK.json')
    terminal = read(ROOT / 'reports/smolvla_base250_20261023_readback_fix/RUN006_TERMINAL_AUDIT.json')
    if terminal['release']['status'] != 'RELEASE_CONFIRMED':
        raise ValueError('Original owner closure missing')
    members = {}
    for name, expected in receipt['members'].items():
        path = SAVED / name
        if sha(path) != expected:
            raise ValueError('Recovered member drift: ' + name)
        members[name] = path
    capsule = SAVED / 'runs/cloud/checkpoints/recovery_00001_step_0000.pt'
    if sha(capsule) != receipt['capsule']['sha256'] or capsule.stat().st_size != receipt['capsule']['bytes']:
        raise ValueError('Capsule drift')
    members['runs/cloud/checkpoints/' + capsule.name] = capsule
    budget = read(SAVED / 'runs/cloud/BUDGET.json')
    if budget != terminal['budget']:
        raise ValueError('Final pause ledger drift')
    manifest = read(META / 'SOURCE_MANIFEST.json')
    # Retain exact original manifest, including its historical PREPARED budget hash.
    # Frozen verify_inputs deliberately excludes mutable runs/ entries.
    for name, expected in manifest.items():
        if name.startswith('runs/'):
            continue
        if name == 'plans/cloud/CONTRACT.json':
            value = encoded(read(SOURCE / 'RUNTIME_OVERLAY.json')['contract'])
        else:
            matches = [p for p in (SOURCE / name, PAYLOAD / name) if p.is_file() and sha(p) == expected]
            if not matches:
                raise ValueError('No exact frozen source: ' + name)
            value = matches[0]
        digest = hashlib.sha256(value).hexdigest() if isinstance(value, bytes) else sha(value)
        if digest != expected:
            raise ValueError('Frozen source drift: ' + name)
        members[name] = value
    for path in SOURCE.iterdir():
        if path.is_file() and path.suffix in ('.py', '.json') and path.name not in members:
            members[path.name] = path
    for name in ('SOURCE_MANIFEST.json', 'INPUT_MANIFEST.json', 'ENVIRONMENT.json'):
        members[name] = META / name
    transport = ROOT / 'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/drive_transport.py'
    if sha(transport) != read(SOURCE / 'INPUT_BINDINGS.json')['transport_source_sha256']:
        raise ValueError('Shared transport drift')
    members['drive_transport.py'] = transport
    members['resume_entry.py'] = Path(__file__).with_name('resume_entry.py')
    inventory = {}
    for name, value in members.items():
        safe_name(name)
        inventory[name] = {'bytes': len(value) if isinstance(value, bytes) else value.stat().st_size,
                           'sha256': hashlib.sha256(value).hexdigest() if isinstance(value, bytes) else sha(value)}
    members['CONTINUATION_MANIFEST.json'] = encoded({'schema': 1, 'files': inventory,
        'original_run': 'reports/smolvla_base250_20261023_readback_fix/run_006',
        'remaining_base_roots': list(range(18103007, 18103012)), 'remaining_optimizer_updates': 250,
        'remaining_candidate_episodes': 12, 'fresh_vm_restore_verified': False})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, 'x') as archive:
        for name, value in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size = len(value) if isinstance(value, bytes) else value.stat().st_size
            info.mode = 0o644
            if isinstance(value, bytes):
                archive.addfile(info, io.BytesIO(value))
            else:
                with value.open('rb') as stream:
                    archive.addfile(info, stream)
    return {'packet': str(destination), 'bytes': destination.stat().st_size, 'sha256': sha(destination),
            'members': len(members), 'recovery_members': len(receipt['members']),
            'capsule': receipt['capsule'], 'scientific_used': budget['used'],
            'final_spent_s': budget['spent_s'], 'external_inputs': read(SOURCE / 'INPUT_BINDINGS.json'),
            'native_overlay': read(SOURCE / 'NATIVE_OVERLAY_BINDING.json'),
            'provider_calls': 0, 'model_constructions': 0}

def unpack(packet, destination, expected_sha):
    packet, destination = Path(packet), Path(destination)
    if sha(packet) != expected_sha:
        raise ValueError('Packet SHA mismatch')
    if destination.exists():
        raise FileExistsError('Fresh destination required')
    with tarfile.open(packet) as archive:
        entries = archive.getmembers()
        names = [m.name for m in entries]
        if len(set(names)) != len(names):
            raise ValueError('Duplicate archive member')
        for m in entries:
            safe_name(m.name)
            if not m.isfile():
                raise ValueError('Only regular files allowed')
        manifest = json.load(archive.extractfile('CONTINUATION_MANIFEST.json'))
        if set(names) != set(manifest['files']) | {'CONTINUATION_MANIFEST.json'}:
            raise ValueError('Archive closure mismatch')
        destination.mkdir(parents=True)
        for m in entries:
            path = destination / m.name
            path.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with archive.extractfile(m) as source, path.open('xb') as out:
                for block in iter(lambda: source.read(4 * 1024**2), b''):
                    h.update(block)
                    out.write(block)
            if m.name in manifest['files']:
                bound = manifest['files'][m.name]
                if h.hexdigest() != bound['sha256'] or m.size != bound['bytes']:
                    raise ValueError('Member mismatch; retain failed destination')
    return {'restored_members': len(entries), 'all_member_hashes_verified': True}

def hydrate_inputs(source_archive, destination):
    """Consume an existing verified source archive, never its old run state."""
    destination = Path(destination)
    binding = read(destination/'INPUT_BINDINGS.json')['source']
    source_archive = Path(source_archive)
    if source_archive.stat().st_size != binding['bytes'] or sha(source_archive) != binding['sha256']:
        raise ValueError('Original source archive required')
    required = {r['path']:r for r in read(destination/'INPUT_MANIFEST.json')}
    with tarfile.open(source_archive) as archive:
        entries = archive.getmembers()
        names = [m.name for m in entries]
        if len(set(names)) != len(names): raise ValueError('Duplicate source member')
        table = {m.name:m for m in entries}
        for name,row in required.items():
            safe_name(name)
            m = table.get(name)
            if m is None or not m.isfile() or m.size != row['bytes']:
                raise ValueError('Missing or invalid frozen input: '+name)
            if (destination/name).exists(): raise FileExistsError(destination/name)
        for name,row in required.items():
            path=destination/name;path.parent.mkdir(parents=True,exist_ok=True)
            with archive.extractfile(table[name]) as src, path.open('xb') as out:
                for block in iter(lambda:src.read(4*1024**2),b''):out.write(block)
            if sha(path)!=row['sha256']:raise ValueError('Input mismatch; retain failed destination')
    return {'inputs_restored':len(required),'all_input_hashes_verified':True,'historical_run_overwritten':False}

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build'); b.add_argument('destination')
    u = sub.add_parser('unpack'); u.add_argument('packet'); u.add_argument('destination'); u.add_argument('--sha256', required=True)
    h = sub.add_parser('hydrate-inputs'); h.add_argument('source_archive'); h.add_argument('destination')
    args = p.parse_args()
    if args.command == 'build': result=build(args.destination)
    elif args.command == 'unpack': result=unpack(args.packet,args.destination,args.sha256)
    else: result=hydrate_inputs(args.source_archive,args.destination)
    print(json.dumps(result, indent=2))
