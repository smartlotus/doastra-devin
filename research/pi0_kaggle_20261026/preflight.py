"""Portable CPU-only readiness evidence. Never submits or starts scientific work."""
import argparse
import ctypes.util
import hashlib
import importlib.util
import json
import platform
from pathlib import Path, PurePosixPath
import tarfile


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_archive(path, receipt):
    if path.stat().st_size != receipt['bytes'] or sha(path) != receipt['sha256']:
        raise ValueError('platform archive identity mismatch')
    seen = set()
    with tarfile.open(path) as archive:
        for member in archive:
            name = member.name
            p = PurePosixPath(name)
            if (not member.isfile() or p.is_absolute() or '..' in p.parts
                    or '\\' in name or ':' in name or name in seen):
                raise ValueError('unsafe or duplicate platform member')
            seen.add(name)
            if name not in receipt['members']:
                raise ValueError('unregistered platform member: ' + name)
            with archive.extractfile(member) as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != receipt['members'][name]:
                raise ValueError('platform member mismatch: ' + name)
        if seen != set(receipt['members']):
            raise ValueError('missing platform members')
    return len(seen)


def inspect(packet):
    read = lambda name: json.loads((packet / name).read_text(encoding='utf8'))
    receipt = read('PLATFORM_RECEIPT.json')
    members = verify_archive(packet / 'science_platform_006.tar', receipt)
    contract = read('SCIENCE_CONTRACT.json')
    hardware = read('HARDWARE.json')
    if sha(packet / 'SCIENCE_CONTRACT.json') != hardware['contract']['sha256']:
        raise ValueError('scientific contract differs')
    if contract['training']['updates'] != 250 or contract['evaluation']['per_endpoint_cases'] != 12:
        raise ValueError('scientific budget differs')
    return dict(status='CPU_PACKAGE_VERIFIED_NOT_ADMITTED', members_verified=members,
                python=platform.python_version(), os=platform.system(),
                osmesa_library=ctypes.util.find_library('OSMesa'),
                required=hardware['requirements'],
                available_modules={m: importlib.util.find_spec(m) is not None
                                   for m in ('numpy', 'torch', 'mujoco', 'psutil')},
                optimizer_updates=0, native_controls=0, provider_calls=0,
                model_constructions=0, hardware_observed=False, admitted=False,
                remaining=['actual A100 native BF16 and capacity admission',
                           'Kaggle private short-access exchange with renewal and persistence',
                           'provider-native single owner identity and closeout binding',
                           'exact environment restoration and native qualification'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--packet', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = inspect(args.packet.resolve())
    with args.output.open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))
