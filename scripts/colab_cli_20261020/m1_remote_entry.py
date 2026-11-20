"""Small reviewed remote entry; no mount, login or allocation operations."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import sys
import tarfile

config = Path('/content/m1_config.json')
if hashlib.sha256(config.read_bytes()).hexdigest() != os.environ['M1_CONFIG_SHA256']:
    raise ValueError('M1 config drift')
value = json.loads(config.read_text())
archive = Path('/content/m1_overlay.tar')
if hashlib.sha256(archive.read_bytes()).hexdigest() != value['overlay_sha256']:
    raise ValueError('M1 overlay drift')
target = Path('/content/m1_deployment')
if target.exists():
    raise ValueError('M1 deployment exists; no replay')
with tarfile.open(archive) as bundle:
    members = bundle.getmembers()
    names = [member.name for member in members]
    if set(names) != set(value['overlay_members']) or len(names) != len(set(names)):
        raise ValueError('Overlay membership drift')
    for member in members:
        path = PurePosixPath(member.name)
        if (not member.isfile() or path.is_absolute() or '..' in path.parts
                or '\\' in member.name or ':' in member.name or member.size > 128 * 1024):
            raise ValueError('Unsafe overlay member')
        raw = bundle.extractfile(member).read()
        if hashlib.sha256(raw).hexdigest() != value['overlay_members'][member.name]:
            raise ValueError('Overlay source drift')
        destination = target.joinpath(*path.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as stream:
            stream.write(raw)
sys.path.insert(0, str(target))
from scripts.colab_cli_20261020.m1_cloud import main
main(config)
