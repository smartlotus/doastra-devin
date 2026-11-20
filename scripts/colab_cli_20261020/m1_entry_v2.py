"""Validate/coalesce small non-secret deployment; never packages the access token."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import sys
import tarfile

archive = Path('/content/m1_v2_payload.tar')
target = Path('/content/m1_v2_deployment')
if target.exists():
    raise ValueError('V2 deployment exists; no repeated native attempt')
with tarfile.open(archive) as bundle:
    members = bundle.getmembers()
    if len(members) > 16 or sum(item.size for item in members) > 256 * 1024:
        raise ValueError('Only a bounded small deployment is accepted')
    names = [item.name for item in members]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate member')
    raw_config = bundle.extractfile('CONFIG.json').read()
    if hashlib.sha256(raw_config).hexdigest() != os.environ['M1_CONFIG_SHA256']:
        raise ValueError('V2 config drift')
    config = json.loads(raw_config)
    if set(names) != set(config['deployment_members']) | {'CONFIG.json'}:
        raise ValueError('V2 membership drift')
    for member in members:
        path = PurePosixPath(member.name)
        if (not member.isfile() or path.is_absolute() or '..' in path.parts
                or '\\' in member.name or ':' in member.name):
            raise ValueError('Unsafe deployment')
        data = bundle.extractfile(member).read()
        if member.name != 'CONFIG.json' and hashlib.sha256(data).hexdigest() != config['deployment_members'][member.name]:
            raise ValueError('Deployment member drift')
        destination = target.joinpath(*path.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as output:
            output.write(data)
sys.path.insert(0, str(target))
from scripts.colab_cli_20261020.m1_cloud_v2 import main
main(target / 'CONFIG.json')
