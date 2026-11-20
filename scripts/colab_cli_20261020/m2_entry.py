"""Bounded nonsecret payload entry; the bootstrap access credential stays separate."""
from pathlib import Path,PurePosixPath
import hashlib
import json
import os
import sys
import tarfile

def extract_payload(archive_path,target,expected_config_sha):
    target=Path(target)
    if target.exists():raise ValueError('Existing M2 deployment; no repeat')
    with tarfile.open(archive_path) as archive:
        members=archive.getmembers();names=[m.name for m in members]
        if len(members)>24 or len(names)!=len(set(names)) or sum(m.size for m in members)>256*1024:
            raise ValueError('Small deployment member/size limit')
        raw=archive.extractfile('CONFIG.json').read()
        if hashlib.sha256(raw).hexdigest()!=expected_config_sha:raise ValueError('M2 config drift')
        config=json.loads(raw)
        if set(names)!=set(config['payload_members'])|{'CONFIG.json'}:raise ValueError('M2 member drift')
        for member in members:
            path=PurePosixPath(member.name)
            if not member.isfile() or path.is_absolute() or '..' in path.parts or '\\' in member.name or ':' in member.name:
                raise ValueError('Unsafe deployment member')
            data=archive.extractfile(member).read()
            if member.name!='CONFIG.json' and hashlib.sha256(data).hexdigest()!=config['payload_members'][member.name]:
                raise ValueError('M2 member source drift')
            output=target.joinpath(*path.parts);output.parent.mkdir(parents=True,exist_ok=True)
            with output.open('xb') as stream:stream.write(data)
    return config


def main():
    target=Path('/content/m2_deployment')
    extract_payload('/content/m2_payload.tar',target,os.environ['M2_CONFIG_SHA256'])
    sys.path.insert(0,str(target))
    from m2_collect_cloud import main as run
    run(target/'CONFIG.json')


if __name__=='__main__':main()
