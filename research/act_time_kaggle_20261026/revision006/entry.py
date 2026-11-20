"""Stage only new overlay paths into an already restored writable /tmp package."""
import argparse
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import subprocess


def stage(overlay_path,package_root,expected_sha):
    source=Path(overlay_path)
    if hashlib.sha256(source.read_bytes()).hexdigest()!=expected_sha:raise ValueError('Overlay bytes differ')
    root=Path(package_root).resolve()
    if root.parts[1]!='tmp' or not root.is_dir():raise ValueError('Existing /tmp restored package required')
    value=json.loads(source.read_bytes())
    if set(value)!= {'files','sha256'} or set(value['files'])!=set(value['sha256']):raise ValueError('Overlay fields differ')
    for name,body in value['files'].items():
        rel=PurePosixPath(name)
        if '..' in rel.parts or rel.is_absolute() or not name.startswith('research/act_time_kaggle_20261026/'):
            raise ValueError('Only new isolated adapters allowed')
        raw=body.encode('utf8')
        if hashlib.sha256(raw).hexdigest()!=value['sha256'][name]:raise ValueError('Member hash differs')
        target=root.joinpath(*rel.parts)
        if target.exists():
            if target.read_bytes()!=raw:raise ValueError('Never replace original package file')
            continue
        target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        with target.open('xb') as stream:stream.write(raw)
        os.chmod(target,0o600)
    return dict(status='NEW_OVERLAY_STAGED_NO_SCIENCE',members=len(value['files']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--overlay',required=True);p.add_argument('--sha256',required=True)
    p.add_argument('--package-root',required=True)
    a=p.parse_args();print(json.dumps(stage(a.overlay,a.package_root,a.sha256)))
