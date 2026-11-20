"""Verify a reviewed Linux wheelhouse before any installation.

This tool is deliberately read-only: it checks exact filenames, sizes and
SHA-256 values from a JSON manifest and never installs or changes packages.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path


def verify(root: Path, manifest: Path) -> dict:
    root = root.resolve(); data = json.loads(manifest.read_text(encoding='utf8'))
    rows = data.get('wheels')
    if not isinstance(rows, list) or not rows:
        raise ValueError('manifest.wheels must be a non-empty list')
    checked=[]
    for row in rows:
        name=row.get('filename'); expected=row.get('sha256'); size=row.get('bytes')
        if not isinstance(name,str) or Path(name).name != name or name.endswith('.whl') is False:
            raise ValueError('wheel filename must be a simple .whl member')
        if not isinstance(expected,str) or len(expected)!=64 or any(c not in '0123456789abcdef' for c in expected):
            raise ValueError('lowercase SHA-256 required')
        if type(size) is not int or size <= 0: raise ValueError('positive byte size required')
        path=(root/name).resolve()
        if path.parent != root: raise ValueError('wheel escapes root')
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f'byte size mismatch: {name}')
        h=hashlib.sha256();
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
        actual=h.hexdigest()
        if actual != expected: raise ValueError(f'SHA-256 mismatch: {name}')
        checked.append(dict(filename=name,bytes=size,sha256=actual))
    return dict(status='WHEELHOUSE_IDENTITY_VERIFIED',wheel_count=len(checked),wheels=checked)

if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,required=True); parser.add_argument('--manifest',type=Path,required=True)
    args=parser.parse_args(); print(json.dumps(verify(args.root,args.manifest),indent=2))
