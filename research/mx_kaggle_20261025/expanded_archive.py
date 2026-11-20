"""Rebuild exact original TAR bytes from an expanded provider file mount."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile

from .environment import inside,read,sha

SCHEMA='mx.original-tar-layout.v1'
MAX_FRAMING=4*1024**2


def layout(archive,expected):
    """Retain original framing; file content remains in the existing dataset."""
    archive=Path(archive);rows=[];seen=set();position=0;framing=0;whole=hashlib.sha256()
    with tarfile.open(archive,'r:') as tar,archive.open('rb') as source:
        for member in tar.getmembers():
            inside(Path('/layout'),member.name)
            if not member.isfile() or member.name in seen or member.offset_data<position:
                raise ValueError('Only unique regular original TAR members supported')
            seen.add(member.name)
            count=member.offset_data-position;framing+=count
            if framing>MAX_FRAMING:raise ValueError('Original TAR framing exceeds small layout budget')
            before=source.read(count)
            if len(before)!=count:raise ValueError('Truncated TAR framing')
            whole.update(before);digest=hashlib.sha256();remaining=member.size
            while remaining:
                block=source.read(min(8*1024**2,remaining))
                if not block:raise ValueError('Truncated TAR member')
                whole.update(block);digest.update(block);remaining-=len(block)
            rows.append(dict(name=member.name,bytes=member.size,sha256=digest.hexdigest(),
                before_base64=base64.b64encode(before).decode('ascii')))
            position=member.offset_data+member.size
        tail=source.read(MAX_FRAMING-framing+1)
        if len(tail)+framing>MAX_FRAMING or source.read(1):raise ValueError('Original TAR trailing framing exceeds budget')
        whole.update(tail);position+=len(tail)
    if position!=expected['bytes'] or whole.hexdigest()!=expected['sha256']:
        raise ValueError('Original TAR identity differs')
    return dict(schema=SCHEMA,archive=expected,files=rows,tail_base64=base64.b64encode(tail).decode('ascii'))


def replay(value,open_member,write):
    """Stream bytes through a bounded caller's sink; validate every member/TAR."""
    if value.get('schema')!=SCHEMA or not value['files']:raise ValueError('Original TAR layout required')
    whole=hashlib.sha256();total=0;framing=0;seen=set()
    def emit(block):
        nonlocal total
        total+=len(block)
        if total>value['archive']['bytes']:raise ValueError('Rebuilt TAR exceeds bound')
        write(block);whole.update(block)
    for row in value['files']:
        inside(Path('/layout'),row['name'])
        if row['name'] in seen or type(row['bytes']) is not int or row['bytes']<0:
            raise ValueError('Invalid or duplicate TAR member')
        seen.add(row['name']);before=base64.b64decode(row['before_base64'],validate=True)
        framing+=len(before)
        if framing>MAX_FRAMING:raise ValueError('Framing exceeds bound')
        emit(before);digest=hashlib.sha256();remaining=row['bytes']
        with open_member(row['name']) as source:
            while remaining:
                block=source.read(min(8*1024**2,remaining))
                if not block:raise ValueError('Mounted member truncated')
                remaining-=len(block);digest.update(block);emit(block)
            if source.read(1):raise ValueError('Mounted member has extra bytes')
        if digest.hexdigest()!=row['sha256']:raise ValueError('Mounted member hash differs')
    tail=base64.b64decode(value['tail_base64'],validate=True)
    if framing+len(tail)>MAX_FRAMING:raise ValueError('Tail exceeds bound')
    emit(tail)
    result=dict(bytes=total,sha256=whole.hexdigest())
    if result!=value['archive']:raise ValueError('Rebuilt original TAR identity differs')
    return result


def rebuild(mount,layout_path,expected_layout_sha,target):
    if sha(layout_path)!=expected_layout_sha:raise ValueError('Caller-frozen layout SHA required')
    mount,target=Path(mount).resolve(),Path(target)
    if target.exists() or target.with_name(target.name+'.partial').exists():
        raise FileExistsError('Preserve existing reconstruction attempt')
    value=read(layout_path);partial=target.with_name(target.name+'.partial')
    if shutil.disk_usage(target.parent).free<value['archive']['bytes']+1024**3:
        raise ValueError('Insufficient reconstruction space plus 1GiB reserve')
    def opened(name):
        inside(mount,name)
        path=mount/name;current=path
        while current!=mount:
            if current.is_symlink():raise ValueError('Mounted input symlink refused')
            current=current.parent
        return path.open('rb')
    with partial.open('xb') as out:
        result=replay(value,opened,out.write);out.flush();os.fsync(out.fileno())
    # Re-read the persisted file, not just the streaming input digest.
    if partial.stat().st_size!=result['bytes'] or sha(partial)!=result['sha256']:
        raise ValueError('Persisted rebuilt TAR differs')
    os.link(partial,target)  # Atomic no-replace publication, including dangling links.
    partial.unlink()
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mount',required=True);p.add_argument('--layout',required=True)
    p.add_argument('--layout-sha',required=True);p.add_argument('--target',required=True);a=p.parse_args()
    print(json.dumps(rebuild(a.mount,a.layout,a.layout_sha,a.target)))
