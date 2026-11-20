"""Caller-selected private sink, adapting Can's already verified SDK capture pattern."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid


def _native(args):
    value = subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=20)
    if value.returncode:
        raise OSError('Private ACL operation failed')
    return value.stdout


def protect(directory, verify=False):
    directory = Path(directory)
    windows = sys.platform=='win32' or bool(re.match(r'^/mnt/[a-z]/',str(directory)))
    if not windows:
        if directory.stat().st_mode & 0o777 != 0o700:
            raise OSError('Private directory must be mode 0700')
        if verify and any(p.stat().st_mode & 0o777 != 0o600 for p in directory.iterdir() if p.is_file()):
            raise OSError('Private files must be mode 0600')
        return dict(verified=True,kind='POSIX_0700_0600')
    native = lambda p: str(p) if sys.platform=='win32' else _native(['wslpath','-w',str(p)]).decode().strip()
    sid = re.search(r'S-1-\d+(?:-\d+)+',_native(['whoami.exe','/user','/fo','csv','/nh']).decode(errors='replace'))
    if not sid:raise OSError('Windows owner SID unavailable')
    owner = sid.group()
    if not verify:
        _native(['icacls.exe',native(directory),'/inheritance:r','/grant:r',
                 '*'+owner+':(OI)(CI)F','*S-1-5-18:(OI)(CI)F','/q'])
    proof = directory/('acl_'+uuid.uuid4().hex+'.txt')
    _native(['icacls.exe',native(directory),'/save',native(proof),'/t','/q'])
    raw = proof.read_bytes()
    text = raw.decode('utf-16') if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else raw.decode('utf-16-le')
    rows = [line.strip() for line in text.splitlines() if line.strip().startswith('D:')]
    if not rows or 'P' not in rows[0].split('(',1)[0]:raise OSError('Private inheritance not blocked')
    for row in rows:
        aces = re.findall(r'\(([^()]*)\)',row.split('S:',1)[0])
        if not aces:raise OSError('No private DACL rules')
        for ace in aces:
            fields = ace.split(';')
            if len(fields)!=6 or fields[0]!='A' or fields[-1] not in (owner,'SY','S-1-5-18'):
                raise OSError('Unexpected private ACL principal')
    return dict(verified=True,kind='WINDOWS_OWNER_SYSTEM_ACL',acl_sha256=hashlib.sha256(raw).hexdigest())


def make_capture(private_root):
    """No credentials are read; only the full SDK model supplied by the caller."""
    root = Path(private_root).resolve()
    def capture(response, phase, requested_epoch):
        raw = (json.dumps(response.model_dump(mode='json',by_alias=True),
                         sort_keys=True,allow_nan=False)+'\n').encode('utf8')
        if len(raw)>256*1024:raise ValueError('SDK response exceeds bounded capture size')
        directory = root/uuid.uuid4().hex
        directory.mkdir(parents=True,exist_ok=False,mode=0o700)
        os.chmod(directory,0o700)
        protect(directory)
        path = directory/'SDK_RETURN.json'
        fd = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        if path.read_bytes()!=raw:raise OSError('Complete SDK readback differs')
        protection = protect(directory,verify=True)
        return dict(private_path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
                    private_protection=protection,phase=phase,requested_epoch=requested_epoch,
                    captured_epoch=time.time())
    return capture
