"""Unrun local revision: retain nested publication failures without public secrets.

No server, CLI, credentials or scientific worker is started by this module.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
import uuid

ROOT=Path(__file__).resolve().parents[2]


def protect_directory(private,verify_only=False,expected_files=('stdout.txt','stderr.txt','traceback.txt')):
    private=Path(private)
    windows_path=sys.platform=='win32' or (sys.platform=='linux' and str(private).startswith('/mnt/c/'))
    if not windows_path and private.stat().st_mode & 0o777==0o700:
        if verify_only:
            if any(path.stat().st_mode & 0o777!=0o600 for path in private.iterdir() if path.is_file()):raise OSError('Private POSIX evidence mode differs')
        return dict(kind='POSIX_0700_DIRECTORY_0600_FILES',verified=True,posix_mode_claimed=True)
    if not windows_path:raise OSError('No verified private evidence permission backend')
    base=(ROOT/'.runtime/can_publication_evidence_r2/private').resolve()
    if private.resolve().parent!=base or not re.fullmatch(r'\d+_[a-f0-9]{8}',private.name):raise OSError('Exact private evidence child required')
    to_windows=lambda path:str(path) if sys.platform=='win32' else 'C:'+str(path)[len('/mnt/c'):].replace('/',chr(92))
    def native(args):
        child=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        try:stdout,stderr=child.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            child.kill();child.communicate();raise OSError('Local private ACL command timed out') from None
        if child.returncode:raise OSError('Native private ACL command failed; no raw log admitted')
        return stdout
    identity=native(['whoami.exe','/user','/fo','csv','/nh']).decode('utf8',errors='replace')
    match=re.search(r'S-1-\d+(?:-\d+)+',identity)
    if match is None:raise OSError('Windows owner SID unavailable')
    owner=match.group();target=to_windows(private)
    if not verify_only:
        native(['icacls.exe',target,'/reset','/q'])
        native(['icacls.exe',target,'/inheritance:r','/grant:r','*'+owner+':(OI)(CI)F','*S-1-5-18:(OI)(CI)F','/q'])
    proof=private/('.acl_'+uuid.uuid4().hex+'.txt')
    native(['icacls.exe',target,'/save',to_windows(proof),'/t','/q'])
    raw=proof.read_bytes();text=raw.decode('utf-16') if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else raw.decode('utf-16-le')
    rows=[line.strip() for line in text.splitlines() if line.strip().startswith('D:')]
    if not rows or 'P' not in rows[0].split('(',1)[0]:raise OSError('Private directory inheritance not blocked')
    for row in rows:
        # Mandatory integrity labels in S: neither grant nor deny DACL access.
        aces=re.findall(r'\(([^()]*)\)',row.split('S:',1)[0])
        if not aces:raise OSError('No private access rules verified')
        for ace in aces:
            fields=ace.split(';')
            if len(fields)!=6 or fields[0]!='A' or fields[-1] not in (owner,'SY','S-1-5-18'):raise OSError('Unexpected private ACL principal or rule')
    return dict(kind='WINDOWS_OWNER_SYSTEM_ACL_EQUIVALENT',verified=True,directory_inheritance_blocked=True,
                principals=['OWNER','SYSTEM'],files_checked=sum((private/name).exists() for name in expected_files),
                posix_mode_claimed=False,backend='Native whoami/icacls; no script policy change')


def capture_sdk_response(report,response,phase,started_epoch):
    """Complete real SDK model bytes privately durable before proof/alias writes."""
    report=Path(report).resolve();report.relative_to(ROOT.resolve())
    if phase not in ('ASSIGN_RETURN','EXACT_UUID_GET_RETURN'):raise ValueError('Exact SDK return phase required')
    payload=response.model_dump(mode='json',by_alias=True)
    raw=(json.dumps(payload,indent=2,allow_nan=False)+'\n').encode('utf8')
    if len(raw)>256*1024:raise ValueError('SDK model exceeds bounded private response cap')
    key=str(time.time_ns())+'_'+uuid.uuid4().hex[:8]
    private=ROOT/'.runtime/can_publication_evidence_r2/private'/key
    private.mkdir(parents=True,exist_ok=False);os.chmod(private,0o700)
    protect_directory(private,expected_files=('SDK_RETURN.json',))
    path=private/'SDK_RETURN.json';fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb') as handle:handle.write(raw);handle.flush();os.fsync(handle.fileno())
    if path.read_bytes()!=raw:raise OSError('Private complete SDK return readback differs')
    protection=protect_directory(private,verify_only=True,expected_files=('SDK_RETURN.json',))
    receipt=dict(status='COMPLETE_SDK_RETURN_PRIVATE_FSYNC_BEFORE_ALIAS',phase=phase,
                 started_epoch=started_epoch,captured_epoch=time.time(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
                 private_path=path.relative_to(ROOT).as_posix(),private_protection=protection,
                 serializer='model_dump(mode=json,by_alias=True); entire returned model',raw_values_public=False)
    public=report/('SDK_CAPTURE_'+key+'.json')
    with public.open('x',encoding='utf8') as handle:json.dump(receipt,handle,indent=2);handle.flush();os.fsync(handle.fileno())
    return receipt


def sanitized(value):
    value=re.sub(r'https?://[^\s\"\x27<>]+','[URL_REDACTED]',value)
    value=re.sub(r'(?i)Bearer\s+[^\s\"\x27,;}]+','Bearer [REDACTED]',value)
    value=re.sub(r'ya29\.[A-Za-z0-9_.-]+','[ACCESS_REDACTED]',value)
    value=re.sub(r'eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+','[JWT_REDACTED]',value)
    return re.sub(r'''(?i)(["']?(?:access_token|refresh_token|id_token|authorization)["']?\s*[:=]\s*)("[^"]*"|'[^']*'|[^\s,;}]+)''',r'\1"[REDACTED]"',value)


def _record(report,phase,started_epoch,*,status,error_type,returncode,message,stdout,stderr,traceback_text):
    report=Path(report).resolve();report.relative_to(ROOT.resolve())
    if not re.fullmatch(r'[A-Z0-9_]{1,64}',phase):raise ValueError('Fixed phase label required')
    now=time.time();key=str(time.time_ns())+'_'+uuid.uuid4().hex[:8]
    private=ROOT/'.runtime/can_publication_evidence_r2/private'/key
    private.mkdir(parents=True,exist_ok=False);os.chmod(private,0o700)
    protection=protect_directory(private)
    as_text=lambda value:value.decode('utf8',errors='replace') if isinstance(value,bytes) else str(value or '')
    payloads=dict(stdout=as_text(stdout),stderr=as_text(stderr),traceback=traceback_text)
    receipts={}
    for name,text in payloads.items():
        raw=text.encode('utf8')
        if len(raw)>256*1024:raise ValueError('Bounded diagnostic output required')
        path=private/(name+'.txt');fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as handle:handle.write(raw);handle.flush();os.fsync(handle.fileno())
        receipts[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    protection=protect_directory(private,verify_only=True)
    public=dict(status=status,phase=phase,
                started_epoch=started_epoch,ended_epoch=now,error_type=error_type,
                returncode=returncode,message=sanitized(message),
                sanitized_tail={name:sanitized(text)[-32768:] for name,text in payloads.items()},
                private_raw_directory=private.relative_to(ROOT).as_posix(),raw_receipts=receipts,
                private_protection=protection,
                no_retry=True)
    report.mkdir(parents=True,exist_ok=True)
    path=report/('PUBLICATION_ERROR_'+key+'.json')
    with path.open('x',encoding='utf8') as handle:json.dump(public,handle,indent=2);handle.write('\n')
    return path,public


def record_exception(report,phase,error,started_epoch):
    return _record(report,phase,started_epoch,status='PUBLICATION_EXCEPTION_RECORDED_NO_REPLAY',
                   error_type=type(error).__name__,returncode=getattr(error,'returncode',None),
                   message=str(error),stdout=getattr(error,'stdout',None) or getattr(error,'output',None),
                   stderr=getattr(error,'stderr',None),
                   traceback_text=''.join(traceback.format_exception(type(error),error,error.__traceback__)))


def record_completed(report,phase,completed,started_epoch):
    return _record(report,phase,started_epoch,status='PUBLICATION_PROCESS_RESULT_RECORDED',
                   error_type=None,returncode=completed.returncode,message='Completed process; no exception stack supplied',
                   stdout=completed.stdout,stderr=completed.stderr,traceback_text='')


def mark_phase(report,phase,*,candidate_confirmed=False,active_requested=False,active_confirmed=False):
    report=Path(report).resolve();report.relative_to(ROOT.resolve())
    if not re.fullmatch(r'[A-Z0-9_]{1,64}',phase):raise ValueError('Fixed phase label required')
    value=dict(phase=phase,epoch=time.time(),candidate_readback='CONFIRMED' if candidate_confirmed else 'NOT_CONFIRMED',
               active_switch_requested=active_requested,
               active_readback='CONFIRMED' if active_confirmed else 'UNKNOWN' if active_requested else 'NOT_REQUESTED')
    report.mkdir(parents=True,exist_ok=True)
    path=report/'PUBLICATION_PHASE.json';temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('x',encoding='utf8') as handle:json.dump(value,handle,indent=2);handle.flush();os.fsync(handle.fileno())
    os.replace(temp,path)
    return value


def phase_info(report):
    path=Path(report)/'PUBLICATION_PHASE.json'
    return json.loads(path.read_text()) if path.exists() else dict(phase='NOT_STARTED',candidate_readback='NOT_CONFIRMED',active_readback='NOT_REQUESTED')
