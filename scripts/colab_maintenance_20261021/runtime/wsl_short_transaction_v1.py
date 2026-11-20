"""Keep the original Linux allocation flock held for one Windows transaction.

No account HTTP, compute, new lock backend, service, credentials or ticket grant.
Production binding of the original module/default lock belongs to public.
"""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid

ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.colab_cli_20261020.m2_v4.owner_identity import identity


def _linux(path):
    # Preserve the WSL venv's Linux symlink spelling while normalizing traversal.
    value=Path(os.path.abspath(path));value.relative_to(ROOT)
    text=value.as_posix()
    if len(text)<3 or text[1:3]!=':/':raise ValueError('Explicit mounted Windows project path required')
    return '/mnt/'+text[0].lower()+text[2:]


def _load(path,expected):
    path=Path(path).resolve();path.relative_to(ROOT)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Original allocation module changed')
    spec=importlib.util.spec_from_file_location('original_public_allocation_transaction',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def _helper(spec):
    module=_load(spec['module_path'],spec['module_sha256'])
    kwargs=dict(owner_thread=spec['owner_thread'],task_id=spec['task_id'],timeout_seconds=spec['timeout_seconds'])
    if spec.get('test_lock_path'):
        kwargs['_test_lock_path']=spec['test_lock_path']
    def send(value):print(json.dumps(value),flush=True)
    with module.allocation_transaction(**kwargs) as held:
        send(dict(status='ORIGINAL_FLOCK_HELD',nonce=spec['nonce'],original_module_sha256=spec['module_sha256'],
            holder=identity(os.getpid()),lock_path=held['lock_path'],owner_thread=spec['owner_thread'],task_id=spec['task_id']))
        for line in sys.stdin.buffer:
            value=json.loads(line)
            if value.get('nonce')!=spec['nonce']:raise ValueError('Wrong transaction handshake')
            if value.get('action')=='RELEASE':break
            if value.get('action')!='PING':raise ValueError('Unsupported local lock protocol')
            send(dict(status='ORIGINAL_FLOCK_STILL_HELD',nonce=spec['nonce'],ping=value['ping']))
        # EOF releases the original with-context too; no detached lock service.
    send(dict(status='ORIGINAL_FLOCK_RELEASED',nonce=spec['nonce']))


class ShortTransaction:
    def __init__(self,*,owner_thread,task_id,module_path,module_sha256,timeout_seconds=30,
                 startup_timeout_seconds=20,release_timeout_seconds=8,_test_lock_path=None):
        if sys.platform!='win32':raise RuntimeError('Use this binding from the Windows controller')
        for value in (timeout_seconds,startup_timeout_seconds,release_timeout_seconds):
            if type(value) not in (int,float) or not 0<value<=120:raise ValueError('Finite local operation timeout in (0,120] required')
        _load(module_path,module_sha256)  # Windows import defines fns; no flock call here.
        self.owner=identity(os.getpid());self.nonce=uuid.uuid4().hex
        self.spec=dict(owner_thread=owner_thread,task_id=task_id,module_path=_linux(module_path),
            module_sha256=module_sha256,nonce=self.nonce,timeout_seconds=timeout_seconds,
            test_lock_path=_linux(_test_lock_path) if _test_lock_path else None)
        self.timeout=startup_timeout_seconds+timeout_seconds+3;self.release_timeout=release_timeout_seconds
        self.process=None;self.messages=queue.Queue();self.stderr=[];self.ready=None;self.released=False

    def _reader(self):
        try:
            for line in self.process.stdout:
                try:self.messages.put(json.loads(line))
                except Exception:self.messages.put(dict(status='INVALID_HELPER_PROTOCOL'))
        finally:self.messages.put(dict(status='HELPER_STDOUT_CLOSED'))

    def _error_reader(self):
        while True:
            data=self.process.stderr.read(4096)
            if not data:return
            self.stderr.append(data)

    def _receive(self,seconds):
        try:value=self.messages.get(timeout=seconds)
        except queue.Empty:raise TimeoutError('Original flock helper response unavailable') from None
        if value.get('nonce')!=self.nonce or value.get('status') in ('HELPER_ERROR','INVALID_HELPER_PROTOCOL','HELPER_STDOUT_CLOSED'):
            raise RuntimeError('Original flock handshake failed; no allocation admission')
        return value

    def __enter__(self):
        args=['wsl.exe','-d','Ubuntu-24.04','--exec',
            _linux(ROOT/'.runtime/colab_cli_20261020/venv/bin/python'),'-B',_linux(Path(__file__)),
            '--helper',json.dumps(self.spec)]
        self.process=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            cwd=ROOT,close_fds=True,creationflags=subprocess.CREATE_NO_WINDOW)
        self.readers=[threading.Thread(target=self._reader,daemon=True),threading.Thread(target=self._error_reader,daemon=True)]
        for reader in self.readers:reader.start()
        try:
            value=self._receive(self.timeout)
            if value['status']!='ORIGINAL_FLOCK_HELD' or value['original_module_sha256']!=self.spec['module_sha256']:
                raise RuntimeError('Original lock not held')
            self.ready=value;self.assert_held();return self
        except BaseException:
            self.close();raise

    def assert_held(self):
        if identity(os.getpid())!=self.owner or self.process.poll() is not None or self.ready is None:
            raise RuntimeError('Same original Windows transaction owner/holder missing')
        ping=uuid.uuid4().hex
        self.process.stdin.write((json.dumps(dict(action='PING',nonce=self.nonce,ping=ping))+'\n').encode())
        self.process.stdin.flush()
        value=self._receive(5)
        if value.get('status')!='ORIGINAL_FLOCK_STILL_HELD' or value.get('ping')!=ping:
            raise RuntimeError('Original flock liveness unconfirmed; do not POST')

    def close(self):
        if self.process is None:return
        if self.process.stdin and not self.process.stdin.closed:
            try:
                if self.ready and self.process.poll() is None:
                    self.process.stdin.write((json.dumps(dict(action='RELEASE',nonce=self.nonce))+'\n').encode())
                    self.process.stdin.flush()
            except (OSError,BrokenPipeError):pass
            self.process.stdin.close()
        try:
            code=self.process.wait(timeout=self.release_timeout)
            # Exact original helper exits only after leaving its with-context.
            self.released=code==0
        except subprocess.TimeoutExpired:
            self.released=False  # Do not kill/restart WSL or claim Linux lock release.
        if self.process.poll() is not None:
            for reader in self.readers:reader.join(timeout=.5)
        raw=b''.join(self.stderr)
        self.receipt=dict(ready=self.ready,helper_return_code=self.process.poll(),release_confirmed=self.released,
            native_stderr_bytes=len(raw),native_stderr_sha256=hashlib.sha256(raw).hexdigest(),
            Windows_owner=self.owner,cloud_calls=0,original_module_sha256=self.spec['module_sha256'])

    def __exit__(self,kind,value,tb):
        self.close()
        if not self.released and kind is None:raise RuntimeError('Original flock release unconfirmed; public reconciliation required')
        return False


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='--helper':raise SystemExit('Internal local mutex helper only')
    spec=json.loads(sys.argv[2])
    try:_helper(spec)
    except Exception as exc:
        print(json.dumps(dict(status='HELPER_ERROR',nonce=spec.get('nonce'),error_type=type(exc).__name__)),flush=True)
        raise SystemExit(2)
