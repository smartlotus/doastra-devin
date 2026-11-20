"""One fresh process per qualification segment, with an OS-verified start gate.

This module imports no model or simulator. The child cannot invoke the supplied
entry until its parent has matched PID, creation identity, executable and source.
It never retries an entry, consumes an old directory or rolls back a ledger.
"""
import ctypes
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def require(value,message):
    if not value:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def publish(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.pending')
    with temporary.open('xb') as stream:
        stream.write((json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode())
        stream.flush();os.fsync(stream.fileno())
    os.link(temporary,path);temporary.unlink()


def read(path):return json.loads(Path(path).read_bytes())


def process_identity(pid):
    """Read the actual creation identity and executable of a live process."""
    require(type(pid)is int and pid>0,'Explicit live PID required')
    if os.name=='nt':
        from ctypes import wintypes as w
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD];kernel.OpenProcess.restype=w.HANDLE
        kernel.GetProcessTimes.argtypes=[w.HANDLE,*([ctypes.POINTER(w.FILETIME)]*4)]
        kernel.QueryFullProcessImageNameW.argtypes=[w.HANDLE,w.DWORD,w.LPWSTR,ctypes.POINTER(w.DWORD)]
        kernel.CloseHandle.argtypes=[w.HANDLE]
        handle=kernel.OpenProcess(0x1000,False,pid)
        require(bool(handle),'Cannot inspect owned process identity')
        try:
            created,exited,kernel_time,user_time=(w.FILETIME() for _ in range(4))
            require(kernel.GetProcessTimes(handle,*map(ctypes.byref,(created,exited,kernel_time,user_time))), 'Cannot inspect process creation time')
            ticks=(created.dwHighDateTime<<32)|created.dwLowDateTime
            buffer=ctypes.create_unicode_buffer(32768);size=w.DWORD(len(buffer))
            require(kernel.QueryFullProcessImageNameW(handle,0,buffer,ctypes.byref(size)), 'Cannot inspect process executable')
            return dict(pid=pid,creation_time=ticks/1e7-11644473600.,os_creation_identity='WINDOWS_FILETIME:'+str(ticks),
                executable=os.path.normcase(str(Path(buffer.value).resolve())))
        finally:kernel.CloseHandle(handle)
    stat=Path('/proc')/str(pid)/'stat';body=stat.read_text();fields=body[body.rindex(')')+2:].split()
    ticks=int(fields[19]);hz=os.sysconf('SC_CLK_TCK')
    boot=int(next(line.split()[1] for line in Path('/proc/stat').read_text().splitlines() if line.startswith('btime ')))
    return dict(pid=pid,creation_time=boot+ticks/hz,os_creation_identity='LINUX_START_TICKS:'+str(ticks)+':'+Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        executable=os.path.normcase(str((Path('/proc')/str(pid)/'exe').resolve())))


def child_start(request_path):
    """Called once by the isolated bootstrap, before importing native entry."""
    request_path=Path(request_path).resolve();request=read(request_path);directory=request_path.parent
    source=Path(request['source_root']).resolve();entry=source/(request['entry_module']+'.py')
    require(entry.parent==source and entry.is_file() and sha(entry)==request['source_sha256'],'Pinned entry source differs')
    require(sha(Path(__file__))==request['driver_sha256'],'Pinned process driver differs')
    identity=dict(process_identity(os.getpid()),evidence=str(directory),source_sha256=request['source_sha256'])
    ready=dict(identity=identity,request_sha256=sha(request_path),driver_sha256=request['driver_sha256'])
    publish(directory/'READY.json',ready)
    gate=directory/'OS_VERIFIED.json'
    while not gate.exists():
        require(time.monotonic()<request['deadline_monotonic'],'Parent start gate deadline expired')
        time.sleep(.02)
    approved=read(gate)
    require(approved['ready']==ready and approved['actual_os_identity']==process_identity(os.getpid())
        and approved['status']=='OS_PROCESS_SOURCE_VERIFIED','Parent OS start gate differs')
    try:
        module=importlib.import_module(request['entry_module'])
        require(Path(module.__file__).resolve()==entry and sha(entry)==request['source_sha256'],'Imported entry differs')
        result=module.execute(request['payload'],directory)
        publish(directory/'RESULT.json',dict(identity=identity,request_sha256=ready['request_sha256'],payload=result,
            status='CHILD_RETURNED',automatic_replay=False))
    except Exception as error:
        publish(directory/'RESULT.json',dict(identity=identity,request_sha256=ready['request_sha256'],
            status='CHILD_FAILED',error_type=type(error).__name__,error=str(error)[:600],automatic_replay=False))
        raise


def spawn(*,python,environment,source_root,entry_module,source_sha256,payload,directory,cwd,deadline,stop_request=None):
    """Run exactly one owned segment. An uncertain exit is never resubmitted."""
    source=Path(source_root).resolve();entry=source/(entry_module+'.py');directory=Path(directory).resolve()
    require(entry.parent==source and entry.is_file() and sha(entry)==source_sha256,'Pinned entry source differs')
    require(time.monotonic()<deadline,'No segment budget remains')
    directory.mkdir(parents=True,exist_ok=False)
    request=dict(source_root=str(source),entry_module=entry_module,source_sha256=source_sha256,
        driver_sha256=sha(Path(__file__)),payload=payload,deadline_monotonic=deadline)
    path=directory/'REQUEST.json';publish(path,request)
    bootstrap=('import hashlib,sys;from pathlib import Path;'
        'p=Path(sys.argv[1])/"qualification_process.py";'
        'assert hashlib.sha256(p.read_bytes()).hexdigest()==sys.argv[2];'
        'sys.path.insert(0,sys.argv[1]);from qualification_process import child_start;child_start(sys.argv[3])')
    actual=None;forced=False
    with (directory/'STDOUT.txt').open('xb') as stdout,(directory/'STDERR.txt').open('xb') as stderr:
        process=subprocess.Popen([str(python),'-I','-B','-c',bootstrap,str(source),request['driver_sha256'],str(path)],
            cwd=cwd,env=environment,stdout=stdout,stderr=stderr)
        try:
            actual=process_identity(process.pid)
            require(actual['executable']==os.path.normcase(str(Path(python).resolve())),'Spawned executable differs')
            while not (directory/'READY.json').exists():
                require(process.poll() is None,'Worker exited before the OS start gate')
                require(time.monotonic()<deadline,'Worker start deadline expired')
                time.sleep(.02)
            ready=read(directory/'READY.json')
            expected=dict(actual,evidence=str(directory),source_sha256=source_sha256)
            require(ready['identity']==expected and ready['request_sha256']==sha(path)
                    and ready['driver_sha256']==request['driver_sha256'],'Worker claimed OS/source identity differs')
            require(process_identity(process.pid)==actual,'Owned worker creation identity changed')
            publish(directory/'OS_VERIFIED.json',dict(status='OS_PROCESS_SOURCE_VERIFIED',ready=ready,actual_os_identity=actual))
            process.wait(timeout=max(.01,deadline-time.monotonic()))
        finally:
            if process.poll() is None:
                if stop_request is not None:
                    stop_request()
                    publish(directory/'SAFE_STOP_REQUESTED.json',dict(pid=process.pid,automatic_replay=False))
                    try:process.wait(timeout=20)
                    except subprocess.TimeoutExpired:pass
            if process.poll() is None:
                # The parent records this as a technical failure, never a pause.
                # Identity is checked again so a recycled or unrelated PID cannot
                # be terminated. Scientific pending charges remain on disk.
                require(actual is not None and process_identity(process.pid)==actual,'Cannot terminate an unverified process')
                process.terminate();forced=True
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    require(process_identity(process.pid)==actual,'Owned process identity changed')
                    process.kill();process.wait(timeout=10)
            publish(directory/'RETURN.json',dict(pid=process.pid,os_identity=actual,returncode=process.returncode,
                forced_exit=forced,automatic_replay=False))
    require(process.returncode==0 and not forced,'Owned segment did not return cleanly;reconcile existing evidence')
    result=read(directory/'RESULT.json')
    require(result['status']=='CHILD_RETURNED' and result['identity']==expected and result['request_sha256']==sha(path),
        'Worker result identity differs')
    return result
