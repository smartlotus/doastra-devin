"""Exact local launcher identity; no process scans, signals or cloud calls."""
import os
from pathlib import Path
import sys


def identity(pid):
    if sys.platform=='linux':
        tail=Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')',1)[1].split()
        if tail[0] in {'Z','X'}:raise ValueError('Launcher is no longer live')
        return dict(pid=pid,startticks=tail[19],
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    import ctypes
    from ctypes import wintypes
    k=ctypes.windll.kernel32;k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    k.OpenProcess.restype=wintypes.HANDLE
    k.GetProcessTimes.argtypes=[wintypes.HANDLE]+[ctypes.POINTER(wintypes.FILETIME)]*4
    k.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    k.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=k.OpenProcess(0x1000,False,pid)
    if not handle:raise ValueError('Exact launcher process is absent')
    try:
        values=[wintypes.FILETIME() for _ in range(4)];code=wintypes.DWORD()
        if not k.GetProcessTimes(handle,*[ctypes.byref(x) for x in values]):raise ValueError('Creation identity unavailable')
        if not k.GetExitCodeProcess(handle,ctypes.byref(code)) or code.value!=259:raise ValueError('Launcher exited')
        first=values[0]
        return dict(pid=pid,creation_epoch=((first.dwHighDateTime<<32)+first.dwLowDateTime)/10000000-11644473600)
    finally:k.CloseHandle(handle)


def require_owner(receipt):
    if receipt.get('role')!='M2_PERSISTENT_PREALLOCATION_OWNER':raise ValueError('Wrong allocation owner role')
    actual=identity(receipt['pid'])
    if any(receipt.get(k)!=v for k,v in actual.items()):raise ValueError('Launcher creation identity changed')
    return actual
