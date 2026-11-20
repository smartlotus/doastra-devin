"""Windows read-only process identity for a bounded local fixture."""
import ctypes
from ctypes import wintypes
k=ctypes.WinDLL('kernel32',use_last_error=True)
k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]; k.OpenProcess.restype=wintypes.HANDLE
k.GetProcessTimes.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)]
k.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
k.CloseHandle.argtypes=[wintypes.HANDLE]
k.QueryFullProcessImageNameW.argtypes=[wintypes.HANDLE,wintypes.DWORD,wintypes.LPWSTR,ctypes.POINTER(wintypes.DWORD)]

def identity(pid):
    h=k.OpenProcess(0x1000,False,pid)
    if not h:return {'pid':pid,'exists':False,'winerror':ctypes.get_last_error()}
    try:
        times=[wintypes.FILETIME() for _ in range(4)]
        if not k.GetProcessTimes(h,*[ctypes.byref(t) for t in times]):raise ctypes.WinError(ctypes.get_last_error())
        code=wintypes.DWORD();k.GetExitCodeProcess(h,ctypes.byref(code))
        size=wintypes.DWORD(32768);name=ctypes.create_unicode_buffer(size.value)
        if not k.QueryFullProcessImageNameW(h,0,name,ctypes.byref(size)):raise ctypes.WinError(ctypes.get_last_error())
        return {'pid':pid,'exists':True,'creation_filetime_100ns':(times[0].dwHighDateTime<<32)|times[0].dwLowDateTime,'executable':name.value,'exit_code':code.value}
    finally:k.CloseHandle(h)
