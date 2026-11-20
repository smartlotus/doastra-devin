"""One bounded NTFS compression probe of immutable committed unit002 archive."""
import argparse
import ctypes
import json
import os
import shutil
import subprocess
from scripts.maintenance.verified_hardlink_dedup import ROOT, checked_path, verified, ntfs_check, append, now
from scripts.maintenance.b1_cache_reuse import BASE, CAMPAIGN
from research.b1_remaining_kaggle_20261025.archive_retention import binding, read

REPORT=ROOT/'reports/single_conversation_workflow_20261026/NTFS_ARCHIVE_COMPRESSION_001.json'
EXPECTED='4fd0553a9c77511d423d0b504a31a3cdbaa32293c354de5b85754ccae331797c'

def storage(path):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    function=kernel.GetCompressedFileSizeW
    function.argtypes=[ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_ulong)]
    function.restype=ctypes.c_ulong
    high=ctypes.c_ulong();ctypes.set_last_error(0)
    low=function(str(path),ctypes.byref(high))
    if low==0xffffffff and ctypes.get_last_error():raise ctypes.WinError(ctypes.get_last_error())
    return dict(native_storage_bytes=(high.value<<32)|low,
                compressed=bool(path.stat().st_file_attributes&0x800),
                free_bytes=shutil.disk_usage(ROOT).free)

def exclusive_probe(path):
    """Refuse an existing open handle; semantic old-unit exclusion covers later writers."""
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    create=kernel.CreateFileW
    create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    create.restype=wintypes.HANDLE
    close=kernel.CloseHandle;close.argtypes=[wintypes.HANDLE];close.restype=wintypes.BOOL
    handle=create(str(path),0x80000000,0,None,3,0,None)
    if handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    if not close(handle):raise ctypes.WinError(ctypes.get_last_error())

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    ntfs_check(ROOT)
    if read(CAMPAIGN/'controller.json')['next_index']<6:raise ValueError('Not safely historical')
    bound=binding(2,require_archive=True)
    path=checked_path(BASE,ROOT/bound['archive'])
    if path!=CAMPAIGN/'unit002/download/files/RESULTS.tar' or bound['sha256']!=EXPECTED:
        raise ValueError('Exact frozen archive mismatch')
    before_id=verified(path,EXPECTED)
    if before_id['links']!=1:raise ValueError('Probe requires one public name')
    before=storage(path)
    if not args.execute:print(json.dumps(dict(path=str(path),identity=before_id,storage=before)));return
    journal=REPORT.with_suffix('.journal.jsonl')
    if REPORT.exists() or journal.exists():raise ValueError('One trial only; existing intent/result requires inspection')
    if before['compressed']:raise ValueError('Already compressed, no trial')
    exclusive_probe(path)
    append(journal,dict(event='intent',path=str(path),sha256=EXPECTED,identity=before_id,storage=before,
                        command=['compact.exe','/C','/Q',str(path)],exclusive_handle_probe='PASS'))
    result=subprocess.run(['compact.exe','/C','/Q',str(path)],capture_output=True,timeout=120)
    after_id=verified(path,EXPECTED);after=storage(path)
    if any(after_id[k]!=before_id[k] for k in ('device','inode','bytes','links')):
        raise ValueError('Original archive identity changed')
    output=dict(status='ORIGINAL_SHA_AND_IDENTITY_PRESERVED',observed_utc=now(),path=str(path),sha256=EXPECTED,
                before=before,after=after,identity_before=before_id,identity_after=after_id,
                native_storage_reduction_bytes=before['native_storage_bytes']-after['native_storage_bytes'],
                observed_free_delta_bytes=after['free_bytes']-before['free_bytes'],returncode=result.returncode,
                compact_stdout=result.stdout.decode(errors='replace'),compact_stderr=result.stderr.decode(errors='replace'),
                caveat='Free delta includes concurrent activity. One historical file only; no recursive/global configuration.')
    with REPORT.open('x') as f:json.dump(output,f,indent=2);f.flush();os.fsync(f.fileno())
    append(journal,dict(event='verified',report=str(REPORT),after=after))
    print(json.dumps(output))

if __name__=='__main__':main()
