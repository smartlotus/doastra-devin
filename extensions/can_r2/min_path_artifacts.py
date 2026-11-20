"""Artifact admission from actual filesystem space, not an inherited user quota."""
import io
import json
from pathlib import Path
import shutil
import tarfile
import os
import hashlib


def native_storage_limits(base,call_caps):
    available=int(shutil.disk_usage(base).free)
    # Ledger reservation follows the frozen finite number of API records.
    ledger=max(32768,(sum(call_caps.values())+100)*4096)
    if available<=2*ledger+1024**2:raise OSError('Actual filesystem cannot reserve the native ledger')
    return dict(output_bytes=available,ledger_bytes=ledger,free_floor_bytes=0,
                basis='ACTUAL_AVAILABLE_DISK_NOT_USER_OUTPUT_QUOTA')


def write_raw_stream(store,path,chunks,expected_bytes):
    digest=hashlib.sha256();written=0
    with store.atomic(path,expected_bytes) as handle:
        for chunk in chunks:
            handle.write(chunk);digest.update(chunk);written+=len(chunk)
        if written!=expected_bytes:raise OSError('Raw stream length differs from declared component bytes')
    return dict(bytes=written,sha256=digest.hexdigest())


def archive_files(path,files,root,store=None,manifest=None):
    """Stream a TAR with its format-derived reservation; never BytesIO the model."""
    path=Path(path);root=Path(root);files=sorted(set(Path(item) for item in files))
    encoded=json.dumps(manifest,indent=2).encode() if manifest is not None else None
    # Generated evidence names are short. PAX/header allowance is a format
    # reservation, not a task/user output cap. Actual disk is checked as well.
    bound=sum(((item.stat().st_size+511)//512)*512+8192 for item in files)+20480
    if encoded is not None:bound+=((len(encoded)+511)//512)*512+8192
    if shutil.disk_usage(path.parent).free<bound:raise OSError('Actual filesystem lacks checkpoint/archive staging space')
    def write(handle):
        with tarfile.open(fileobj=handle,mode='w') as archive:
            for item in files:archive.add(item,arcname=item.relative_to(root).as_posix())
            if encoded is not None:
                info=tarfile.TarInfo('EVIDENCE_MANIFEST.json');info.size=len(encoded)
                archive.addfile(info,io.BytesIO(encoded))
    if store is not None:
        with store.atomic(path,bound) as handle:write(handle)
    else:
        with path.open('xb') as handle:write(handle);handle.flush();os.fsync(handle.fileno())
    return path


def compact_final_evidence(base):
    """Local mirror contains fingerprints/index/ledger; giant raw stays on provider."""
    base=Path(base);files=[path for path in base.glob('*') if path.is_file() and path.suffix in ('.json','.log')]
    for folder in ('run','locality'):
        if (base/folder).exists():
            files += [path for path in (base/folder).rglob('*') if path.is_file() and path.suffix not in ('.bin','.tar')]
    files=sorted(set(files));manifest={path.relative_to(base).as_posix():dict(bytes=path.stat().st_size,sha256=_file_sha(path)) for path in files}
    target=archive_files(base/'small_final.tar',files,base,manifest=manifest)
    return dict(bytes=target.stat().st_size,sha256=_file_sha(target),
                scope='Compact member/ledger/fingerprint proof; full raw archive independently provider-confirmed',
                full_raw_local_verification=False)


def _file_sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024**2),b''):digest.update(block)
    return digest.hexdigest()
