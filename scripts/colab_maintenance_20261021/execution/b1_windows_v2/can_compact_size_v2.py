"""Compact readback admission by declared bytes and actual local disk capacity.

Independent helper for future callers or saved-object recovery. No cloud control.
"""
from pathlib import Path
import shutil
from binding import sha

def admit(metadata,destination,free_bytes=None):
    size=metadata.get('bytes');digest=metadata.get('sha256')
    if type(size) is not int or size<=0 or size%512:
        raise ValueError('Positive TAR block-aligned declared size required')
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Exact SHA256 required')
    folder=Path(destination).resolve().parent
    while not folder.exists():folder=folder.parent
    available=shutil.disk_usage(folder).free if free_bytes is None else free_bytes
    # Requests JSON/base64 decoding temporarily retains data; reserve4x bytes.
    required=4*size
    if available<required:raise OSError('Actual free space cannot cover declared compact readback buffers')
    return dict(declared_bytes=size,reserved_bytes=required,available_bytes=available,arbitrary_10MiB_cap=False)

def verify_download(path,metadata):
    if Path(path).stat().st_size!=metadata['bytes'] or sha(path)!=metadata['sha256']:
        raise ValueError('Compact exact byte length or SHA differs')
    return True
