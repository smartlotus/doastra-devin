"""Verify direct provider objects or exact members of a retained provider archive."""
import hashlib
import tarfile
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import inside, read, sha


def verify_persistence(base, directory, ref):
    directory=Path(directory)
    receipt=read(directory/'PROVIDER_RECEIPT.json')
    if (sha(directory/'PROVIDER_RECEIPT.json')!=ref['provider_receipt_sha256'] or
            receipt.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not receipt.get('file_id')):
        raise ValueError('Actual provider readback of diagnostic required')
    kind=ref.get('persistence_kind','DIRECT_RESULT')
    if kind=='DIRECT_RESULT':
        if receipt.get('sha256')!=sha(directory/'RESULT.json') or receipt.get('bytes')!=(directory/'RESULT.json').stat().st_size:
            raise ValueError('Direct provider diagnostic differs')
        return
    if kind!='ARCHIVE_MEMBER':raise ValueError('Unknown diagnostic persistence kind')
    archive=inside(Path(base).resolve(),ref['archive_path'])
    if receipt.get('sha256')!=sha(archive) or receipt.get('bytes')!=archive.stat().st_size:
        raise ValueError('Provider archive bytes differ')
    # Reuse the original layout; do not relabel an archive receipt as RESULT.json.
    if ref['archive_prefix']!='offline_prefix':raise ValueError('Original diagnostic archive prefix required')
    names=['RESULT.json', *('FRAME_'+str(i).zfill(2)+'_RESULT.json' for i in range(16))]
    with tarfile.open(archive) as stream:
        members=stream.getmembers()
        for name in names:
            hits=[m for m in members if m.name=='offline_prefix/'+name]
            if len(hits)!=1 or not hits[0].isfile() or hits[0].size!=(directory/name).stat().st_size:
                raise ValueError('Exact unique diagnostic archive member required')
            with stream.extractfile(hits[0]) as source:
                if hashlib.file_digest(source,'sha256').hexdigest()!=sha(directory/name):
                    raise ValueError('Diagnostic archive member bytes differ')
