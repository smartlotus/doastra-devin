"""Small durable diagnostics; never claims local raw cache survived release."""
from pathlib import Path
import tarfile
try:
    from .download import save, sha
except ImportError:
    from download import save, sha


def preserve(base, final):
    base=Path(base);save(base/'PARTIAL_EXPORT.json',final)
    files=[base/'PARTIAL_EXPORT.json']
    files += sorted((base/'download_evidence').rglob('*.json'))
    committed=base/'published_parts/COMMITTED_PARTS.json'
    if committed.exists():files.append(committed)
    # Do not include access files, raw arrays, or the private exchange directory.
    if sum(p.stat().st_size for p in files)>4*1024*1024:
        raise ValueError('Diagnostic JSON exceeds bounded archive')
    archive=base/'FAILURE_EVIDENCE.tar'
    with tarfile.open(archive,'x') as tar:
        for p in files:
            if p.is_symlink():raise ValueError('Diagnostic symlink refused')
            tar.add(p,arcname=p.relative_to(base).as_posix(),recursive=False)
    return dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),members=len(files))
