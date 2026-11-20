"""Rebuild the pi0 durable-provider staging from bytes that verify, not from a stale path.

`research/pi0_min_train_20261021/bind_storage.py` hardcodes a public copy location whose
namespace subtree no longer exists on this checkout, and that file's bytes are pinned by
the qualification binding's `sources` map, so it cannot be edited without invalidating the
qualification it just produced. This module is a separate revision: it keeps every original
identity check, resolves each input by its pinned SHA-256 across the known archive
locations, and refuses to invent anything it cannot verify.

It stages files only. It performs no upload, reads no credential, and therefore proves
nothing about provider reachability; the ModelScope-versus-Drive provider choice stays an
owner decision.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

TRANSPORT_SHA256 = '442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1'
NAMESPACE_SHA256 = '0a9ab9490488fa5d8114140436ff6fcba643668399f109479387e1ca643cbba8'
NAMESPACE_PARENT_ID = '1NM0d_3xEb8J0PQ6syubuKtw69TwA9Wcf'
NAMESPACE_LINE = 'pi0'
RELATIVE_TRANSPORT = Path('05_colab_deployment/drive_transport_20261021/drive_transport_models_v2.py')
RELATIVE_NAMESPACE = Path('05_colab_deployment/drive_transport_20261021/qualification/model_namespaces_v2/namespace-pi0.json')
SEARCH_ROOTS = (Path('webhelp'), Path('webhelp/old'), Path('deliverables'))


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def find(repository: Path, relative: Path, expected_sha: str) -> Path:
    """Return the one file under the search roots whose bytes equal the pinned identity."""
    matches = []
    for root in SEARCH_ROOTS:
        candidate = repository / root / relative
        if candidate.is_file() and not candidate.is_symlink() and sha(candidate) == expected_sha:
            matches.append(candidate)
    if not matches:  # the archived copies sit below an extra evidence directory
        for root in SEARCH_ROOTS:
            base = repository / root
            if not base.is_dir():
                continue
            for candidate in base.rglob(relative.name):
                if candidate.is_file() and not candidate.is_symlink() and \
                        candidate.parts[-3:] == relative.parts[-3:] and sha(candidate) == expected_sha:
                    matches.append(candidate)
    if not matches:
        raise FileNotFoundError('No copy of ' + relative.name + ' verifies pinned sha256 ' + expected_sha[:12])
    if len({str(m) for m in matches}) > 1 and {sha(m) for m in matches} != {expected_sha}:
        raise ValueError('Candidate copies disagree; refuse to choose')
    return sorted(matches)[0]


def stage(repository: Path, target: Path) -> dict:
    repository, target = Path(repository).resolve(), Path(target).resolve()
    transport = find(repository, RELATIVE_TRANSPORT, TRANSPORT_SHA256)
    namespace = find(repository, RELATIVE_NAMESPACE, NAMESPACE_SHA256)
    published = json.loads(namespace.read_text(encoding='utf-8-sig'))
    if published.get('line') != NAMESPACE_LINE or published.get('parent_id') != NAMESPACE_PARENT_ID:
        raise ValueError('Published pi0 namespace identity differs')
    if target.exists():
        raise FileExistsError('Existing provider staging: explicit recovery, never overwrite')
    target.mkdir(parents=True)
    shutil.copyfile(transport, target / 'drive_transport.py')
    shutil.copyfile(namespace, target / 'NAMESPACE.json')
    binding = dict(transport_sha256=sha(transport), namespace_sha256=sha(namespace), line=NAMESPACE_LINE,
                   public_source_path=transport.relative_to(repository).as_posix(),
                   namespace_source_path=namespace.relative_to(repository).as_posix(),
                   provider_probe='PINNED_BYTES_VERIFIED_NO_LIVE_PROVIDER_PROBE', credentials_included=False,
                   upload_authorized=False, staging_schema='pi0.provider.staging.r2')
    (target / 'PUBLIC_STORAGE.json').write_text(json.dumps(binding, indent=2) + '\n', encoding='utf-8')
    return binding


def main() -> int:
    repository = Path(__file__).resolve().parents[2]
    target = repository / 'reports/pi0_min_train_20261021/local_assets/storage_r2'
    binding = stage(repository, target)
    print(json.dumps(dict(binding, staged_at=str(target)), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
