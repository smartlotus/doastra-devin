"""Verified, offline restore from a mounted Kaggle dataset.

This adapter performs no network, provider, GPU, model or native call. It reads
the read-only mount, verifies every receipt file name, byte count and SHA-256,
stages a private copy, verifies the staged bytes again and atomically renames
the staging directory to the destination.

Contract:
- An absent destination is created exactly once.
- An existing destination is never modified. It is accepted only when its file
  inventory and every byte match the receipt; otherwise the restore is refused
  (including an existing directory that contains a 0-byte ``*.partial``).
- Repeating a successful restore is an idempotent read-only verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Dict, Mapping, Union

SCHEMA = "doastra.kaggle.dataset-restore.v1"
STATUS_RESTORED = "RESTORED_VERIFIED"
STATUS_ALREADY = "ALREADY_PRESENT_VERIFIED"
STATUS_REFUSED = "REFUSED"
CHUNK_BYTES = 8 * 1024 * 1024


class RestoreError(RuntimeError):
    """Base class for a refused or failed restore."""


class ReceiptError(RestoreError):
    """The receipt is malformed or unsafe to apply."""


class SourceError(RestoreError):
    """The mounted dataset is missing or its bytes differ from the receipt."""


class DestinationError(RestoreError):
    """The destination already exists with unverified or extra content."""


def sha256_file(path: Union[str, os.PathLike]) -> str:
    """Streaming SHA-256; never loads a whole artifact into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative_parts(name: object) -> tuple:
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ReceiptError("Receipt file name must be a non-empty string")
    # Kaggle dataset mounts use POSIX names; a backslash is a separator on
    # Windows and would silently change the resolved path.
    if "\\" in name:
        raise ReceiptError("Receipt file name must not contain backslashes: " + name)
    pure = PurePosixPath(name)
    if not pure.parts or pure.is_absolute() or any(part in ("", ".", "..") for part in pure.parts):
        raise ReceiptError("Receipt file name escapes the dataset root: " + name)
    return pure.parts


def load_receipt(source: Union[str, os.PathLike, Mapping]) -> Dict[str, dict]:
    """Return ``{relative_name: {"bytes": int, "sha256": str}}``.

    Accepts either a path to a JSON receipt or an already parsed mapping. A
    preflight-style ``SOURCE_READBACK.json`` (``{"files": {...}, ...}``) is
    accepted because only the ``files`` mapping is consumed; extra top-level
    fields are ignored.
    """
    if isinstance(source, Mapping):
        data = source
    else:
        try:
            data = json.loads(Path(source).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ReceiptError("Receipt is unreadable: " + str(exc)) from None
    if not isinstance(data, Mapping):
        raise ReceiptError("Receipt must be a JSON object")
    files = data.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ReceiptError("Receipt requires a non-empty 'files' mapping")

    expected: Dict[str, dict] = {}
    seen = set()
    for name, ref in files.items():
        parts = _relative_parts(name)
        if parts in seen:
            raise ReceiptError("Receipt names collide after normalisation: " + name)
        seen.add(parts)
        if not isinstance(ref, Mapping):
            raise ReceiptError("Receipt entry must be an object: " + name)
        size = ref.get("bytes")
        digest = ref.get("sha256")
        if type(size) is not int or size < 0:
            raise ReceiptError("Receipt entry needs an exact non-negative 'bytes': " + name)
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdefABCDEF" for char in digest)):
            raise ReceiptError("Receipt entry needs a hex SHA-256: " + name)
        expected[name] = {"bytes": size, "sha256": digest.lower()}
    return expected


def _verify_regular_file(path: Path, ref: Mapping, label: str) -> None:
    try:
        info = path.lstat()
    except OSError as exc:
        raise SourceError("Missing %s: %s (%s)" % (label, path, exc)) from None
    if path.is_symlink() or not path.is_file():
        raise SourceError("%s must be a regular file, not a symlink: %s" % (label, path))
    if info.st_size != ref["bytes"]:
        raise SourceError(
            "%s byte count differs: expected %d, observed %d (%s)"
            % (label, ref["bytes"], info.st_size, path)
        )
    observed = sha256_file(path)
    if observed != ref["sha256"]:
        raise SourceError(
            "%s SHA-256 differs: expected %s, observed %s (%s)"
            % (label, ref["sha256"], observed, path)
        )


def _inventory(root: Path) -> Dict[str, Path]:
    """Exact regular-file inventory; any symlink or special file is rejected."""
    found: Dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise DestinationError("Destination contains a symlink: " + relative)
        if path.is_dir():
            continue
        if not path.is_file():
            raise DestinationError("Destination contains a non-regular entry: " + relative)
        found[relative] = path
    return found


def _verify_existing(destination: Path, expected: Mapping[str, Mapping]) -> Dict[str, dict]:
    if destination.is_symlink() or not destination.is_dir():
        raise DestinationError("Destination exists but is not a real directory: " + str(destination))
    found = _inventory(destination)
    if set(found) != set(expected):
        missing = sorted(set(expected) - set(found))
        extra = sorted(set(found) - set(expected))
        raise DestinationError(
            "Destination is not an exact verified restore; missing=%s extra=%s" % (missing, extra)
        )
    for name, ref in expected.items():
        # An existing restore must not be rewritten, only re-verified.
        try:
            _verify_regular_file(found[name], ref, "existing destination member")
        except SourceError as exc:
            raise DestinationError(str(exc)) from None
    return dict(expected)


def _copy_verified(source: Path, target: Path, ref: Mapping, label: str) -> None:
    digest = hashlib.sha256()
    count = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, target.open("xb") as dst:
        for block in iter(lambda: src.read(CHUNK_BYTES), b""):
            dst.write(block)
            digest.update(block)
            count += len(block)
        dst.flush()
        os.fsync(dst.fileno())
    if count != ref["bytes"] or digest.hexdigest() != ref["sha256"]:
        raise SourceError(
            "%s changed while being copied: expected %d/%s, observed %d/%s"
            % (label, ref["bytes"], ref["sha256"], count, digest.hexdigest())
        )
    _verify_regular_file(target, ref, "staged member")


def restore(
    mounted: Union[str, os.PathLike],
    receipt: Union[str, os.PathLike, Mapping],
    destination: Union[str, os.PathLike],
    *,
    min_free_bytes: int = 0,
) -> Dict[str, object]:
    """Verify a mounted dataset against ``receipt`` and restore it exactly once.

    ``destination`` must not exist, or must already be a complete verified copy
    of the same receipt. No file is written outside the destination's parent,
    apart from a private staging directory that is removed on failure.
    """
    started = time.monotonic()
    if type(min_free_bytes) is not int or min_free_bytes < 0:
        raise RestoreError("min_free_bytes must be a non-negative integer")
    expected = load_receipt(receipt)

    mounted_root = Path(mounted)
    if mounted_root.is_symlink() or not mounted_root.is_dir():
        raise SourceError("Mounted dataset directory is unavailable: " + str(mounted_root))
    mounted_root = mounted_root.resolve(strict=True)

    dest = Path(destination)
    parent = dest.parent
    if not parent.is_dir():
        raise DestinationError("Destination parent must already exist: " + str(parent))

    total_bytes = sum(ref["bytes"] for ref in expected.values())

    if dest.exists() or dest.is_symlink():
        _verify_existing(dest, expected)
        return {
            "schema": SCHEMA,
            "status": STATUS_ALREADY,
            "mounted": str(mounted_root),
            "destination": str(dest.resolve()),
            "files": {name: dict(ref) for name, ref in expected.items()},
            "total_bytes": total_bytes,
            "copied": False,
            "elapsed_seconds": round(time.monotonic() - started, 6),
            "source_network_calls": 0,
        }

    free = shutil.disk_usage(parent).free
    if free < total_bytes + min_free_bytes:
        raise DestinationError(
            "Insufficient free space: need %d bytes plus %d reserve, have %d"
            % (total_bytes, min_free_bytes, free)
        )

    staging = Path(tempfile.mkdtemp(prefix="." + dest.name + ".staging-", dir=str(parent)))
    try:
        for name in sorted(expected):
            ref = expected[name]
            source = mounted_root.joinpath(*PurePosixPath(name).parts)
            resolved = source.resolve(strict=False)
            if resolved != mounted_root and mounted_root not in resolved.parents:
                raise SourceError("Mounted member escapes the dataset root: " + name)
            _verify_regular_file(source, ref, "source member")
            _copy_verified(source, staging.joinpath(*PurePosixPath(name).parts), ref, name)
        # Fsync the staging directory where the platform supports it, so the
        # rename cannot expose a directory whose entries were never flushed.
        try:
            directory_fd = os.open(str(staging), os.O_RDONLY)
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        if dest.exists() or dest.is_symlink():
            # A concurrent writer appeared after the check above; never replace it.
            raise DestinationError("Destination appeared during restore: " + str(dest))
        os.rename(staging, dest)
        staging = None
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)

    return {
        "schema": SCHEMA,
        "status": STATUS_RESTORED,
        "mounted": str(mounted_root),
        "destination": str(dest.resolve()),
        "files": {name: dict(ref) for name, ref in expected.items()},
        "total_bytes": total_bytes,
        "copied": True,
        "elapsed_seconds": round(time.monotonic() - started, 6),
        "source_network_calls": 0,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Restore exact bytes from a mounted Kaggle dataset")
    parser.add_argument("--mounted", required=True, help="e.g. /kaggle/input/<dataset>")
    parser.add_argument("--receipt", required=True, help="JSON receipt with files{name:{bytes,sha256}}")
    parser.add_argument("--destination", required=True, help="new directory; never overwritten")
    parser.add_argument("--min-free-bytes", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        result = restore(
            args.mounted,
            args.receipt,
            args.destination,
            min_free_bytes=args.min_free_bytes,
        )
    except (RestoreError, OSError) as exc:
        print(json.dumps({
            "schema": SCHEMA,
            "status": STATUS_REFUSED,
            "error_type": type(exc).__name__,
            "detail": str(exc),
            "source_network_calls": 0,
        }, indent=2))
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
