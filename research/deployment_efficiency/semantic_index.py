"""G01 full-tree semantic file index: an auditable inventory of every file the
workspace carries, classified by what can be safely learned from it.

Scope and honesty boundaries (frozen here, restated in the outputs):

- Directory ``.git`` is excluded (version-control internals, not project
  artifacts); the exclusion is recorded in INDEX_SUMMARY.json.
- Every file receives: relative path, byte size, mtime (UTC), category, and a
  content-parse status. Text, config and log files are actually decoded and
  parsed (JSON/JSONL fully validated up to the hash size limit, CSV headers
  read).
- Files at or below ``HASH_SIZE_LIMIT`` bytes (default 8 MiB) additionally get
  a full SHA256. Larger files are recorded size-only with
  ``hash_skipped=size_limit``; the handful whose bytes matter for model
  identity (catalog checkpoints) are passed in via ``extra_hash_paths`` and
  hashed regardless of size.
- NPZ / NPY / safetensors containers are only ever touched through their
  safe metadata: NPY magic+header, safetensors 8-byte length + JSON header
  (tensor names/shapes/dtypes), NPZ zip central directory (member count).
  Tensor data is never loaded, checkpoints are never executed. Per-member NPZ
  shape parsing is out of scope for the tree-wide index and recorded as such.

Outputs: ``SEMANTIC_FILE_INDEX.jsonl`` (every file), ``UNREADABLE_OR_BINARY.jsonl``
(everything that was not content-parsed, with the reason), ``INDEX_SUMMARY.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_HASH_LIMIT = 8 * 1024 * 1024
EXCLUDED_DIRS = {".git"}

TEXT_CODE = {".py", ".c", ".h", ".cpp", ".hpp", ".cs", ".js", ".ts", ".m", ".sq", ".sql"}
TEXT_DOC = {".md", ".rst", ".txt"}
TEXT_CONFIG = {".yaml", ".yml", ".toml", ".ini", ".cfg", ".json5", ".editorconfig", ".gitignore"}
JSON_LIKE = {".json"}
JSONL_LIKE = {".jsonl"}
TABULAR = {".csv", ".tsv"}
LOG_LIKE = {".log", ".out", ".err"}
SCRIPT = {".bat", ".cmd", ".ps1", ".sh", ".bash"}
IMAGE = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".svg", ".tif", ".tiff"}
ARCHIVE = {".zip", ".tar", ".gz", ".bz2", ".7z", ".xz", ".whl", ".jar"}
TORCH_CKPT = {".pt", ".pth", ".ckpt", ".pkl", ".pickle"}
COMPILED = {".pyc", ".pyd", ".so", ".dll", ".exe", ".dylib", ".o", ".a", ".lib"}
VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
DOC_BINARY = {".pdf", ".docx", ".xlsx", ".pptx"}

DANGEROUS_PICKLE = TORCH_CKPT


def utc_iso(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path, limit=None):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify(relpath, head):
    """Category from extension plus a binary sniff on the first bytes."""
    suffix = relpath.suffix.lower()
    if suffix in DANGEROUS_PICKLE:
        return "torch_checkpoint_pickle"
    if suffix == ".safetensors":
        return "safetensors"
    if suffix == ".npz":
        return "npz"
    if suffix == ".npy":
        return "npy"
    if suffix in IMAGE:
        return "image"
    if suffix in ARCHIVE:
        return "archive"
    if suffix in COMPILED:
        return "compiled"
    if suffix in VIDEO:
        return "video"
    if suffix in DOC_BINARY:
        return "document_binary"
    if b"\x00" in head:
        return "binary_unknown"
    if suffix in JSON_LIKE:
        return "json"
    if suffix in JSONL_LIKE:
        return "jsonl"
    if suffix in TABULAR:
        return "tabular"
    if suffix in LOG_LIKE:
        return "log"
    if suffix in TEXT_CODE:
        return "text_code"
    if suffix in TEXT_DOC:
        return "text_doc"
    if suffix in TEXT_CONFIG:
        return "text_config"
    if suffix in SCRIPT:
        return "script"
    return "text_other"


#: structured validation (json/jsonl/csv) beyond this size is recorded as
#: skipped_size; the same bound caps whole-file decode so one large text file
#: cannot exhaust memory
PARSE_LIMIT = 64 * 1024 * 1024
DECODE_LIMIT = 64 * 1024 * 1024


def parse_text_content(category, data, relpath):
    """Content parse for text-ish categories. Returns (status, detail)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        return f"decode_error:{exc.__class__.__name__}", None
    if category == "json":
        try:
            json.loads(text)
            return "json_ok", None
        except json.JSONDecodeError as exc:
            return "json_invalid", f"line {exc.lineno} col {exc.colno}: {exc.msg}"
    if category == "jsonl":
        lines = [line for line in text.splitlines() if line.strip()]
        for index, line in enumerate(lines, 1):
            try:
                json.loads(line)
            except json.JSONDecodeError as exc:
                return "jsonl_invalid", f"line {index}: {exc.msg}"
        return "jsonl_ok", f"{len(lines)} lines"
    if category == "tabular":
        header = text.splitlines()[0] if text else ""
        return "tabular_header_ok", f"{len(header.split(','))} columns" if header else "empty"
    return "text_ok", None


def safetensors_metadata(path, include_tensors=False):
    """Safe header parse: 8-byte little-endian length + JSON header. No tensor
    bytes are read, nothing is deserialized beyond JSON scalars."""
    with open(path, "rb") as stream:
        raw_len = stream.read(8)
        if len(raw_len) != 8:
            raise ValueError("shorter than the 8-byte header length prefix")
        header_len = int.from_bytes(raw_len, "little")
        if header_len <= 0 or header_len > 100 * 1024 * 1024:
            raise ValueError(f"implausible header length {header_len}")
        header = json.loads(stream.read(header_len).decode("utf-8"))
    tensors = {name: info for name, info in header.items() if name != "__metadata__"}
    dtypes = sorted({info["dtype"] for info in tensors.values()})
    total_numel = 0
    per_tensor = None
    if include_tensors:
        per_tensor = [{"name": name, "shape": list(info["shape"]), "dtype": info["dtype"]}
                      for name, info in sorted(tensors.items())]
    for info in tensors.values():
        numel = 1
        for dim in info["shape"]:
            numel *= dim
        total_numel += numel
    out = {"n_tensors": len(tensors), "total_numel": total_numel, "dtypes": dtypes,
           "header_bytes": 8 + header_len}
    if per_tensor is not None:
        out["tensors"] = per_tensor
    return out


def npy_metadata(path, include_tensors=False):
    """Safe NPY header parse with a hard 1 MiB bound on the header: the length
    prefix is read from the file but never trusted beyond the cap, so a
    corrupt header cannot trigger a huge allocation. Data is never read."""
    import ast

    with open(path, "rb") as stream:
        magic = stream.read(8)
        if len(magic) < 8 or magic[:6] != b"\x93NUMPY":
            raise ValueError("bad npy magic")
        major = magic[6]
        raw = stream.read(2 if major == 1 else 4)
        header_len = int.from_bytes(raw, "little")
        if header_len > (1 << 20):
            raise ValueError(f"npy header too large: {header_len}")
        header = stream.read(header_len).decode("utf-8", errors="replace")
    fields = ast.literal_eval(header.strip())
    dtype = fields.get("descr", fields.get("typestr"))
    try:
        import numpy as np

        dtype = np.dtype(dtype).name
    except Exception:  # noqa: BLE001 - exotic descr stays as the raw string
        dtype = str(dtype)
    return {"shape": list(fields["shape"]), "dtype": dtype,
            "fortran_order": bool(fields["fortran_order"])}


def npz_metadata(path, include_tensors=False):
    """Safe NPZ central-directory read: member names and compressed sizes.
    Member tensors are never decompressed; per-member shapes are out of scope
    for the tree-wide index (documented boundary)."""
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
    return {"n_members": len(infos),
            "uncompressed_bytes": sum(info.file_size for info in infos),
            "member_shapes": None}


CONTAINER_PARSERS = {"safetensors": safetensors_metadata, "npy": npy_metadata,
                     "npz": npz_metadata}


def iter_files(root, excluded_dirs=EXCLUDED_DIRS, exclude_abs=()):
    """Yield every file under root except version-control internals and the
    explicitly excluded absolute paths (e.g. the output directory itself, so
    the index never contains partially-written versions of its own outputs)."""
    root = Path(root)
    exclude_abs = [Path(p).resolve() for p in exclude_abs]
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in excluded_dirs)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            try:
                resolved = path.resolve()
            except OSError:
                yield path
                continue
            if any(excl == resolved or excl in resolved.parents
                   for excl in exclude_abs):
                continue
            yield path


def build_index(root, *, hash_limit=DEFAULT_HASH_LIMIT, extra_hash_paths=(),
                include_shapes_for=(), progress_every=20000, stdout=sys.stdout,
                exclude_abs=()):
    """Walk the tree once. Returns (records, exceptions) where records is a list
    of index dicts and exceptions the list of files that could not be read at
    all. extra_hash_paths / include_shapes_for are absolute paths."""
    root = Path(root)
    extra_hash = {Path(p).resolve() for p in extra_hash_paths}
    shape_wanted = {Path(p).resolve() for p in include_shapes_for}
    records, exceptions = [], []
    for count, path in enumerate(iter_files(root, exclude_abs=exclude_abs), 1):
        if progress_every and count % progress_every == 0:
            print(f"[semantic_index] {count} files...", file=stdout, flush=True)
        try:
            resolved = path.resolve()
            info = path.stat()
            rel = path.relative_to(root).as_posix()
        except OSError as exc:
            exceptions.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
            continue
        record = {"path": rel, "bytes": info.st_size, "mtime_utc": utc_iso(info.st_mtime)}
        try:
            with open(path, "rb") as stream:
                head = stream.read(4096)
            category = classify(path, head)
            record["category"] = category
            if category in ("safetensors", "npy", "npz", "image", "archive",
                            "torch_checkpoint_pickle", "compiled", "video",
                            "document_binary", "binary_unknown"):
                record["parse_status"] = "not_text"
                record["parse_detail"] = None
            elif info.st_size > DECODE_LIMIT:
                record["parse_status"], record["parse_detail"] = "skipped_size", None
            else:
                data = path.read_bytes()
                if category in ("json", "jsonl", "tabular") and info.st_size > PARSE_LIMIT:
                    record["parse_status"], record["parse_detail"] = "skipped_size", None
                else:
                    record["parse_status"], detail = parse_text_content(category, data, path)
                    record["parse_detail"] = detail
            if category in CONTAINER_PARSERS:
                try:
                    record["container"] = CONTAINER_PARSERS[category](
                        path, include_tensors=resolved in shape_wanted)
                except (Exception, MemoryError) as exc:  # noqa: BLE001 - a broken container is evidence
                    record["container"] = {"error": f"{type(exc).__name__}: {exc}"}
            if info.st_size <= hash_limit or resolved in extra_hash:
                try:
                    record["sha256"] = sha256_file(path)
                except (OSError, MemoryError) as exc:
                    record["hash_skipped"] = f"{type(exc).__name__}: {exc}"
            else:
                record["hash_skipped"] = "size_limit"
        except (OSError, MemoryError) as exc:
            record["category"] = record.get("category", "unreadable")
            record["parse_status"] = f"read_error:{type(exc).__name__}"
            record["parse_detail"] = str(exc)
        records.append(record)
    return records, exceptions


def write_outputs(records, exceptions, out_dir, summary_extra=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "SEMANTIC_FILE_INDEX.jsonl"
    problem_path = out_dir / "UNREADABLE_OR_BINARY.jsonl"
    summary_path = out_dir / "INDEX_SUMMARY.json"
    non_text = ("not_text",)
    with open(index_path, "w", encoding="utf-8", newline="\n") as stream, \
            open(problem_path, "w", encoding="utf-8", newline="\n") as problems:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
            status = record.get("parse_status", "")
            if status in non_text or status.startswith(("read_error", "decode_error",
                                                        "json_invalid", "jsonl_invalid")):
                problems.write(json.dumps(
                    {"path": record["path"], "bytes": record.get("bytes"),
                     "category": record.get("category"), "reason": status,
                     "detail": record.get("parse_detail"),
                     "sha256": record.get("sha256"),
                     "hash_skipped": record.get("hash_skipped")},
                    sort_keys=True, ensure_ascii=False) + "\n")
    by_category, by_status = {}, {}
    hashed = sum(1 for r in records if r.get("sha256"))
    total_bytes = sum(r.get("bytes", 0) for r in records)
    for record in records:
        by_category[record.get("category", "unreadable")] = \
            by_category.get(record.get("category", "unreadable"), 0) + 1
        by_status[record.get("parse_status", "unknown")] = \
            by_status.get(record.get("parse_status", "unknown"), 0) + 1
    summary = {
        "schema": "semantic-file-index-summary-v1",
        "files": len(records),
        "unreadable_walk_errors": len(exceptions),
        "hashed_files": hashed,
        "total_bytes": total_bytes,
        "by_category": dict(sorted(by_category.items())),
        "by_parse_status": dict(sorted(by_status.items())),
        "excluded_dirs": sorted(EXCLUDED_DIRS),
        "hash_limit_bytes": DEFAULT_HASH_LIMIT,
        "boundaries": [
            "NPZ member-level shapes are not parsed tree-wide (central directory only)",
            "files above the hash limit are size-only except extra_hash_paths",
            ".git is excluded; torch checkpoints are never executed or deserialized",
        ],
        **(summary_extra or {}),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    if exceptions:
        (out_dir / "WALK_ERRORS.json").write_text(
            json.dumps(exceptions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    result = {"index_path": index_path, "problem_path": problem_path,
              "summary_path": summary_path, "summary": summary}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hash-limit-mb", type=int, default=8)
    parser.add_argument("--extra-hash", action="append", nargs="*", default=[],
                        help="absolute paths hashed regardless of size (repeatable)")
    parser.add_argument("--include-shapes", action="append", nargs="*", default=[],
                        help="safetensors paths whose tensor list is stored in full "
                             "(repeatable)")
    args = parser.parse_args(argv)
    extra_hash = [p for group in args.extra_hash for p in group]
    include_shapes = [p for group in args.include_shapes for p in group]
    out_dir = Path(args.output_dir).resolve()
    records, exceptions = build_index(
        args.root, hash_limit=args.hash_limit_mb * 1024 * 1024,
        extra_hash_paths=extra_hash, include_shapes_for=include_shapes,
        exclude_abs=(out_dir,))
    result = write_outputs(records, exceptions, out_dir,
                           summary_extra={"root": str(Path(args.root).resolve()),
                                          "generator": "research/deployment_efficiency/semantic_index.py"})
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
