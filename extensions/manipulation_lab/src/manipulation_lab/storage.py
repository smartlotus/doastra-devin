"""Contained writes and verifiable identities, independent of spatial.*."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parents[1]


def inside(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    resolved = path.resolve()
    if resolved == ROOT or ROOT not in resolved.parents:
        raise ValueError("Output must be below manipulation_lab")
    return resolved


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_write(path, value, *, replace=False):
    path = inside(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            for attempt in range(6):
                try:
                    os.replace(name, path)
                    break
                except PermissionError:
                    if os.name != "nt" or attempt == 5:
                        raise
                    time.sleep(.01 * (attempt + 1))
        elif os.name == "nt":
            os.rename(name, path)
        else:
            os.link(name, path)
            os.unlink(name)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_json(path, value, *, replace=False):
    atomic_write(path, (canonical(value) + "\n").encode(), replace=replace)


def identity(spec, render):
    import importlib.metadata
    sources = [*sorted((ROOT / "src").rglob("*.py")), *sorted((ROOT / "scripts").glob("*.ps1")),
               *sorted((ROOT / "assets").rglob("*")), ROOT / "requirements.lock", ROOT / "pyproject.toml"]
    return {"spec": spec.to_dict(), "render": render,
            "source": "simulation_expert", "purpose": "development_only",
            "files": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sources if p.is_file()},
            "packages": {n: importlib.metadata.version(n) for n in ("numpy", "mujoco", "Pillow", "psutil")}}


def verify_assets():
    base = ROOT / "assets/so100"
    receipt = read_json(base / "PROVENANCE.json")
    for row in receipt["files"]:
        p = (base / row["path"]).resolve()
        if base not in p.parents or not p.is_file() or file_hash(p) != row["sha256"]:
            raise ValueError(f"Asset identity mismatch: {row['path']}")
    return {"files": len(receipt["files"]), "license": receipt["license"], "status": "PASS"}


def archive_sources(run, code_identity):
    import io
    import zipfile
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as out:
        for relative, expected in code_identity["files"].items():
            source = ROOT / relative
            if file_hash(source) != expected:
                raise ValueError("Source changed during freeze")
            out.write(source, relative)
    atomic_write(inside(run) / "source.zip", archive.getvalue())
    return file_hash(inside(run) / "source.zip")
