"""Strict manifests and non-overwriting archive staging. Standard library only."""
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import tarfile
import uuid

SCHEMA = "doastra.round2.portable.v1"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf8")).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def relative(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("Non-portable path: " + str(value))
    p = PurePosixPath(value)
    if p.is_absolute() or PureWindowsPath(value).drive or ".." in p.parts or p.as_posix() != value:
        raise ValueError("Unsafe relative path: " + value)
    return p


def inside(root, value):
    root = Path(root).resolve()
    p = root.joinpath(*relative(value).parts)
    p.resolve().relative_to(root)
    current = p
    while current != root:
        if current.is_symlink():
            raise ValueError("Symlink path")
        current = current.parent
    return p


def atomic(path, value, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("x", encoding="utf8") as f:
            f.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if replace:
            os.replace(temp, path)
        else:
            with path.open("xb") as out, temp.open("rb") as src:
                shutil.copyfileobj(src, out)
                out.flush()
                os.fsync(out.fileno())
    finally:
        temp.unlink(missing_ok=True)


def verify(root, manifest=None):
    root = Path(root).resolve()
    m = read(root / "manifest.json") if manifest is None else manifest
    if m.get("schema") != SCHEMA:
        raise ValueError("Unknown manifest schema")
    if m.get("contract_id") != digest({k: v for k, v in m.items() if k != "contract_id"}):
        raise ValueError("Contract digest differs")
    assets = m.get("assets")
    if not isinstance(assets, list) or not assets:
        raise ValueError("Nonempty content-addressed assets required")
    paths = set()
    for a in assets:
        rel = a["relative_path"]
        relative(rel)
        if rel == "manifest.json" or rel in paths:
            raise ValueError("Duplicate/self-referential asset")
        paths.add(rel)
        p = inside(root, rel)
        if not p.is_file() or p.stat().st_size != a["size_bytes"] or sha(p) != a["sha256"]:
            raise ValueError("Missing or changed asset: " + rel)
    return m


def stage(archive, expected_sha, destination, max_bytes=40 * 1024**3, max_members=100000):
    archive, destination = Path(archive), Path(destination)
    if len(expected_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_sha):
        raise ValueError("Invalid archive SHA256")
    if sha(archive) != expected_sha:
        raise ValueError("Archive SHA256 mismatch")
    if destination.exists():
        raise FileExistsError("Use a new explicit staging directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tf:
        seen, members, total = set(), [], 0
        for item in tf:
            relative(item.name)
            if item.name in seen or not (item.isfile() or item.isdir()) or item.size < 0:
                raise ValueError("Duplicate, link or special archive member: " + item.name)
            seen.add(item.name)
            members.append(item)
            total += item.size
            if len(members) > max_members or total > max_bytes:
                raise ValueError("Archive capacity bound exceeded")
        if shutil.disk_usage(destination.parent).free < total + 1024**3:
            raise ValueError("Insufficient staging disk reserve")
        temp = destination.with_name("." + destination.name + "." + uuid.uuid4().hex)
        temp.mkdir()
        for item in members:
            p = inside(temp, item.name)
            if item.isdir():
                p.mkdir(parents=True, exist_ok=True)
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(item) as src, p.open("xb") as out:
                    shutil.copyfileobj(src, out)
        verify(temp)
        temp.rename(destination)
    return destination


def positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Positive finite observed value required: " + name)
    return value


import subprocess
import os
ROOT=Path('/content/doastra_round2/b1_input_4c43f70967fbad01')
ARCHIVE=Path('/content/doastra_round2/incoming/b1_base30_qualification_v2.tar.xz')
EXPECTED='49e1dca4c3169be83c75ae1ea897fe12c2b5e873502275d131feef5ceeb6fa25'
if sha(ARCHIVE)!=EXPECTED:raise ValueError('Transferred archive SHA mismatch')
import lzma
original=hashlib.sha256()
with lzma.open(ARCHIVE,'rb') as source:
    for block in iter(lambda:source.read(1024**2),b''):original.update(block)
if original.hexdigest()!='4c43f70967fbad01ba084b1b2a46f4f435d77a50a71f8cfd25b4ba12d1516a92':
    raise ValueError('Decompressed original archive SHA mismatch')
if ROOT.exists():outer=verify(ROOT)
else:
    stage(ARCHIVE,EXPECTED,ROOT,max_bytes=512*1024**2,max_members=500)
    outer=verify(ROOT)
if outer['contract_id']!='adf631e2e1f9cedf09ddf996e27ea95a1da2ca596b51d403e1d022f99539737c':
    raise ValueError('B1 input identity differs')
py=Path('/content/doastra_round2/env_attempt_01/venv/bin/python')
env=dict(os.environ,PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
probe="from pathlib import Path; import sys; from cubeplace_unit.worker import load_inputs; a,c=load_inputs(Path(sys.argv[1])); print(a['contract_id'],len(c['data']['base30_ids']),len(c['data']['validation_ids']))"
subprocess.run([str(py),'-B','-c',probe,str(ROOT)],cwd=ROOT,env=env,check=True,timeout=90)
result=dict(status='CLI_TRANSFER_HASH_SOURCE_AND_DATA_PASS_NOT_GPU_QUALIFIED',archive_sha256=EXPECTED,contract_id=outer['contract_id'],root=str(ROOT),qualification_run_name=outer['qualification']['run_name'],formal_updates=0)
print(json.dumps(result,indent=2))
