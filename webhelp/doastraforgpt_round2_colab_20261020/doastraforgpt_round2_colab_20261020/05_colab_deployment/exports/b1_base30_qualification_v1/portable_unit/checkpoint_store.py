"""Immutable objects; COMMITTED follows destination readback. No automatic deletion."""
import os
import shutil
import uuid
from pathlib import Path
from .manifest import atomic, inside, read, sha


def validate(receipt_path, identity=None):
    p = Path(receipt_path)
    r = read(p)
    if r.get("schema") != "doastra.round2.checkpoint.v1" or r.get("status") != "COMMITTED":
        raise ValueError("Not a committed generation")
    if identity is not None and r["identity"] != identity:
        raise ValueError("Checkpoint identity mismatch")
    obj = inside(p.parent, r["object"])
    if not obj.is_file() or obj.stat().st_size != r["bytes"] or sha(obj) != r["sha256"]:
        raise ValueError("Checkpoint readback mismatch")
    return r, obj


def commit(local_file, destination, metadata, parent=None):
    local_file, destination = Path(local_file), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    before = sha(local_file)
    size = local_file.stat().st_size
    generation = "g_" + str(metadata["step"]).zfill(6) + "_" + uuid.uuid4().hex
    obj = destination / (generation + ".pt")
    with local_file.open("rb") as src, obj.open("xb") as out:
        shutil.copyfileobj(src, out, 1024**2)
        out.flush()
        os.fsync(out.fileno())
    if obj.stat().st_size != size or sha(obj) != before or sha(local_file) != before:
        raise ValueError("Source/copy drift; no COMMITTED receipt")
    r = dict(metadata, schema="doastra.round2.checkpoint.v1", status="COMMITTED",
             object=obj.name, bytes=size, sha256=before, parent=parent)
    receipt = destination / (generation + ".COMMITTED.json")
    atomic(receipt, r)
    validate(receipt, metadata["identity"])
    return receipt


def latest_valid(directory, identity):
    good, rejected = [], []
    for p in Path(directory).glob("*.COMMITTED.json"):
        try:
            r, obj = validate(p, identity)
            good.append((int(r["step"]), p.name, p, r, obj))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rejected.append(dict(path=str(p), error=str(exc)))
    if not good:
        raise ValueError("No valid COMMITTED generation: " + str(rejected))
    _, _, p, r, obj = max(good)
    return p, r, obj, rejected


def prune(directory, identity, keep_steps=(0, 5000)):
    """Retire only verified objects belonging to this run, after two valid generations exist."""
    from .manifest import atomic, digest
    directory = Path(directory)
    valid = []
    for p in directory.glob("*.COMMITTED.json"):
        try:
            r, obj = validate(p, identity)
        except (ValueError, OSError, KeyError, TypeError):
            continue
        valid.append((r["step"], p.stat().st_mtime_ns, p, r, obj))
    valid.sort(key=lambda row: (row[0], row[1], row[2].name))
    if len(valid) < 3:
        return []
    keep = {row[2].name for row in valid[-2:]}
    for step in keep_steps:
        matches = [row for row in valid if row[0] == step]
        if matches:
            keep.add(matches[-1][2].name)
    retired = []
    for _, _, p, r, obj in valid:
        if p.name in keep:
            continue
        validate(p, identity)
        tombstone = p.with_name(p.name.replace(".COMMITTED.json", ".RETIRED.json"))
        atomic(tombstone, dict(status="RETIRED_BY_VERIFIED_RETENTION", original_receipt=r,
                              kept=sorted(keep)))
        # Exact object and receipt only; preserve every other file and all failed copies.
        obj.unlink()
        p.unlink()
        retired.append(tombstone.name)
    return retired


