"""Immutable objects; COMMITTED follows destination readback. No automatic deletion."""
import os
import shutil
import uuid
from pathlib import Path
from .manifest import atomic, inside, read, sha


def capacity_check(local_directory,run_directory,budget):
    """Reserve one complete generation; never reclaim committed cloud objects."""
    keys=("checkpoint_reserve_bytes","max_output_bytes","min_free_bytes")
    if any(type(budget.get(k)) is not int or budget[k]<=0 for k in keys):
        raise ValueError("Freeze positive integer checkpoint reserve/output/free-space budgets")
    reserve=budget["checkpoint_reserve_bytes"]
    if reserve>budget["max_output_bytes"]:
        raise ValueError("Checkpoint reserve exceeds total output cap")
    local=Path(local_directory).resolve()
    existing=local if local.exists() else next(p for p in local.parents if p.exists())
    used=sum(p.stat().st_size for p in Path(run_directory).rglob("*") if p.is_file())
    if used+reserve>budget["max_output_bytes"]:
        raise RuntimeError("All-generation output reserve unavailable; no checkpoint is deleted")
    if shutil.disk_usage(existing).free<budget["min_free_bytes"]+reserve:
        raise RuntimeError("Local checkpoint reserve unavailable; previous commits preserved")
    return dict(reserve_bytes=reserve,used_output_bytes=used,retention="ALL_COMMITTED_GENERATIONS")


def receipt_metadata(receipt_path, identity=None):
    p = Path(receipt_path)
    r = read(p)
    if r.get("schema") != "doastra.round2.checkpoint.v1" or r.get("status") != "COMMITTED":
        raise ValueError("Not a committed generation")
    if identity is not None and r["identity"] != identity:
        raise ValueError("Checkpoint identity mismatch")
    if (type(r.get("bytes")) is not int or r["bytes"] <= 0
            or type(r.get("step")) is not int or r["step"] < 0
            or not isinstance(r.get("sha256"), str) or len(r["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in r["sha256"])):
        raise ValueError("Malformed checkpoint metadata")
    inside(p.parent, r["object"])
    return r


def validate(receipt_path, identity=None):
    p = Path(receipt_path)
    r = receipt_metadata(p, identity)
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
    pending = destination / (generation + ".pending")
    with local_file.open("rb") as src, pending.open("xb") as out:
        shutil.copyfileobj(src, out, 1024**2)
        out.flush()
        os.fsync(out.fileno())
    if pending.stat().st_size != size or sha(pending) != before or sha(local_file) != before:
        raise ValueError("Source/copy drift; no COMMITTED receipt")
    os.link(pending, obj)
    pending.unlink()
    r = dict(metadata, schema="doastra.round2.checkpoint.v1", status="COMMITTED",
             object=obj.name, bytes=size, sha256=before, parent=parent,
             verification_level="DESTINATION_FILESYSTEM_SIZE_AND_SHA256_READBACK")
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


