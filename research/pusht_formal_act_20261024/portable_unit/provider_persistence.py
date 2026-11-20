"""Synchronous checkpoint archives through the project's existing Drive Store.

No retries, refresh, namespace creation or VM control. Uncertain writes retain
the exact source archive and original Store journal for explicit reconciliation.
"""
import importlib.util
import os
import shutil
from pathlib import Path
import tarfile
import uuid
from .manifest import atomic, inside, read, sha
from .checkpoint_store import validate, receipt_metadata

TIER = "PROVIDER_API_FULL_BYTE_SHA256_READBACK"


class PersistenceUncertain(RuntimeError):
    """The checkpoint is local; inspect its original provider journal, never retry blindly."""


def archive_files(destination, files):
    """Deterministic archive, atomically published without overwriting."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_name(destination.name + "." + uuid.uuid4().hex + ".pending")
    with pending.open("xb") as stream:
        with tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for name, path in sorted(files.items()):
                inside(destination.parent, name)
                path = Path(path)
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.mtime = path.stat().st_size, 0o600, 0
                with path.open("rb") as source:
                    tf.addfile(info, source)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(pending, destination)
    pending.unlink()
    return destination


class Publisher:
    def __init__(self, store, namespace, boundary=None):
        self.store, self.namespace = store, namespace
        self.boundary = boundary
        self.bound = False

    @classmethod
    def from_manifest(cls, root, manifest, boundary=None):
        binding = manifest["runtime"]["provider"]
        path = inside(root, binding["transport_asset"])
        if sha(path) != binding["transport_sha256"]:
            raise ValueError("Provider transport source differs")
        spec = importlib.util.spec_from_file_location("formal_drive_transport", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        access = os.environ.get("DOASTRA_ACCESS_FILE")
        private = os.environ.get("DOASTRA_PROVIDER_PRIVATE")
        if not access or not private:
            raise ValueError("Explicit access-only file and private journal directory required")
        namespace_path = inside(root, binding["namespace_asset"])
        if sha(namespace_path) != binding["namespace_sha256"]:
            raise ValueError("Existing namespace manifest differs")
        namespace = read(namespace_path)
        if namespace.get("line") != "mainline":
            raise ValueError("Formal ACT requires the existing mainline namespace")
        api = module.DriveAPI(module.ShortAuth(Path(access)))
        return cls(module.Store(api, private=Path(private)), namespace, boundary)

    def publish(self, archive, generation):
        archive = Path(archive)
        expected_sha, expected_bytes = sha(archive), archive.stat().st_size
        from .access_boundary import complete_unit
        with complete_unit(self.boundary, closeout=True):
            if not self.bound:
                self.store.bind_namespace(self.namespace, "mainline")
                self.bound = True
            # Credential preparation failures precede any upload intent. Only an
            # original stable-ID journal makes a failed write outcome uncertain.
            try:
                result = self.store.put(archive, "mainline", generation, expected_sha, expected_bytes)
            except Exception as exc:
                journal = Path(self.store.private) / "uploads" / ("mainline-" + generation + ".json")
                if journal.is_file() and read(journal).get("file_id"):
                    raise PersistenceUncertain("Original provider journal requires GET-only reconciliation: " + type(exc).__name__) from None
                raise
        expected = dict(line="mainline", generation=generation, sha256=expected_sha,
                        bytes=expected_bytes, tier=TIER, parent_id=self.namespace["parent_id"])
        if any(result.get(k) != v for k, v in expected.items()) or not result.get("file_id"):
            raise ValueError("Provider returned a different archive identity")
        if sha(archive) != expected_sha or archive.stat().st_size != expected_bytes:
            raise ValueError("Archive changed during publication")
        return result

    def checkpoint(self, local_receipt, run_manifest):
        path = Path(local_receipt)
        value, obj = validate(path)
        directory = path.parent.parent / "provider"
        original_sha = sha(path)
        archive = archive_files(directory / (path.stem + ".tar"),
                                {obj.name: obj, "FINAL_COMMITTED.json": path,
                                 "RUN.json": Path(run_manifest)})
        receipt = self.publish(archive, "act_" + path.stem.replace(".", "_"))
        if sha(path) != original_sha:
            raise ValueError("Checkpoint receipt changed during publication")
        result = dict(receipt, schema="doastra.pusht.checkpoint-provider.v1",
                      status="PROVIDER_COMMITTED_READBACK_PASS", format="tar",
                      local_receipt_sha256=original_sha, local_receipt_status="COMMITTED",
                      checkpoint_sha256=value["sha256"], checkpoint_bytes=value["bytes"],
                      checkpoint_member=obj.name, local_archive=archive.name,
                      identity=value["identity"], step=value["step"])
        target = provider_receipt_path(path)
        try:
            atomic(target, result)
        except Exception as exc:
            raise PersistenceUncertain("Provider readback passed; local receipt incomplete: " + type(exc).__name__) from None
        # Only the redundant transfer archive is removed. Every original capsule,
        # receipt and provider generation remains retained.
        archive.unlink()
        return target

    def reconcile_checkpoint(self, local_receipt, run_manifest):
        """Explicit GET-only recovery of an uncertain original publication."""
        path = Path(local_receipt)
        local, obj = validate(path)
        archive = path.parent.parent / "provider" / (path.stem + ".tar")
        generation = "act_" + path.stem.replace(".", "_")
        journal = Path(self.store.private) / "uploads" / ("mainline-" + generation + ".json")
        original = read(journal)
        snapshot = dict(sha256=sha(archive), bytes=archive.stat().st_size,
                        line="mainline", generation=generation, parent=self.namespace["parent_id"])
        if any(original.get(k) != v for k, v in snapshot.items()):
            raise ValueError("Original transfer journal differs; no replacement write")
        with tarfile.open(archive) as tf:
            expected = {obj.name: obj, "FINAL_COMMITTED.json": path, "RUN.json": Path(run_manifest)}
            if len(tf.getmembers()) != 3 or set(tf.getnames()) != set(expected):
                raise ValueError("Original archive membership differs")
            import hashlib
            for name, source in expected.items():
                member = tf.getmember(name)
                if not member.isfile() or member.size != source.stat().st_size:
                    raise ValueError("Original archive member differs")
                checksum = hashlib.sha256()
                with tf.extractfile(member) as stream:
                    for block in iter(lambda: stream.read(1024**2), b""):
                        checksum.update(block)
                if checksum.hexdigest() != sha(source):
                    raise ValueError("Original archive content differs")
        file_id = original["file_id"]
        meta = self.store.api.metadata(file_id)
        if (int(meta.get("size", -1)) != snapshot["bytes"]
                or snapshot["parent"] not in meta.get("parents", [])
                or meta.get("appProperties", {}).get("sha256") != snapshot["sha256"]):
            raise ValueError("Original provider object incomplete or different; remains UNKNOWN")
        count = self.store.api.verify_bytes(file_id, snapshot["sha256"], snapshot["bytes"])
        if count != snapshot["bytes"]:
            raise ValueError("Original provider readback length differs")
        result = dict(schema="doastra.pusht.checkpoint-provider.v1",
            status="PROVIDER_COMMITTED_READBACK_PASS", tier=TIER, format="tar",
            file_id=file_id, parent_id=snapshot["parent"], line="mainline", generation=generation,
            sha256=snapshot["sha256"], bytes=count, reconciliation="GET_ONLY_ORIGINAL_STABLE_ID",
            local_receipt_sha256=sha(path), local_receipt_status="COMMITTED",
            checkpoint_sha256=local["sha256"], checkpoint_bytes=local["bytes"],
            checkpoint_member=obj.name, identity=local["identity"], step=local["step"])
        target = provider_receipt_path(path)
        if target.exists():
            require_readback(target, path)
            if read(target)["file_id"] != file_id:
                raise ValueError("Previously recorded provider ID differs")
        else:
            atomic(target, result)
        return target  # Original transfer journal and archive remain unchanged.

    def offload_cache(self, directory):
        """Retain all provider originals; release only redundant verified VM copies."""
        directory = Path(directory).resolve()
        rows = []
        for path in directory.glob('*.COMMITTED.json'):
            local = receipt_metadata(path)
            obj = directory / local['object']
            if obj.exists():
                validate(path)
                require_readback(provider_receipt_path(path), path)
                rows.append((local['step'], path.stat().st_mtime_ns, path, obj))
        rows.sort(key=lambda value: (value[0], value[1], value[2].name))
        keep = {row[2] for row in rows[-2:]}
        keep.update(row[2] for row in rows if row[0] in (0, 5000))
        for _, _, receipt, obj in rows:
            if receipt in keep: continue
            obj.resolve().relative_to(directory)
            proof = require_readback(provider_receipt_path(receipt), receipt)
            marker = receipt.with_name(receipt.stem + '.LOCAL_CACHE_OFFLOAD.json')
            atomic(marker, dict(status='VERIFIED_PROVIDER_ORIGINAL_LOCAL_CACHE_OFFLOAD_INTENT',
                original_receipt_sha256=sha(receipt), provider_file_id=proof['file_id'],
                provider_archive_sha256=proof['sha256'], checkpoint_sha256=proof['checkpoint_sha256']))
            obj.unlink()  # Exact redundant cache only; original receipt/provider object remain.
        return len(rows) - len(keep)

    def verify_checkpoint(self, provider_path, local_receipt):
        from .access_boundary import complete_unit
        provider = require_readback(provider_path, local_receipt)
        with complete_unit(self.boundary):
            count = self.store.api.verify_bytes(provider["file_id"], provider["sha256"], provider["bytes"])
        if count != provider["bytes"]:
            raise ValueError("Provider checkpoint archive length differs")
        return provider

    def restore_checkpoint(self, provider_path, local_receipt):
        """Return a capsule extracted from freshly read provider bytes."""
        provider = require_readback(provider_path, local_receipt)
        folder = Path(local_receipt).parent.parent / "restore" / uuid.uuid4().hex
        folder.mkdir(parents=True)
        archive = folder / "provider.tar"
        from .access_boundary import complete_unit
        with archive.open("xb") as stream:
            with complete_unit(self.boundary):
                count = self.store.api.verify_bytes(provider["file_id"], provider["sha256"],
                                                    provider["bytes"], output=stream)
            stream.flush()
            os.fsync(stream.fileno())
        if count != provider["bytes"] or sha(archive) != provider["sha256"]:
            raise ValueError("Fresh provider archive differs")
        local = read(local_receipt)
        expected = {"FINAL_COMMITTED.json", "RUN.json", local["object"]}
        with tarfile.open(archive) as tf:
            members = tf.getmembers()
            if len(members) != len(expected) or {m.name for m in members} != expected:
                raise ValueError("Provider checkpoint archive membership differs")
            for member in members:
                if not member.isfile():
                    raise ValueError("Provider archive contains a non-file member")
                path = inside(folder, member.name)
                with tf.extractfile(member) as source, path.open("xb") as out:
                    shutil.copyfileobj(source, out)
        if sha(folder / "FINAL_COMMITTED.json") != sha(local_receipt):
            raise ValueError("Provider original checkpoint receipt differs")
        _, obj = validate(folder / "FINAL_COMMITTED.json", local["identity"])
        if read(folder / "RUN.json")["identity"] != local["identity"]:
            raise ValueError("Provider original run identity differs")
        archive.unlink()  # Redundant verified transfer copy only.
        return obj


def provider_receipt_path(local_receipt):
    path = Path(local_receipt)
    return path.parent.parent / "provider" / (path.stem + ".PROVIDER.json")


def require_readback(receipt_path, local_receipt):
    provider = read(receipt_path)
    local = receipt_metadata(local_receipt)
    expected = dict(status="PROVIDER_COMMITTED_READBACK_PASS", tier=TIER,
                    local_receipt_sha256=sha(local_receipt), local_receipt_status="COMMITTED",
                    checkpoint_sha256=local["sha256"], checkpoint_bytes=local["bytes"],
                    checkpoint_member=local["object"], identity=local["identity"], step=local["step"])
    if any(provider.get(k) != v for k, v in expected.items()):
        raise ValueError("Provider receipt does not bind this exact complete checkpoint")
    return provider
