"""Reuse the public Drive transport with a separately bound pi0 namespace."""
import importlib.util
from pathlib import Path
import time
from .core import read, sha, write


class Storage:
    def __init__(self, root):
        self.root = Path(root)
        binding = read(self.root / "PUBLIC_STORAGE.json")
        module_path = self.root / "drive_transport.py"
        if sha(module_path) != binding["transport_sha256"] or sha(self.root / "NAMESPACE.json") != binding["namespace_sha256"]:
            raise ValueError("Frozen public storage code/namespace mismatch")
        spec = importlib.util.spec_from_file_location("pi0_public_drive", module_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        api = mod.DriveAPI(mod.ShortAuth(self.root / ".private/access.json"))
        self.store = mod.Store(api, private=self.root / ".private/transport")
        self.store.bind_namespace(read(self.root / "NAMESPACE.json"), "pi0")

    def commit(self, path, role):
        path = Path(path).resolve()
        relative = path.relative_to(self.root.resolve())
        if any(p.startswith(".") for p in relative.parts):
            raise ValueError("Private files cannot be uploaded")
        digest = sha(path)
        generation = "pi0-min-" + digest
        receipt_path = self.root / "provider_receipts" / (generation + ".json")
        if receipt_path.exists():
            receipt = read(receipt_path)
            if receipt["sha256"] != digest or receipt["bytes"] != path.stat().st_size:
                raise ValueError("Existing persistence receipt differs")
            return receipt
        result = self.store.put(path, "pi0", generation, digest, path.stat().st_size)
        if result["sha256"] != digest or result["bytes"] != path.stat().st_size or result["tier"] != "PROVIDER_API_FULL_BYTE_SHA256_READBACK":
            raise ValueError("Independent provider readback failed")
        write(receipt_path, {**result, "role": role, "observed_epoch": time.time()})
        return result
