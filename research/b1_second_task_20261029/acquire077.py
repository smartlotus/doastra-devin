"""Bounded one-shot acquisition of the six remaining verified SmolVLA wheels."""
from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import ssl
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INV = ROOT / "reports/b1_second_task_20261028/smol_acquisition076/INVENTORY.json"
OUT = ROOT / "reports/b1_second_task_20261029/smol_acquisition077"
RUNTIME = ROOT / ".runtime/smol_acquisition077"
WHEELS = RUNTIME / "wheels"
FLOOR = 3_500_000_000
CAP = 40 * 1024 * 1024
TIMEOUT = 180


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def free() -> int:
    return shutil.disk_usage(ROOT.anchor).free


def write(name: str, value: object) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


class NoRedirect(http.client.HTTPSConnection):
    pass


def main() -> int:
    if RUNTIME.exists() or OUT.exists():
        raise SystemExit("write-once target already exists; no retry")
    inv = json.loads(INV.read_text(encoding="utf-8"))
    rows = inv["remaining_six"]
    total = sum(int(r["size"]) for r in rows)
    if total > CAP:
        raise SystemExit("planned payload exceeds cap")
    before = free()
    write("CONTRACT.json", {"stage": "smol_acquisition077", "wheel_count": len(rows), "payload_bytes": total, "cap_bytes": CAP, "max_requests": len(rows), "retry": False, "redirect": False, "floor_bytes": FLOOR, "timeout_seconds": TIMEOUT, "source": "INVENTORY.json remaining_six", "installation": False, "model_probe": False})
    if before < FLOOR + total + 32 * 1024 * 1024:
        write("RESULT.json", {"status": "SPACE_STOP", "free_before": before, "required_bytes": FLOOR + total + 32 * 1024 * 1024})
        return 2
    WHEELS.mkdir(parents=True)
    ctx = ssl.create_default_context()
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.maximum_version = ssl.TLSVersion.TLSv1_3
    result = {"status": "PREFLIGHT", "attempts": [], "free_before": before, "body_saved_bytes": 0, "failures": 0, "started_epoch": time.time()}
    for row in rows:
        url = row["url"]
        parsed = urllib.parse.urlsplit(url)
        dest = WHEELS / row["filename"]
        part = dest.with_suffix(dest.suffix + ".partial")
        rec = {"name": row["name"], "url": url, "expected_bytes": row["size"], "expected_sha256": row["sha256"]}
        result["attempts"].append(rec)
        if result["body_saved_bytes"] + row["size"] > CAP:
            rec["error"] = "CAP_STOP"
            result["failures"] += 1
            break
        try:
            conn = NoRedirect(parsed.hostname, parsed.port or 443, timeout=45)
            path = urllib.parse.urlunsplit(("", "", parsed.path, parsed.query, ""))
            conn.request("GET", path, headers={"Accept-Encoding": "identity", "User-Agent": "doastraforgpt-acquisition077"})
            response = conn.getresponse()
            rec["status"] = response.status
            rec["headers"] = dict(response.getheaders())
            if response.status != 200:
                raise RuntimeError(f"HTTP_STATUS_{response.status}")
            length = response.getheader("Content-Length")
            if length is None or int(length) != row["size"]:
                raise RuntimeError("CONTENT_LENGTH_MISMATCH")
            if response.getheader("Content-Encoding", "identity").lower() != "identity":
                raise RuntimeError("CONTENT_ENCODING_NOT_IDENTITY")
            digest = hashlib.sha256()
            count = 0
            with part.open("wb") as sink:
                while count < row["size"]:
                    block = response.read(min(1024 * 1024, row["size"] - count))
                    if not block:
                        raise RuntimeError("TRUNCATED_BODY")
                    sink.write(block)
                    digest.update(block)
                    count += len(block)
            if count != row["size"] or digest.hexdigest() != row["sha256"]:
                raise RuntimeError("SHA256_MISMATCH")
            part.replace(dest)
            rec.update({"body_bytes": count, "sha256": digest.hexdigest(), "verified": True})
            result["body_saved_bytes"] += count
        except Exception as exc:
            rec.update({"verified": False, "error": f"{type(exc).__name__}: {exc}"})
            result["failures"] += 1
            result["status"] = "STOPPED_FIRST_FAILURE"
            write("RESULT.json", result)
            return 3
        finally:
            try:
                conn.close()
            except Exception:
                pass
        write("RESULT.json", result)
    result.update({"status": "COMPLETE_SIX_WHEELS" if result["failures"] == 0 and len(result["attempts"]) == len(rows) else result.get("status", "STOPPED"), "free_after": free(), "installation_attempts": 0, "model_probe_attempts": 0, "provider_calls": 0})
    write("RESULT.json", result)
    return 0 if result["status"] == "COMPLETE_SIX_WHEELS" else 4


if __name__ == "__main__":
    raise SystemExit(main())
