"""Create a bounded offline overlay of the 480 original recovery NPZs."""
import argparse
import gzip
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
MAX_TOTAL = 64 * 1024**2
MAX_MEMBER = 2 * 1024**2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_checkout", type=Path)
    parser.add_argument("archive", type=Path, help="New .tar.gz path in an existing scratch directory")
    args = parser.parse_args()
    source = args.original_checkout.resolve(strict=True)
    output = args.archive.absolute()
    receipt = output.with_name(output.name + ".sha256.json")
    if not output.name.endswith(".tar.gz") or output.exists() or receipt.exists():
        parser.error("Choose a new .tar.gz and receipt location")
    original = json.loads((HERE / "EXTERNAL_INPUTS.json").read_bytes())
    rows = sorted((item for item in original["files"] if item["group"] == "recovery"),
                  key=lambda item: item["path"])
    if len(rows) != len({r["path"] for r in rows}) or len(rows) != 480:
        raise ValueError("Expected 480 unique pinned NPZ originals")
    bundle_bytes = sum(row["bytes"] for row in rows)
    if not all(0 < row["bytes"] <= MAX_MEMBER for row in rows) or bundle_bytes > MAX_TOTAL:
        raise ValueError("Declared sources exceed offline bounds")
    with tempfile.TemporaryDirectory(prefix=".recovery-pack-", dir=output.parent) as temporary:
        staging = Path(temporary) / output.name
        with staging.open("xb") as target:
            with gzip.GzipFile(fileobj=target, mode="wb", filename="", mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w|") as archive:
                    for row in rows:
                        name = row["path"]
                        path = (source / name).resolve(strict=True)
                        if not path.is_relative_to(source) or path.suffix != ".npz":
                            raise ValueError(f"Unexpected source path: {name}")
                        with path.open("rb") as stream:
                            data = stream.read(MAX_MEMBER + 1)
                        if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                            raise ValueError(f"Historical source bytes differ: {name}")
                        member = tarfile.TarInfo(name)
                        member.size = len(data)
                        member.mode = 0o644
                        archive.addfile(member, BytesIO(data))
        with staging.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        summary = {"status": "LOCAL_ORIGINAL_RECOVERY_OVERLAY_VERIFIED", "archive_name": output.name,
                   "bytes": staging.stat().st_size, "sha256": digest, "members": len(rows),
                   "original_bytes": bundle_bytes, "provider_writes": 0, "automatic_replay": False}
        receipt_stage = Path(temporary) / receipt.name
        receipt_stage.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        os.link(staging, output)
        try:
            os.link(receipt_stage, receipt)
        except OSError:
            output.unlink()
            raise
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

