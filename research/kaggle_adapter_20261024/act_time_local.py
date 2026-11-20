"""Kaggle-local ACT-TIME formal36 runner.

It preserves the frozen contract and scientific worker, while replacing the
Drive-only per-unit publisher with an explicit Kaggle working-directory
full-byte receipt.  The receipt tier is intentionally distinct from the
original provider tier and therefore cannot be mistaken for the Colab run.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import tarfile
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def receipt(path: Path, label: str, out: Path) -> dict:
    path = Path(path)
    value = {"tier": "KAGGLE_LOCAL_FULL_BYTE_SHA256", "label": label,
             "bytes": path.stat().st_size, "sha256": sha(path),
             "provider": "kaggle-working-output"}
    out.mkdir(parents=True, exist_ok=True)
    target = out / (label.replace("/", "_") + ".json")
    target.write_text(json.dumps(value, indent=2), encoding="utf8")
    return value


def archive(directory: Path, target: Path) -> None:
    with tarfile.open(target, "w") as stream:
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path != target:
                stream.add(path, arcname=path.relative_to(directory).as_posix(), recursive=False)


def patched_evaluator():
    """Load the unchanged evaluator with the explicit Kaggle receipt tier."""
    source_path = Path(__file__).resolve().parents[2] / "research/act_time_20261021/formal_evaluate.py"
    source = source_path.read_text(encoding="utf8")
    source = source.replace(
        "receipt.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'",
        "receipt.get('tier') not in ('PROVIDER_API_FULL_BYTE_SHA256_READBACK', 'KAGGLE_LOCAL_FULL_BYTE_SHA256')",
    )
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(
        "research.act_time_20261021.formal_evaluate_kaggle", loader=None))
    module.__package__ = "research.act_time_20261021"
    exec(compile(source, str(source_path), "exec"), module.__dict__)
    return module


def run(base: str, output: str) -> dict:
    base, output = Path(base).resolve(), Path(output).resolve()
    os.environ.update(PYTHONPATH=str(base), HF_HUB_OFFLINE="1",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8", MUJOCO_GL="osmesa",
                      PYOPENGL_PLATFORM="osmesa", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1")
    import sys
    sys.path.insert(0, str(base))
    from research.act_time_20261021.formal_contract import read, file_sha
    from research.act_time_20261021.formal_model import load
    from research.act_time_20261021.formal_native import Native
    from research.act_time_20261021.formal_qualify import qualify
    contract_path = base / "CONTRACT_METADATA_BOUND.json"
    contract = read(contract_path)
    evaluator = patched_evaluator()
    contract = evaluator.preflight(contract_path, base)
    output.mkdir(parents=True, exist_ok=False)
    receipts = output / "kaggle_receipts"
    events = output / "MODEL_EVENTS.jsonl"
    event, counts = evaluator.event_writer(events)
    model, stats, identity = load(contract, base, event)
    qualification = qualify(base, contract, output / "qualification", model, stats, identity)

    def publish_open(path, unit):
        r = receipt(path, "open-" + unit["id"], receipts)
        (Path(path).parent / "OPEN_PROVIDER.json").write_text(json.dumps(r, indent=2), encoding="utf8")

    def publish_unit(directory, unit):
        target = Path(directory) / "payload.tar"
        archive(Path(directory), target)
        return receipt(target, "unit-" + unit["id"], receipts)

    result = evaluator.evaluate(
        contract, output, model, stats, identity,
        lambda event: Native(base / contract["bindings"]["native_package"]["path"], event),
        publish_unit, publish_open, before_unit=None,
    )
    final = {"status": "KAGGLE_LOCAL_FORMAL36_COMPLETE" if result.get("scientific_complete") else "KAGGLE_LOCAL_PARTIAL",
             "contract_sha256": file_sha(contract_path), "qualification": qualification,
             "summary": result, "receipt_tier": "KAGGLE_LOCAL_FULL_BYTE_SHA256",
             "provider_persistence_verified": False, "drive_persistence_verified": False,
             "automatic_replay": False}
    (output / "FINAL.json").write_text(json.dumps(final, indent=2, allow_nan=False), encoding="utf8")
    return final


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.base, args.output), indent=2, allow_nan=False))
