"""Check the portable source tree without downloads, cloud calls, or jobs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True

from export_source import SKILLS, secret_findings


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path("devin/BUNDLE_MANIFEST.json")
CHECKOUT_BUDGET = 175_000_000  # raised from 150 MB on 2026-11-20 to leave room for compact sprint results
FILE_BUDGET = 5_000_000
REQUIRED = (
    "AGENTS.md", ".ops/PROJECT.md", ".ops/PROTOCOL.md", ".ops/config.json", ".ops/tools/ops.py",
    "devin/SETUP.md", "devin/CONTINUATION.md", "devin/SOURCE_MAP.json",
    "devin/evidence/INVENTORY.json", "devin/evidence/verify.py",
    "src/spatial/__main__.py", "configs/research.json", "scripts/colab_cli_20261020/requirements-cli.lock",
    "plans/20261112_ab_a_next/A2_SCOPED_PILOT_PROTOCOL_001.json",
    "plans/20261118_recovery_execution/SAME_STATE_MEASUREMENT.md",
    "papers/20261031_component_attainment_rss2027/revision_20261118/manuscript.md",
)
CACHE_ROOTS = (
    "HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "TORCH_HOME", "TORCH_EXTENSIONS_DIR",
    "MPLCONFIGDIR", "XDG_CACHE_HOME", "TEMP", "TMP", "TMPDIR", "CUDA_CACHE_PATH", "NUMBA_CACHE_DIR",
)


def tracked():
    result = subprocess.run(["git", "ls-files", "-z", "--cached"], cwd=ROOT, check=True, capture_output=True)
    return sorted(set(filter(None, result.stdout.decode().split("\0"))))


def validate(paths):
    rows = []
    errors = []
    for path in paths:
        file = ROOT / path
        if path == MANIFEST.as_posix():
            continue
        if file.is_symlink() or not file.is_file():
            errors.append(f"{path}: expected a regular file")
            continue
        size = file.stat().st_size
        if size > FILE_BUDGET:
            errors.append(f"{path}: {size} bytes exceeds per-file budget")
            continue
        content = file.read_bytes()
        findings = secret_findings(content)
        if findings:
            errors.append(f"{path}: {', '.join(findings)}")
        if content.startswith(b"version https://git-lfs.github.com/spec/v1"):
            errors.append(f"{path}: LFS pointer")
        rows.append({"path": path, "bytes": size, "sha256": hashlib.sha256(content).hexdigest()})
    if errors:
        raise SystemExit("\n".join(errors))
    total = sum(row["bytes"] for row in rows)
    if total > CHECKOUT_BUDGET:
        raise SystemExit(f"Payload is {total:,} bytes and exceeds the checkout budget")
    return rows, total


def run(*command, env=None):
    subprocess.run(command, check=True, cwd=ROOT, env=env)


def smoke():
    env = dict(os.environ)
    env.update({key: str(ROOT / ".runtime" / "devin-inspection" / key.lower()) for key in CACHE_ROOTS})
    env.update({
        "PYTHONPATH": str(ROOT / "src"), "PYTHONNOUSERSITE": "1", "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
    })
    run(sys.executable, "-B", "-m", "spatial", "status", env=env)
    run(sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-p", "test_core.py", env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write-manifest", action="store_true", help="Snapshot the staged portable file list")
    group.add_argument("--verify-manifest", action="store_true", help="Verify original snapshot byte identity")
    args = parser.parse_args()
    required = (*REQUIRED, *(f".agents/skills/{name}/SKILL.md" for name in SKILLS))
    manifest_file = ROOT / MANIFEST
    if (ROOT / ".git").exists():
        paths = tracked()
    elif manifest_file.is_file() and not args.write_manifest:
        paths = [row["path"] for row in json.loads(manifest_file.read_text(encoding="utf-8"))["files"]]
        args.verify_manifest = True
    else:
        parser.error("expected a Git checkout or a complete source archive")
    missing = set(required) - set(paths)
    if missing:
        raise SystemExit(f"Missing tracked entrypoints: {', '.join(sorted(missing))}")
    rows, total = validate(paths)
    if args.write_manifest:
        manifest_file.write_text(
            json.dumps({"schema_version": 1, "bytes": total, "files": rows}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.verify_manifest:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if rows != manifest["files"] or total != manifest["bytes"]:
            current = {row["path"]: row["sha256"] for row in rows}
            expected = {row["path"]: row["sha256"] for row in manifest["files"]}
            changed = sorted(set(current) ^ set(expected) | {p for p in expected if p in current and expected[p] != current[p]})
            raise SystemExit("Original snapshot differs at: " + ", ".join(changed[:20]))
    smoke()
    print(json.dumps({
        "tracked_payload_bytes": total, "files": len(rows), "project_skills": len(SKILLS),
        "free_disk_bytes": shutil.disk_usage(ROOT).free, "cpu_core_smoke": "PASS",
    }))


if __name__ == "__main__":
    main()
