"""A03/A08 support: protected-path write guard and an explicit source closure.

The historical lab identity covered ``src/**/*.py`` and ``scripts/*.ps1`` inside the extension but
not ``scripts/*.py`` drivers nor cross-directory helpers under ``research/``. The closure here is
an explicit list, so changing a driver or a helper changes the identity.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]

PROTECTED_ROOTS = [
    "runs", "data", ".runtime",
    "extensions/manipulation_lab/runs",
    "extensions/manipulation_lab/reports/rc1_collection_freeze",
    "extensions/manipulation_lab/reports/rc1_pilot_decision_20260930",
    "extensions/manipulation_lab/reports/c01_support_freeze_20260930",
    "reports/l1_model_master_20260929",
    "reports/n9_spatial_response_5703c375964a",
]
EXTERNAL_READONLY = [
    "C:/Users/28389/Desktop/lerobot",
    "C:/Users/28389/Desktop/doastra",
    "C:/Users/28389/Desktop/so101-workspace",
]
ALLOWED_WRITE_ROOTS = [
    "plans/20261001_evidence_repair_and_research",
    "reports/research_audit_20261001",
    "research/audit_20261001",
    "tests/audit_20261001",
    "scripts/research_audit_cpu_20261001.ps1",
]
PERMITTED_PATCHES = [
    "extensions/manipulation_lab/scripts/run_rc1_spatial_eval_20260930.py",
    "extensions/manipulation_lab/src/manipulation_lab/rc1_pilot.py",
]


class ProtectedPathViolation(RuntimeError):
    pass


def guard_path(target, *, project_root: Path = PROJECT, extra_allowed=()) -> Path:
    """Refuse any write outside the approved new roots and permitted patches."""
    p = Path(target)
    if not p.is_absolute():
        p = project_root / p
    try:
        resolved = p.resolve()
        rel = resolved.relative_to(project_root).as_posix()
    except (ValueError, OSError):
        rel = str(resolved)
    for ext in EXTERNAL_READONLY:
        if rel.replace("\\", "/") == ext or rel.replace("\\", "/").startswith(ext + "/") \
                or str(resolved).replace("\\", "/").startswith(ext + "/"):
            raise ProtectedPathViolation(f"external read-only tree: {rel}")
    for root in PROTECTED_ROOTS:
        if rel == root or rel.startswith(root + "/"):
            raise ProtectedPathViolation(f"historical protected tree: {rel}")
    permitted = list(ALLOWED_WRITE_ROOTS) + list(extra_allowed) + list(PERMITTED_PATCHES)
    if any(rel == w or rel.startswith(w.rstrip("/") + "/") for w in permitted):
        return resolved
    raise ProtectedPathViolation(f"outside approved write scope: {rel}")


def protected_write(path, data: bytes, *, extra_allowed=()):
    target = guard_path(path, extra_allowed=extra_allowed)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkstemp(prefix=".pending-", dir=str(target.parent))[1])
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return target


PATTERNS = {
    "lab_python": "extensions/manipulation_lab/src/**/*.py",
    "lab_powershell": "extensions/manipulation_lab/scripts/*.ps1",
    "lab_assets": "extensions/manipulation_lab/assets/**",
    "lab_lock": "extensions/manipulation_lab/requirements.lock",
    "project_python": "src/**/*.py",
    "project_scripts_py": "scripts/*.py",
    "project_scripts_ps1": "scripts/*.ps1",
    "cross_root_helpers": "research/generalization/*.py",
    "configs": "configs/*.json",
    "lab_configs": "extensions/manipulation_lab/configs/*.json",
}


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _expand(root: Path, pattern: str):
    # fnmatch-free globbing through pathlib keeps ** semantics on Windows paths.
    return sorted(p for p in root.glob(pattern) if p.is_file())


def compute_closure(root: Path = PROJECT, *, patterns=None, extra_files=()):
    root = Path(root)
    patterns = patterns or PATTERNS
    files = {}
    for label, pattern in patterns.items():
        for p in _expand(root, pattern):
            rel = p.relative_to(root).as_posix()
            files[rel] = {"sha256": file_hash(p), "role": label}
    for rel in extra_files:
        p = root / rel
        if p.is_file():
            files[rel] = {"sha256": file_hash(p), "role": "explicit"}
    digest = hashlib.sha256(json.dumps(
        {k: v["sha256"] for k, v in sorted(files.items())},
        separators=(",", ":"), sort_keys=True).encode()).hexdigest()
    return {"schema": "source-closure-v1", "root": str(root), "file_count": len(files),
            "closure_sha256": digest, "files": files,
            "coverage_notes": {
                "python_drivers_under_scripts": bool(patterns.get("project_scripts_py")),
                "cross_directory_helpers": bool(patterns.get("cross_root_helpers")),
                "installed_external_library": "referenced by version and hash only; never copied into this closure",
            },
            "provenance_limit": "this is a present-tree closure. It cannot be asserted to equal the bytes that executed a historical run unless that run's source.zip is extracted and compared; the historical lab identity omitted scripts/*.py drivers and cross-root helpers."}


def compare_closure(baseline: dict, current: dict):
    changed, added, removed = [], [], []
    b = {k: v["sha256"] for k, v in baseline["files"].items()}
    c = {k: v["sha256"] for k, v in current["files"].items()}
    for key in sorted(set(b) | set(c)):
        if key not in c:
            removed.append(key)
        elif key not in b:
            added.append(key)
        elif b[key] != c[key]:
            changed.append(key)
    return {"changed": changed, "added": added, "removed": removed,
            "closure_equal": b == c,
            "identity_changed": (b != c)}


def protected_diff(baseline_hashes: dict, *, project_root: Path = PROJECT):
    unchanged, changed, missing, errored = [], [], [], []
    for rel, expected in sorted((baseline_hashes or {}).items()):
        if rel.startswith("__missing_dir__:"):
            continue
        if expected in ("SKIPPED_TOO_LARGE", "ABSENT") or str(expected).startswith("ERROR "):
            errored.append({"path": rel, "baseline": expected})
            continue
        p = project_root / rel
        if not p.is_file():
            missing.append(rel)
            continue
        try:
            got = file_hash(p)
        except Exception as exc:  # noqa: BLE001
            errored.append({"path": rel, "baseline": expected, "error": f"{type(exc).__name__}: {exc}"})
            continue
        (unchanged if got == expected else changed).append(rel)
    return {"files_checked": len([k for k in baseline_hashes if not k.startswith("__missing_dir__:")]),
            "unchanged_count": len(unchanged), "changed": changed, "missing": missing,
            "not_hashed_or_errored": errored,
            "historical_artifacts_untouched": not changed and not missing,
            "unchanged_sample": unchanged[:5]}


STOP_TOKEN = re.compile(r"\bSTOP\b")


def stop_owner_candidates(project_root: Path = PROJECT):
    """Enumerate every STOP convention found, without deleting or overriding any of them."""
    found = []
    for rel in ["STOP", "extensions/STOP", "extensions/manipulation_lab/STOP"]:
        p = project_root / rel
        found.append({"path": rel, "present": p.exists()})
    archived = sorted(p.name for p in project_root.glob("STOP.archived_*"))
    drivers = {}
    for pattern in ("extensions/manipulation_lab/scripts/*.py", "scripts/*.py"):
        for p in _expand(project_root, pattern):
            text = p.read_text(encoding="utf-8-sig", errors="replace")
            if STOP_TOKEN.search(text) or "stop_path" in text:
                rel = p.relative_to(project_root).as_posix()
                base = None
                for line in text.splitlines():
                    if "STOP =" in line or "stop_path" in line:
                        base = line.strip()
                        break
                drivers[rel] = {"defines_stop": base,
                                 "resolves_to_project_root": "PROJECT" in (base or "")
                                 or 'parents[2]' in (base or "")}
    return {"locations": found, "archived": archived, "driver_stop_definitions": drivers,
        "authoritative": "project root STOP; the low-level runtime checks it, the extension drivers historically used LAB.parent"}


def lock_semantics_probe(*, project_root: Path = PROJECT, tmp_root: Path | None = None):
    """Two simultaneous parents, dead-owner detection and foreign-lock refusal, on temp dirs."""
    import sys

    tmp_root = Path(tmp_root or tempfile.mkdtemp(prefix="audit-lock-"))
    sys.path.insert(0, str(project_root / "research" / "audit_20261001"))
    results = {"single_writer_under_concurrency": None, "foreign_owner_refused": None,
               "dead_owner_archivable": None, "error": None}
    try:
        import atomiclock
        winners = []
        for i in range(2):
            got = atomiclock.acquire(tmp_root / "campaign.lock", owner=f"parent{i}", pid=1000 + i)
            winners.append(got)
        results["single_writer_under_concurrency"] = sum(1 for w in winners if w) == 1
        results["foreign_owner_refused"] = not atomiclock.acquire(
            tmp_root / "campaign.lock", owner="stranger", pid=9999)
        os.remove(tmp_root / "campaign.lock")
        (tmp_root / "campaign.lock").write_text(json.dumps(
            {"owner": "dead", "pid": 424242, "created": 0}), encoding="utf-8")
        results["dead_owner_archivable"] = atomiclock.acquire(
            tmp_root / "campaign.lock", owner="recovered", pid=os.getpid(),
            allow_dead_owner=True, live_pid_check=lambda pid: False)
    except Exception as exc:  # noqa: BLE001
        results["error"] = f"{type(exc).__name__}: {exc}"
    return results


def main() -> int:
    out = PROJECT / "reports" / "research_audit_20261001" / "rev_001"
    out.mkdir(parents=True, exist_ok=True)
    closure = compute_closure()
    _write(out / "SOURCE_CLOSURE.json", closure)
    _write(out / "STOP_LOCK_AUDIT.json", {"stop": stop_owner_candidates(),
                                          "lock_probe": lock_semantics_probe()})
    print(json.dumps({"closure_files": closure["file_count"],
                      "closure_sha256": closure["closure_sha256"][:16],
                      "scripts_py_covered": closure["coverage_notes"]["python_drivers_under_scripts"],
                      "helpers_covered": closure["coverage_notes"]["cross_directory_helpers"]},
                     ensure_ascii=False))
    return 0


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)


if __name__ == "__main__":
    raise SystemExit(main())
