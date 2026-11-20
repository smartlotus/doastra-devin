"""A00/A01: workspace snapshot, runtime observation, write scope, source inventory.

CPU-only. Reads the repository and the machine; never executes a project entry point.
"""
from __future__ import annotations

import ast
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "reports" / "research_audit_20261001" / "rev_001"
PROD_PYTHON = Path(
    r"C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe"
)

CODE_SUFFIXES = {".py", ".ps1", ".bat", ".js", ".ts", ".json", ".yaml", ".yml", ".toml"}
DOC_SUFFIXES = {".md", ".txt"}

# First-party source trees: code the project itself authors and executes.
SOURCE_ROOTS = [
    "src",
    "scripts",
    "research",
    "tests",
    "tools",
    "configs",
    "operations",
    "extensions/manipulation_lab/src",
    "extensions/manipulation_lab/scripts",
    "extensions/manipulation_lab/tests",
    "extensions/manipulation_lab/configs",
]
# Generated evidence / data / archives: enumerated and hashed, never semantically reviewed.
GENERATED_ROOTS = ["runs", "data", ".runtime", "extensions/manipulation_lab/runs"]
# Historical decision records and plan documents: enumerated, partially read.
EVIDENCE_ROOTS = [
    "plans",
    "docs",
    "reports",
    "papers",
    "learning",
    "extensions/manipulation_lab/reports",
]
SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
    ".idea",
    ".vscode",
}
# Paths whose bytes must never be rewritten by this work package.
PROTECTED_GLOBS = [
    "runs/**",
    "data/**",
    "extensions/manipulation_lab/runs/**",
    "extensions/manipulation_lab/reports/rc1_collection_freeze/**",
    "extensions/manipulation_lab/reports/rc1_pilot_decision_20260930/**",
    "extensions/manipulation_lab/reports/c01_support_freeze_20260930/**",
    "reports/l1_model_master_20260929/**",
    "reports/n9_spatial_response_5703c375964a/**",
]


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd, timeout=60):
    try:
        p = subprocess.run(
            cmd,
            cwd=str(PROJECT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except Exception as exc:  # noqa: BLE001 - honest capture, never a silent skip
        return None, "", f"{type(exc).__name__}: {exc}"


def git(*args):
    return run(["git", *args])


def git_lines(*args):
    rc, out, err = git(*args)
    if rc != 0:
        return None, err
    return [line for line in out.splitlines() if line.strip()], None


def _py_record(path: Path, rel: str):
    rec = {
        "path": rel,
        "kind": "source",
        "ext": path.suffix.lower(),
        "bytes": path.stat().st_size,
        "sha256": file_hash(path),
        "git_tracked": None,
        "parse_status": "ok",
        "error": None,
        "doc": None,
        "imports": [],
        "top_level": [],
        "entrypoint": False,
        "cli_args": False,
        "side_effects": [],
    }
    if path.suffix.lower() != ".py":
        rec["parse_status"] = "not_parsed_structural_only"
        return rec
    try:
        text = path.read_text(encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        rec["parse_status"] = "unreadable"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        return rec
    rec["lines"] = text.count("\n") + 1
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        rec["parse_status"] = "syntax_error"
        rec["error"] = f"{exc.msg} at line {exc.lineno}"
        return rec
    rec["doc"] = ast.get_docstring(tree)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            rec["top_level"].append(f"def {node.name}")
        elif isinstance(node, ast.ClassDef):
            rec["top_level"].append(f"class {node.name}")
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    rec["top_level"].append(f"{node.name}.{sub.name}")
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name):
                rec["top_level"].append(f"{t.id} =")
    for imp in ast.walk(tree):
        if isinstance(imp, ast.Import):
            rec["imports"].extend(a.name for a in imp.names)
        elif isinstance(imp, ast.ImportFrom) and imp.module:
            rec["imports"].append(imp.module)
    rec["imports"] = sorted(set(rec["imports"]))
    whole = ast.unparse(tree)
    rec["entrypoint"] = "__main__" in whole
    rec["cli_args"] = "argparse" in whole or "sys.argv" in whole
    for marker, label in (
        ("subprocess", "subprocess"),
        ("Popen", "subprocess"),
        ("torch.cuda", "cuda"),
        ("cuda", "cuda_token"),
        ("mujoco", "simulator"),
        ("launch", "launch_word"),
        ("STOP", "stop_marker"),
        ("mkdir", "fs_write"),
        ("open(", "fs_open"),
        ("requests", "network"),
        ("http", "network_token"),
    ):
        if marker in whole:
            rec["side_effects"].append(label)
    return rec


def iter_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        dirnames[:] = [d for d in sorted(dirnames) if d not in SKIP_DIRS]
        for name in sorted(filenames):
            yield Path(dirpath) / name


def classify(rel: str) -> str:
    for glob_root in GENERATED_ROOTS:
        if rel == glob_root or rel.startswith(glob_root + "/"):
            return "generated"
    for ev in EVIDENCE_ROOTS:
        if rel == ev or rel.startswith(ev + "/"):
            return "evidence"
    for sr in SOURCE_ROOTS:
        if rel == sr or rel.startswith(sr + "/"):
            return "source"
    if rel.startswith("extensions/"):
        return "extension_other"
    return "root_other"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rc, head, _ = git("rev-parse", "HEAD")
    rc, branch, _ = git("rev-parse", "--abbrev-ref", "HEAD")
    rc, logline, _ = git("log", "-1", "--format=%H|%aI|%s")
    tracked_files, err_t = git_lines("ls-files")
    tracked = set(tracked_files or [])
    untracked, err_u = git_lines("ls-files", "--others", "--exclude-standard")
    deleted, err_d = git_lines("diff", "--diff-filter=D", "--name-only", "HEAD")
    modified, err_m = git_lines("diff", "--name-only")
    staged, err_s = git_lines("diff", "--name-only", "--cached")
    porcelain, err_p = git_lines("status", "--porcelain=v1")

    inventory = []
    seen = set()
    for dirpath, dirnames, filenames in os.walk(PROJECT, topdown=True):
        d = Path(dirpath)
        rel_dir = d.relative_to(PROJECT).as_posix()
        if rel_dir == ".":
            rel_dir = ""
        dirnames[:] = [x for x in sorted(dirnames) if x not in SKIP_DIRS]
        for name in sorted(filenames):
            f = d / name
            rel = (Path(rel_dir) / name).as_posix() if rel_dir else name
            if rel in seen:
                continue
            seen.add(rel)
            kind = classify(rel)
            ext = f.suffix.lower()
            try:
                size = f.stat().st_size
            except OSError as exc:
                inventory.append(
                    {
                        "path": rel,
                        "kind": kind,
                        "ext": ext,
                        "bytes": None,
                        "sha256": None,
                        "parse_status": "stat_error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            entry = {
                "path": rel,
                "kind": kind,
                "ext": ext,
                "bytes": size,
                "git_tracked": rel in tracked,
                "sha256": None,
                "parse_status": "not_parsed_structural_only",
                "error": None,
            }
            # Hash and parse only first-party source, config and plan documents.
            if kind == "source" or (kind == "evidence" and ext in CODE_SUFFIXES | DOC_SUFFIXES):
                if ext in CODE_SUFFIXES or ext in DOC_SUFFIXES:
                    cap = 8 * 1024 * 1024 if kind == "source" else 2 * 1024 * 1024
                    if size > cap:
                        entry["parse_status"] = "skipped_too_large"
                    else:
                        try:
                            entry["sha256"] = file_hash(f)
                        except Exception as exc:  # noqa: BLE001
                            entry["parse_status"] = "hash_error"
                            entry["error"] = f"{type(exc).__name__}: {exc}"
                    if ext == ".py" and kind == "source" and size <= 2 * 1024 * 1024:
                        rec = _py_record(f, rel)
                        rec["git_tracked"] = rel in tracked
                        rec["sha256"] = entry["sha256"]
                        entry = rec
            inventory.append(entry)

    with open(OUT / "FILE_INVENTORY.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for row in inventory:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")

    counts = {}
    for row in inventory:
        k = (row["kind"], row["ext"])
        counts[k] = counts.get(k, 0) + 1
    source_files = [r for r in inventory if r["kind"] == "source"]
    code_files = [r for r in source_files if r["ext"] in CODE_SUFFIXES]
    py_files = [r for r in code_files if r["ext"] == ".py"]
    bad_parse = [
        {"path": r["path"], "status": r["parse_status"], "error": r["error"]}
        for r in source_files
        if r.get("parse_status") not in (None, "ok", "not_parsed_structural_only")
    ]

    # Bounded protected baseline: every decision/receipt file in the frozen report
    # trees, every RC1 eval manifest/progress, plus tree-level fingerprints for the
    # multi-gigabyte runs/ and data/ trees (hashing all bytes is not feasible here).
    protected = {}
    protected_dirs = [
        "extensions/manipulation_lab/reports/rc1_collection_freeze",
        "extensions/manipulation_lab/reports/rc1_pilot_decision_20260930",
        "extensions/manipulation_lab/reports/c01_support_freeze_20260930",
        "reports/l1_model_master_20260929",
        "reports/n9_spatial_response_5703c375964a",
    ]
    for rel_dir in protected_dirs:
        d = PROJECT / rel_dir
        if not d.is_dir():
            protected[f"__missing_dir__:{rel_dir}"] = "ABSENT"
            continue
        for f in sorted(iter_files(d)):
            rel = f.relative_to(PROJECT).as_posix()
            if f.stat().st_size > 64 * 1024 * 1024:
                protected[rel] = "SKIPPED_TOO_LARGE"
                continue
            try:
                protected[rel] = file_hash(f)
            except Exception as exc:  # noqa: BLE001
                protected[rel] = f"ERROR {type(exc).__name__}: {exc}"

    rc1_receipt_files = []
    eval_root = PROJECT / "extensions/manipulation_lab/runs/evaluation"
    if eval_root.is_dir():
        for run_dir in sorted(eval_root.iterdir()):
            if not run_dir.is_dir() or "rc1" not in run_dir.name:
                continue
            for name in ("manifest.json", "progress.json", "receipt.json", "state.json"):
                f = run_dir / name
                if f.is_file():
                    rc1_receipt_files.append(f)
                    try:
                        protected[f.relative_to(PROJECT).as_posix()] = file_hash(f)
                    except Exception as exc:  # noqa: BLE001
                        protected[f.relative_to(PROJECT).as_posix()] = (
                            f"ERROR {type(exc).__name__}: {exc}"
                        )

    tree_fingerprints = {}
    for rel_dir in GENERATED_ROOTS + ["extensions/manipulation_lab/runs"]:
        d = PROJECT / rel_dir
        if not d.is_dir():
            continue
        n = 0
        total = 0
        newest = 0.0
        for f in iter_files(d):
            n += 1
            try:
                st = f.stat()
                total += st.st_size
                newest = max(newest, st.st_mtime)
            except OSError:
                continue
        tree_fingerprints[rel_dir] = {
            "files": n,
            "total_bytes": total,
            "newest_mtime_utc": (
                dt.datetime.fromtimestamp(newest, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                if newest
                else None
            ),
        }
    snapshot_protected_note = {
        "method": "sha256 per file for decision/receipt trees and RC1 eval manifests; tree counts+bytes+mtime for runs/data",
        "rc1_eval_receipt_files_hashed": len(rc1_receipt_files),
        "tree_fingerprints": tree_fingerprints,
    }

    snapshot = {
        "schema": "baseline-snapshot-v1",
        "captured_utc": now_utc(),
        "task": "A00 workspace snapshot and run protection",
        "root": str(PROJECT),
        "branch": branch,
        "head": head,
        "head_commit": logline,
        "local_time": dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "local_tz_offset_minutes": int(dt.datetime.now().astimezone().utcoffset().total_seconds() // 60),
        "utc_offset_seconds": dt.datetime.now(dt.timezone.utc).astimezone().utcoffset().total_seconds(),
        "git": {
            "tracked_count": len(tracked),
            "untracked_count": len(untracked or []),
            "deleted_tracked": deleted or [],
            "modified_unstaged_count": len(modified or []),
            "staged_count": len(staged or []),
            "porcelain_lines": len(porcelain or []),
            "porcelain": porcelain or [],
            "git_errors": [e for e in (err_t, err_u, err_d, err_m, err_s, err_p) if e],
            "note": "recorded as found; this work package does not reset, clean, restore or commit",
        },
        "untracked_sample": (untracked or [])[:40],
        "untracked_total_bytes_estimate": None,
        "target_files_original_sha256": {},
        "protected_hashes": protected,
        "protected_baseline_method": snapshot_protected_note,
        "protected_glob": PROTECTED_GLOBS,
        "planned_write_roots": [
            "plans/20261001_evidence_repair_and_research/",
            "reports/research_audit_20261001/rev_001/",
            "research/audit_20261001/",
            "tests/audit_20261001/",
            "scripts/research_audit_cpu_20261001.ps1",
        ],
        "planned_code_patches": [
            "extensions/manipulation_lab/scripts/run_rc1_spatial_eval_20260930.py",
            "extensions/manipulation_lab/src/manipulation_lab/rc1_pilot.py",
        ],
        "dirty_user_changes_preserved": True,
    }
    for rel in snapshot["planned_code_patches"]:
        f = PROJECT / rel
        snapshot["target_files_original_sha256"][rel] = (
            file_hash(f) if f.is_file() else "ABSENT"
        )

    cpu_info = platform.processor() or platform.uname().processor
    mem_total = None
    mem_avail = None
    try:
        import ctypes.wintypes as wt

        class STATEX(ctypes.Structure):  # type: ignore[misc]
            _fields_ = [
                ("dwLength", wt.DWORD),
                ("dwMemoryLoad", wt.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        s = STATEX()
        s.dwLength = ctypes.sizeof(STATEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        mem_total = s.ullTotalPhys
        mem_avail = s.ullAvailPhys
    except Exception as exc:  # noqa: BLE001
        mem_total = f"ERROR {type(exc).__name__}: {exc}"

    rc, gpu_out, gpu_err = run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader",
        ]
    )
    usage = shutil_disk()
    rc2, proc_out, proc_err = run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Process -Filter \"Name like '%python%'\" | "
            "Select-Object ProcessId,ParentProcessId,CreationDate,CommandLine | ConvertTo-Json -Depth 3",
        ],
        timeout=120,
    )
    procs = []
    try:
        parsed = json.loads(proc_out) if proc_out else []
        if isinstance(parsed, dict):
            parsed = [parsed]
        for p in parsed:
            cmd = p.get("CommandLine") or ""
            procs.append(
                {
                    "pid": p.get("ProcessId"),
                    "parent_pid": p.get("ParentProcessId"),
                    "created": p.get("CreationDate"),
                    "command_line": cmd[:400],
                    "touches_this_project": (
                        "doastraforgpt" in cmd or "manipulation_lab" in cmd
                    ),
                    "looks_like_experiment": bool(
                        [
                            w
                            for w in cmd.replace('"', " ").split()
                            if w.endswith(".py")
                            and "agentctl" not in w
                            and w.startswith(("C", "c", "/"))
                        ]
                    ),
                }
            )
    except Exception as exc:  # noqa: BLE001
        procs = [{"parse_error": f"{type(exc).__name__}: {exc}", "raw": proc_out[:500]}]

    stop_paths = []
    for rel in ["STOP", "extensions/STOP", "extensions/manipulation_lab/STOP"]:
        f = PROJECT / rel
        if f.exists():
            stop_paths.append({"path": rel, "is_file": f.is_file()})
    archived = sorted(p.name for p in PROJECT.glob("STOP.archived_*"))

    runtime = {
        "schema": "runtime-observation-v1",
        "observed_utc": now_utc(),
        "measurement_provenance": "live measurement taken by this package",
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": cpu_info,
            "cpu_count": os.cpu_count(),
            "ram_total_bytes": mem_total,
            "ram_available_bytes": mem_avail,
        },
        "disk": usage,
        "gpu": {
            "nvidia_smi_returncode": rc,
            "nvidia_smi_stdout": gpu_out or None,
            "nvidia_smi_stderr": gpu_err or None,
            "gpu_free_now_claim": (
                "0 MiB used / 0 % util observed at this instant only"
                if rc == 0 and ", 0 MiB," in (gpu_out or "")
                else "not established"
            ),
        },
        "python_processes": procs,
        "process_scan_returncode": rc2,
        "process_scan_stderr": proc_err or None,
        "active_doastra_experiment_processes": [
            p for p in procs if p.get("touches_this_project") or p.get("looks_like_experiment")
        ],
        "stop_markers_live": stop_paths,
        "stop_markers_archived": archived,
        "run_locks_found": [
            p.relative_to(PROJECT).as_posix()
            for root in ("runs", "extensions/manipulation_lab/runs")
            for p in (PROJECT / root).rglob("*.lock")
            if p.is_file()
        ]
        if (PROJECT / "runs").is_dir()
        else [],
        "production_interpreter": {
            "path": str(PROD_PYTHON),
            "exists": PROD_PYTHON.is_file(),
            "readonly_dependency": True,
            "modification_performed": False,
        },
        "note_document_gpu": "docs/HANDOFF_ENVIRONMENT.md records RTX 5060 Laptop 8 GB on 2026-09-28; that is a historical record, superseded for 'now' only by the live nvidia-smi field above.",
    }

    scope = {
        "schema": "write-scope-v1",
        "generated_utc": now_utc(),
        "allowed_write_roots": snapshot["planned_write_roots"]
        + [
            "extensions/manipulation_lab/scripts/run_rc1_spatial_eval_20260930.py (minimal patch)",
            "extensions/manipulation_lab/src/manipulation_lab/rc1_pilot.py (minimal patch)",
            "plans/LATEST.md and plans/PLAN_REGISTRY.md index entries (append/replace current pointer only)",
        ],
        "read_only_roots": [
            "C:/Users/28389/Desktop/lerobot (external runtime)",
            "C:/Users/28389/Desktop/doastra (forbidden)",
        ],
        "forbidden_actions": [
            "git reset --hard",
            "git clean",
            "git push",
            "restore deleted Pause_RC1_Pilot.bat",
            "delete STOP or foreign locks",
            "GPU training",
            "rendering",
            "expert collection",
            "closed-loop evaluation",
            "robot hardware",
            "network model download",
            "editing historical run/checkpoint/source.zip/decision/hash",
        ],
        "identity_constraint": (
            "storage.identity() hashes every extensions/manipulation_lab/src/**/*.py and "
            "scripts/*.ps1 plus assets recursively. Adding or editing any file in those trees "
            "changes the computed identity, so new modules are kept outside them and the two "
            "permitted patches are recorded against their original SHA256."
        ),
    }

    _write(
        OUT / "BASELINE_SNAPSHOT.json",
        {
            **snapshot,
            "inventory_totals": {
                "files_seen": len(inventory),
                "by_kind_ext": {f"{k[0]}|{k[1]}": v for k, v in sorted(counts.items())},
                "first_party_source_files": len(source_files),
                "first_party_code_files": len(code_files),
                "first_party_python_files": len(py_files),
                "parse_failures": bad_parse,
            },
        },
        protect_baseline=True,
    )
    _write(OUT / "RUNTIME_OBSERVATION.json", runtime)
    _write(OUT / "WRITE_SCOPE.json", scope)
    print(json.dumps({
        "files_seen": len(inventory),
        "source_files": len(source_files),
        "code_files": len(code_files),
        "python_files": len(py_files),
        "parse_failures": len(bad_parse),
        "protected_hashed": len(protected),
        "gpu": (gpu_out or "")[:80],
        "disk_free_bytes": (usage or {}).get("C", {}).get("free"),
        "active_experiment_procs": len(runtime["active_doastra_experiment_processes"]),
    }, ensure_ascii=False))
    return 0


def shutil_disk():
    out = {}
    if os.name == "nt":
        import ctypes

        for letter in "CDEF":
            root = f"{letter}:\\"
            free = ctypes.c_ulonglong(0)
            total = ctypes.c_ulonglong(0)
            avail = ctypes.c_ulonglong(0)
            ok = ctypes.windll.kernel32.GetDiskFreeSpaceExW(
                root, ctypes.byref(avail), ctypes.byref(total), ctypes.byref(free)
            )
            if ok:
                out[letter] = {
                    "free": avail.value,
                    "total_bytes": total.value,
                    "free_including_reserved": free.value,
                }
        return out
    for letter in "CDEF":
        try:
            u = os.statvfs(f"{letter}:\\")
            out[letter] = {"free": u.f_bavail * u.f_frsize, "total": u.f_blocks * u.f_frsize}
        except Exception:
            continue
    return out


def _write(path: Path, value, *, protect_baseline=False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if protect_baseline and path.is_file():
        # The A00 baseline is captured before any patch. Refreshing it must not overwrite the
        # original-byte evidence, so a second run lands beside it instead.
        path = path.with_name(path.stem + ".refresh" + path.suffix)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(tmp, path)
    return path


if __name__ == "__main__":
    raise SystemExit(main())
