"""G01 worktree and running-state snapshot (step 1 of the G01 sequence).

Records the exact identity this round of work started from: git branch/HEAD,
staged and unstaged change sizes, untracked package locations, the running-
process scan (project workers vs. host tooling), disk headroom, SHA256 of the
key scientific verdicts, the plan-package manifest verification, and hashes of
every artifact this round produced. Read-only: nothing here mutates the tree
and no gate, lock, or run state is touched.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REV_002 = ROOT / "reports/deployment_direction_20261002/rev_002"

KEY_EVIDENCE = (
    "reports/l1_s1_s2_s3_chain_20261001/CHAIN_FINAL.json",
    "reports/deployment_direction_20261002/rev_001/RC0_GATE_AUDIT.json",
    "reports/deployment_direction_20261002/rev_001/DECISION_ADDENDUM.json",
    "reports/deployment_direction_20261002/rev_001/MODEL_CATALOG.json",
    "runs/l1_rc0_replication_v2_ef603edb6933/FREEZE.json",
    "runs/l1_rc0_replication_v2_ef603edb6933/CAMPAIGN_CONFIG.json",
    "runs/l1_rc0_replication_v2_ef603edb6933/ANALYSIS.json",
)

PLAN_PACKAGE = ROOT / "plans/20261002_goal_reset"
WEBHELP_PLAN = ROOT / "webhelp/deep-research-report (1).md"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True,
                          text=True, encoding="utf-8", errors="replace").stdout


def git_snapshot():
    status = git("status", "--short", "--branch")
    branch_line = next((l for l in status.splitlines() if l.startswith("##")), "")
    lines = [l for l in status.splitlines() if not l.startswith("##")]
    staged = [l for l in lines if l and l[0] not in (" ", "?", "U") and l[1] in ("M", "D", "A", " ", "U")]
    unstaged = [l for l in lines if l and l[0] in ("M", "D", " ", "U") and l[1] not in (" ",)]
    untracked = [l for l in lines if l.startswith("??")]
    def short(*args):
        return (git(*args) or "").strip()
    return {
        "branch_line": branch_line.strip(),
        "head": git("rev-parse", "HEAD").strip(),
        "staged_files": len(staged),
        "unstaged_files": len(unstaged),
        "untracked_files": len(untracked),
        "untracked_packages": sorted({l[3:].split("/")[0] for l in untracked}),
        "staged_shortstat": short("diff", "--cached", "--shortstat"),
        "unstaged_shortstat": short("diff", "--shortstat"),
        "note": "recorded, never reset: the working tree carries earlier agents' "
                "unstaged/staged work and stays untouched (plan boundary)",
    }


def process_scan():
    script = (
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe' or "
        "Name='pythonw.exe'\" | ForEach-Object { \"{0}|{1}\" -f "
        "$_.ProcessId, $_.CommandLine }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                             capture_output=True, text=True, timeout=60,
                             encoding="utf-8", errors="replace").stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    processes = []
    for line in out.splitlines():
        if "|" in line:
            pid, _, cmdline = line.partition("|")
            processes.append({"pid": int(pid), "cmdline": cmdline[:300]})
    project_workers = [p for p in processes
                       if "doastraforgpt" in p["cmdline"]
                       and "deployment_efficiency" not in p["cmdline"]]
    return {"python_processes": processes,
            "project_workers_detected": bool(project_workers),
            "note": "host tooling processes (e.g. agentctl MCP) are not project "
                    "workers; deployment_efficiency one-shots are this round"}


def disk_free_gib():
    usage = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-PSDrive C).Free"], capture_output=True, text=True)
    try:
        return round(int(usage.stdout.strip()) / 2 ** 30, 1)
    except ValueError:
        return None


def verify_plan_package():
    manifest_path = PLAN_PACKAGE / "PACKAGE_MANIFEST.json"
    if not manifest_path.is_file():
        return {"verified": False, "reason": "manifest missing"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    results = {}
    for item in manifest.get("files", []):
        path = PLAN_PACKAGE / item["name"]
        ok = path.is_file() and path.stat().st_size == item["bytes"] \
            and sha256_file(path) == item["sha256"]
        results[item["name"]] = ok
    return {"verified": all(results.values()), "files": results}


def build(output_path=REV_002 / "WORKTREE_SNAPSHOT.json"):
    snapshot = {
        "schema": "g01-worktree-snapshot-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": git_snapshot(),
        "running_state": process_scan(),
        "disk_free_gib": disk_free_gib(),
        "key_evidence_sha256": {p: sha256_file(ROOT / p) for p in KEY_EVIDENCE
                                if (ROOT / p).is_file()},
        "plan_package": verify_plan_package(),
        "plan_documents": {
            "webhelp_report": {
                "path": "webhelp/deep-research-report (1).md",
                "sha256": sha256_file(WEBHELP_PLAN) if WEBHELP_PLAN.is_file() else None,
                "role": "user-provided operative plan (deep research report)",
            },
            "deep_research_bundle": {
                "00_START.md/01_LONG_TERM_PLAN.md/02_AGENT_PLAN.md/03_EVIDENCE_AUDIT.md":
                    "NOT PRESENT on this machine (sandbox links in the report "
                    "point outside the workspace); the report body itself and "
                    "plans/20261002_goal_reset/ are the operative documents",
            },
        },
        "artifacts": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
                      for p in sorted(REV_002.iterdir())
                      if p.is_file() and p.name != Path(output_path).name}
        if REV_002.is_dir() else {},
    }
    Path(output_path).write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return snapshot


if __name__ == "__main__":
    snap = build()
    print(json.dumps({"git": snap["git"]["branch_line"],
                      "head": snap["git"]["head"],
                      "project_workers": snap["running_state"]["project_workers_detected"],
                      "plan_package_verified": snap["plan_package"]["verified"],
                      "artifacts_recorded": len(snap["artifacts"]),
                      "disk_free_gib": snap["disk_free_gib"]}, indent=2))
