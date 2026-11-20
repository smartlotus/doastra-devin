"""A08/A09: run the CPU acceptance suite, then emit the test, integrity and readiness reports.

Frameworks are discovered separately: a unittest result never stands in for pytest, and anything
not executed is written as NOT_RUN or BLOCKED with its reason.
"""
from __future__ import annotations

import io
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
EVIDENCE = PROJECT / "reports" / "research_audit_20261001" / "rev_001"
TEST_DIR = PROJECT / "tests" / "audit_20261001"
PROD_PYTHON = Path(r"C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe")

sys.path.insert(0, str(PROJECT / "research" / "audit_20261001"))
import integrity  # noqa: E402


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_unittest():
    loader = unittest.TestLoader()
    suite = loader.discover(str(TEST_DIR), pattern="test_*.py", top_level_dir=str(TEST_DIR))
    collected = []
    stack = [suite]
    while stack:
        node = stack.pop()
        if isinstance(node, unittest.TestSuite):
            stack.extend(list(node))
        else:
            collected.append(node.id())
    stream = io.StringIO()
    runner = unittest.TextTestRunner(stream=stream, verbosity=2)
    started = time.time()
    result = runner.run(suite)
    failures = getattr(result, "failures", [])
    errors = getattr(result, "errors", [])
    skipped = getattr(result, "skipped", [])
    passed = getattr(result, "passes", None)
    tests = []
    if passed is None:
        accounted = {t.id() for group in (failures, errors, skipped) for t, _ in group}
        passed_ids = [t for t in collected if t not in accounted]
        for test_id in passed_ids:
            tests.append({"test": test_id, "status": "PASS"})
        passed = passed_ids
    else:
        for entry in passed:
            tests.append({"test": entry.id(), "status": "PASS"})
    for entry, tb in failures:
        tests.append({"test": entry.id(), "status": "FAIL",
                      "actual": _first_line(tb), "reproduction": _repro(entry.id())})
    for entry, tb in errors:
        tests.append({"test": entry.id(), "status": "ERROR",
                      "actual": _first_line(tb), "reproduction": _repro(entry.id())})
    for entry, reason in skipped:
        tests.append({"test": entry.id(), "status": "SKIPPED", "reason": reason})
    reported = {t["test"] for t in tests}
    for test_id in collected:
        if test_id not in reported:
            tests.append({"test": test_id, "status": "NOT_RUN",
                          "reason": "collected but not reported by the runner"})
    return {"framework": "unittest", "collected": len(collected),
            "passed": len([t for t in tests if t["status"] == "PASS"]),
            "failed": len(failures), "errors": len(errors), "skipped": len(skipped),
            "duration_seconds": round(time.time() - started, 2),
            "tests": sorted(tests, key=lambda t: t["test"]),
            "log": stream.getvalue()}


def _flatten(node):
    if isinstance(node, unittest.TestSuite):
        out = []
        for child in node:
            out.extend(_flatten(child))
        return out
    return [node] if node is not None else []


def _first_line(text):
    lines = [l for l in (text or "").strip().splitlines() if l.strip()]
    return lines[-1][:400] if lines else None


def _repro(test_id):
    module = test_id.split(".")[0]
    return (f'"{PROD_PYTHON}" -B -m unittest tests.audit_20261001.{test_id} '
            f'(run from {PROJECT}; CPU fixture only)')


def discover_pytest():
    try:
        proc = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q",
                               str(TEST_DIR)], cwd=str(PROJECT), capture_output=True,
                              text=True, timeout=180)
    except FileNotFoundError as exc:
        return {"framework": "pytest", "status": "BLOCKED", "reason": f"{type(exc).__name__}: {exc}"}
    except subprocess.TimeoutExpired:
        return {"framework": "pytest", "status": "BLOCKED", "reason": "collection timed out"}
    if proc.returncode != 0:
        return {"framework": "pytest", "status": "NOT_RUN",
                "reason": f"pytest is unavailable or refused collection (rc={proc.returncode})",
                "stderr_tail": (proc.stderr or "")[-400:]}
    lines = [l for l in (proc.stdout or "").splitlines() if "::" in l]
    return {"framework": "pytest", "status": "COLLECTED_ONLY", "collected": len(lines),
            "note": "collection only; these are the same test bodies as the unittest run, not an independent suite"}


def root_suite_status():
    """The project's own `scripts/run.ps1 test` entry was not executed in this package."""
    return {"framework": "project unittest discover -s tests", "status": "NOT_RUN",
            "reason": ("the root suite imports training and simulator modules and is not a CPU-only "
                       "fixture entry; running it here would not be an offline check and could "
                       "touch GPU/mujoco dependencies"),
            "command_if_authorized": f'powershell -File scripts/run.ps1 test'}


def preliminary_environment():
    return {
        "python": sys.version.split()[0], "executable": sys.executable,
        "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "forced_device": "cpu", "network_used": False,
        "network_sandbox_note": "no download was attempted; scripts/run.ps1 sets the HF offline flags",
        "gpu_work_performed": False,
        "numpy": _version("numpy"), "torch": _version("torch"),
    }


def protected_diff():
    snapshot = json.loads((EVIDENCE / "BASELINE_SNAPSHOT.json").read_text(encoding="utf-8"))
    result = integrity.protected_diff(snapshot["protected_hashes"])
    result["schema"] = "protected-diff-v1"
    result["baseline_captured_utc"] = snapshot["captured_utc"]
    result["recomputed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    patch_report = []
    for rel in snapshot["planned_code_patches"]:
        p = PROJECT / rel
        before = snapshot["target_files_original_sha256"].get(rel)
        after = sha256(p) if p.is_file() else "ABSENT"
        patch_report.append({"path": rel, "sha256_before": before, "sha256_after": after,
                             "changed": before != after,
                             "identity_impact": ("lab source closure changes: a future run of this "
                                                 "code computes a new identity; no historical run "
                                                 "bytes were touched") if before != after else None})
    result["code_patches"] = patch_report
    result["git_deletions_preserved"] = snapshot["git"]["deleted_tracked"]
    result["protection_statement"] = (
        "historical runs, checkpoints, source archives, decisions and recorded hashes were opened "
        "read-only; nothing in the protected set was rewritten, restored or deleted")
    return result


def resource_estimate():
    import shutil as _sh

    total, used, free = _sh.disk_usage(str(PROJECT))
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
                          "--format=csv,noheader"], capture_output=True, text=True)
    payload_free = 0
    for p in PROJECT.rglob("*"):
        pass
    return {
        "schema": "resource-estimate-v1",
        "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_count": os.cpu_count(), "platform": platform.platform(),
        "disk": {"free_bytes": free, "total_bytes": total, "used_bytes": used},
        "gpu": {"nvidia_smi": (gpu.stdout or "").strip() or None,
                "returncode": gpu.returncode,
                "reading": "instantaneous value at measurement time, not a reservation"},
        "production_interpreter": {"path": str(PROD_PYTHON), "exists": PROD_PYTHON.is_file()},
        "torch_probe": _torch_probe(),
        "artifacts_this_package_bytes": {
            p.name: p.stat().st_size for p in sorted(EVIDENCE.iterdir()) if p.is_file()},
        "note": ("no training, rendering, expert collection or closed-loop evaluation was run, so no "
                 "wall-clock cost for a future protocol is asserted here; B/C/M estimates stay "
                 "explicit proposals in the readiness report"),
    }


def _torch_probe():
    code = ("import torch,os;os.environ['CUDA_VISIBLE_DEVICES']='';"
            "print(json.dumps({'torch':torch.__version__,'cuda_build':torch.version.cuda,"
            "'device_count':torch.cuda.device_count()}))" if False else
            "import torch,json,os;os.environ['CUDA_VISIBLE_DEVICES']='';"
            "print(json.dumps({'torch':torch.__version__,'cuda_build':torch.version.cuda}))")
    try:
        proc = subprocess.run([str(PROD_PYTHON), "-B", "-c", code], capture_output=True,
                              text=True, timeout=180)
        if proc.returncode == 0:
            return json.loads(proc.stdout.strip().splitlines()[-1])
        return {"error": (proc.stderr or "")[-300:]}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def plan_status_matrix():
    """Structural extraction from the plan tree; the semantic reading lives in CODE_REVIEW_NOTES.md."""
    rows = []
    patterns = ["plans/**/*.md", "plans/**/*.json", "extensions/manipulation_lab/reports/**/*.md",
                "reports/**/DECISION.json", "reports/**/*DECISION*.json"]
    seen = set()
    for pattern in patterns:
        for p in PROJECT.glob(pattern):
            rel = p.relative_to(PROJECT).as_posix()
            if rel in seen or not p.is_file():
                continue
            seen.add(rel)
            entry = {"path": rel, "kind": "plan" if rel.startswith("plans/") else "decision_or_report",
                     "bytes": p.stat().st_size, "git_tracked": None,
                     "version_marker": None, "status_markers": [], "supersedes_mentions": 0}
            try:
                text = p.read_text(encoding="utf-8-sig", errors="replace")
            except Exception as exc:  # noqa: BLE001
                entry["read_error"] = f"{type(exc).__name__}: {exc}"
                rows.append(entry)
                continue
            head = "\n".join(text.splitlines()[:40])
            ver = re.search(r"(?:版本|version)[:：]\s*([A-Za-z0-9._\-]+)", head)
            entry["version_marker"] = ver.group(1) if ver else None
            for marker in ("CLOSED", "CLOSE_", "READY_FOR_AUTHORIZATION", "SUPERSEDED",
                           "DRAFT", "FROZEN", "COMPLETE", "NEGATIVE", "POSITIVE"):
                if marker in text:
                    entry["status_markers"].append(marker)
            entry["supersedes_mentions"] = text.count("supersede")
            entry["authorization_markers"] = sorted(set(
                re.findall(r"\b(?:LAUNCH|COLLECT|AUTHORIZATION|authorization_granted)\b", text)))[:8]
            rows.append(entry)
    tracked = set()
    proc = subprocess.run(["git", "ls-files"], cwd=str(PROJECT), capture_output=True, text=True)
    if proc.returncode == 0:
        tracked = set(proc.stdout.splitlines())
    for row in rows:
        row["git_tracked"] = row["path"] in tracked
    return {"schema": "plan-status-matrix-v1", "entries": rows, "count": len(rows),
            "note": "structural markers only; a marker in a document is not evidence that the plan it describes was executed"}


def claim_ledger():
    """Rebuilt claim ledger: every claim traced to a job set on disk, with corrected wording."""
    recon = json.loads((EVIDENCE / "RC1_CORRECTION.json").read_text(encoding="utf-8"))
    counts = json.loads((EVIDENCE / "CONDITION_COUNTS.json").read_text(encoding="utf-8"))
    by_arm = counts["by_arm"]
    snapshot = json.loads((EVIDENCE / "BASELINE_SNAPSHOT.json").read_text(encoding="utf-8"))
    claims = [
        {"claim_id": "RC1-MAIN-TABLE", "statement": (
            "RC1 spatial main matrix: planned 1500, eligible 1493; BC 34/493, "
            "UNIFORM_CONSISTENCY 0/500, VALIDITY_WEIGHTED 0/500; 7 episodes missing "
            "(1 recorded budget-partial, 6 never started)"),
         "status": "VERIFIED_FROM_RECEIPTS",
         "evidence": ["reports/research_audit_20261001/rev_001/JOB_AUDIT.jsonl",
                       "reports/research_audit_20261001/rev_001/CONDITION_COUNTS.json"],
         "job_set": "the 12 run/episode receipts under extensions/manipulation_lab/runs/evaluation/rc1_pilot_*_spatial_*",
         "correction": "the register/task naming in the older index is wrong; the task is CubePlace"},
        {"claim_id": "RC1-NOT-ALL-ZERO", "statement": (
            "BC is not all zero: two students scored (32/125 and 2/118), so 'three arms all zero' is false"),
         "status": "VERIFIED_FROM_RECEIPTS",
         "evidence": ["reports/research_audit_20261001/rev_001/RC1_CORRECTION.json"]},
        {"claim_id": "RC1-CONFOUNDED-ABLATION", "statement": (
            "The BC versus consistency comparison changes batch sampling as well as loss, so it "
            "does not isolate the consistency term"),
         "status": "ESTABLISHED_FROM_SOURCE",
         "evidence": ["extensions/manipulation_lab/src/manipulation_lab/rc1_pilot.py:398-421",
                       "extensions/manipulation_lab/src/manipulation_lab/rc1_pilot.py:427-444",
                       "extensions/manipulation_lab/src/manipulation_lab/dataset.py:748-765"]},
        {"claim_id": "RC1-PADDING-DEFECT", "statement": (
            "The executed RC1 consistency term summed the whole chunk without a padding mask; the "
            "masked variant is now implemented and tested, and its result differs from the legacy one"),
         "status": "FIXED_IN_WORKING_CODE_LEGACY_RUNS_UNCHANGED",
         "evidence": ["reports/research_audit_20261001/rev_001/LOSS_CONTRACT_V2.json",
                       "tests/audit_20261001/test_audit_contracts.py"]},
        {"claim_id": "RC1-WEIGHTED-VERSUS-CONTROLS", "statement": (
            "weighted versus uniform is a 0 pp tie on observed shifted rates; weighted versus BC is "
            "negative; the missing 7 episodes cannot flip the sign (boundary range is negative)"),
         "status": "VERIFIED_FROM_RECEIPTS",
         "evidence": ["reports/research_audit_20261001/rev_001/RC1_CORRECTION.json"]},
        {"claim_id": "RC1-INDEPENDENT-QUEUES", "statement": (
            "qa and qb are two seed queues of one design, not two independent data-queue replications"),
         "status": "CORRECTED_LIMITATION"},
        {"claim_id": "RC0-PUSHT-SIGNAL", "statement": (
            "PushT RC0 shows a positive development signal (+9.0969 pp shifted, +3.0816 pp home) "
            "on one historical demonstration pool and two optimizer seeds; the per-seed effective "
            "denominators are 49 and 50"),
         "status": "HISTORICAL_DECISION_RECORD",
         "provenance_limit": "not re-derived from all raw RC0 episodes in this pass",
         "evidence": ["reports/l1_model_master_20260929/m04_decision/DECISION.json"]},
        {"claim_id": "METHOD-NOT-CONFIRMED", "statement": (
            "No new generalisation method has a confirmed positive result; the software repair does "
            "not authorise retraining and does not change any closed candidate"),
         "status": "STANDING"}]
    return {
        "schema": "claim-ledger-v2",
        "rebuilt_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "supersedes": "extensions/manipulation_lab/reports/rc1_pilot_decision_20260930/CLAIM_LEDGER.md",
        "superseded_file_unchanged_sha256": snapshot["protected_hashes"].get(
            "extensions/manipulation_lab/reports/rc1_pilot_decision_20260930/CLAIM_LEDGER.md"),
        "claims": claims,
        "counts": {"by_arm_eligible": {k: v["eligible"] for k, v in by_arm.items()},
                    "by_arm_successes": {k: v["successes"] for k, v in by_arm.items()},
                    "conflicts_with_transcribed_table": recon["conflicts"]},
        "decision_carried_forward": (
            "RC1 remains closed. This ledger corrects the facts and the causal wording only; it does "
            "not add seeds, lambda values, data, or the 7 missing episodes."),
    }


def research_admission():
    """B/C/M are proposals with named blockers, never running or completed work."""
    return {
        "schema": "research-admission-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "research_status": "RESEARCH_NOT_YET_CONFIRMED",
        "software_and_research_are_separate": True,
        "closed_candidates_stay_closed": ["RC1", "C01", "pairwise information increment", "V3 at this version"],
        "conditional_stages": {
            "B": {"protocol": "L1_RC0_COHORT_REPLICATION_V2", "state": "DRAFT_NOT_RUN",
                  "gate": "AUTHORIZATION_REQUIRED",
                  "blockers": ["no new user authorisation", "2 new data queues not collected",
                                "seed allocation registry entries not issued",
                                "resource quote not frozen against measured free disk"]},
            "C": {"protocol": "C_BASELINE_COMPETENCE_V2", "state": "DRAFT_NOT_RUN",
                  "gate": "AUTHORIZATION_REQUIRED",
                  "blockers": ["single-factor choice not made by the owner",
                                "qualified family-disjoint pool does not exist",
                                "no new authorisation"]},
            "M": {"protocol": "L1_CHUNK_VALIDITY_PILOT_V2", "state": "DRAFT_NOT_RUN",
                  "gate": "AUTHORIZATION_REQUIRED",
                  "blockers": ["novelty review against relative-action/RoCoDA/Foci lines not signed",
                                "no home/shift paired collection plan bound to a real collector",
                                "tau/weight calibration material absent",
                                "installed ACT posterior/prior branch not byte-audited"]}},
        "note": "A rigorous negative result is a permitted research end state; none of these stages may be started by reusing an older authorisation marker.",
    }


def main(argv=None):
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    _write(EVIDENCE / "RESEARCH_ADMISSION.json", research_admission())
    # The protected diff and the framework probe must exist before the suite can assert on them.
    pytest_report = discover_pytest()
    root_report = root_suite_status()
    _write(EVIDENCE / "PROTECTED_DIFF_REPORT.json", protected_diff())
    _write(EVIDENCE / "TEST_REPORT_PRELIMINARY.json", {
        "schema": "test-report-preliminary-v1",
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": "before the acceptance suite ran",
        "environment": preliminary_environment(),
        "frameworks": {"pytest": pytest_report, "project_root_suite": root_report},
    })
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    unit = run_unittest()
    statuses = {}
    for entry in unit["tests"]:
        statuses[entry["status"]] = statuses.get(entry["status"], 0) + 1
    report = {
        "schema": "test-report-v1",
        "started_utc": started,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": sys.version.split()[0], "executable": sys.executable,
            "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "forced_device": "cpu", "network_used": False,
            "network_sandbox_note": "no download was attempted; HF offline flags are set by scripts/run.ps1",
            "gpu_work_performed": False,
            "numpy": _version("numpy"), "torch": _version("torch"),
        },
        "overall_status_counts": statuses,
        "frameworks": {"unittest": unit, "pytest": pytest_report,
                        "project_root_suite": root_report},
        "test_groups": _groups(unit["tests"]),
        "failures": [t for t in unit["tests"] if t["status"] in ("FAIL", "ERROR")],
        "skipped": [t for t in unit["tests"] if t["status"] == "SKIPPED"],
        "not_run": [t for t in unit["tests"] if t["status"] == "NOT_RUN"],
        "acceptance_rule": "a group is satisfied only by a collected, executed, passing test; nothing here asserts a scientific result",
    }
    _write(EVIDENCE / "TEST_REPORT.json", report)
    _write(EVIDENCE / "PROTECTED_DIFF_REPORT.json", protected_diff())
    _write(EVIDENCE / "RESOURCE_ESTIMATE.json", resource_estimate())
    _write(EVIDENCE / "PLAN_STATUS_MATRIX.json", plan_status_matrix())
    _write(EVIDENCE / "CLAIM_LEDGER_V2.json", claim_ledger())
    (EVIDENCE / "unittest_output.txt").write_text(unit["log"], encoding="utf-8", newline="\n")
    print(json.dumps({"collected": unit["collected"], "passed": unit["passed"],
                      "failed": unit["failed"], "errors": unit["errors"],
                      "skipped": unit["skipped"], "statuses": statuses,
                      "pytest": pytest_report.get("status")}, ensure_ascii=False))
    return 0 if unit["failed"] == 0 and unit["errors"] == 0 else 1


def _groups(tests):
    groups = {}
    for t in tests:
        group = t["test"].split(".")[0]
        buckets = groups.setdefault(group, {"PASS": 0, "FAIL": 0, "ERROR": 0, "SKIPPED": 0,
                                            "NOT_RUN": 0})
        buckets[t["status"]] = buckets.get(t["status"], 0) + 1
    return groups


def _version(name):
    try:
        module = __import__(name)
        return getattr(module, "__version__", "unknown")
    except Exception as exc:  # noqa: BLE001
        return f"UNAVAILABLE {type(exc).__name__}"


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                              default=str) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


if __name__ == "__main__":
    raise SystemExit(main())
