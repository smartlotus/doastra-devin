#!/usr/bin/env python3
"""Executable checks for the B-lane read-only root comparator.

Runs compare_root.py against the packaged audited roots and a tampered copy in
a temporary directory. Read-only against the repo; the only writes are the
temporary tampered copy under the system temp dir.

  python3 devin/work/b/test_comparator.py
"""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[3]
COMPARATOR = REPO_ROOT / "devin/work/b/compare_root.py"
EVIDENCE = REPO_ROOT / "devin/evidence/b_runtime"
PY = sys.executable


def run(root_dir):
    proc = subprocess.run(
        [PY, str(COMPARATOR), str(root_dir)],
        capture_output=True, text=True, cwd=REPO_ROOT, check=False,
    )
    return proc.returncode, json.loads(proc.stdout)


def expect(cond, label):
    if not cond:
        raise AssertionError(label)
    print(f"PASS {label}")


def main():
    # Packaged accepted audited roots: full PASS with exactly 8 rows each.
    for name in ("root_01_transport_02", "root_02"):
        code, report = run(EVIDENCE / name)
        expect(code == 0 and report["status"] == "PASS", f"{name}: comparator PASS")
        rows = report["checks"]["rows"]
        expect(rows["expected"] == 8 and rows["present"] == 8, f"{name}: 8 rows")
        expect(not rows["missing"] and not rows["duplicates"], f"{name}: no missing/duplicate rows")
        expect(report["checks"]["identity"]["archive_match"], f"{name}: archive identity matched")
        expect(report["checks"]["budgets"]["pass"], f"{name}: budgets preserved")

    # root_03: completed at provider per the closeout observation, but its
    # independent audit is not packaged -> comparator stays out of scope.
    code, report = run(EVIDENCE / "root_03")
    expect(code == 3 and report["status"] == "AUDIT_NOT_OBSERVED",
           "root_03: audit not observed -> out of scope")

    # Tampered copies in a temp dir must surface missing and duplicate rows.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = EVIDENCE / "root_02"

        missing_case = tmp / "missing_row"
        shutil.copytree(src, missing_case)
        audit = json.loads((missing_case / "INDEPENDENT_AUDIT.json").read_text())
        audit["rows"] = audit["rows"][:-1]
        (missing_case / "INDEPENDENT_AUDIT.json").write_text(json.dumps(audit))
        code, report = run(missing_case)
        expect(code == 2 and report["checks"]["rows"]["missing"] == [[954111002, "fixed_reflected"]],
               "tamper: missing row reported")

        dup_case = tmp / "duplicate_row"
        shutil.copytree(src, dup_case)
        audit = json.loads((dup_case / "INDEPENDENT_AUDIT.json").read_text())
        audit["rows"] = audit["rows"] + [audit["rows"][0]]
        (dup_case / "INDEPENDENT_AUDIT.json").write_text(json.dumps(audit))
        code, report = run(dup_case)
        expect(code == 2 and report["checks"]["rows"]["duplicates"] == [[954111001, "original"]],
               "tamper: duplicate row reported")

        budget_case = tmp / "over_horizon"
        shutil.copytree(src, budget_case)
        audit = json.loads((budget_case / "INDEPENDENT_AUDIT.json").read_text())
        audit["rows"][0]["controls"] = 1001
        (budget_case / "INDEPENDENT_AUDIT.json").write_text(json.dumps(audit))
        code, report = run(budget_case)
        expect(code == 2 and report["checks"]["budgets"]["rows_over_horizon"],
               "tamper: horizon breach reported")

    # root_03 observation-level check and cumulative denominator.
    obs_proc = subprocess.run(
        [PY, str(REPO_ROOT / "devin/work/b/check_root03_observation.py")],
        capture_output=True, text=True, cwd=REPO_ROOT, check=False,
    )
    obs_report = json.loads(obs_proc.stdout)
    obs = obs_report["root_03_observation"]
    expect(obs_proc.returncode == 0 and obs["pass"], "root_03 observation check PASS")
    expect(obs["aggregate_budgets"]["pass"], "root_03 aggregate counts within per-root caps")
    expect(obs["archive"]["pass"] and obs["archive"]["drive_index_match"] is False,
           "root_03 archive: observation-declared identity, no DRIVE_INDEX entry")
    expect(obs["audit_gap"]["pass"] and obs["audit_gap"]["independently_audited_rows_at_handoff"] == 16,
           "root_03 audit gap declared, 16/64 audited")
    expect(len(obs["not_verifiable_at_observation_level"]) == 7,
           "row-level items stay AUDIT_NOT_OBSERVED")
    totals = obs_report["cumulative_denominator"]["totals"]
    expect(
        totals == {
            "independently_audited_cells": 16,
            "observed_complete_pending_audit_cells": 8,
            "unopened_cells": 40,
            "planned_cells": 64,
        },
        "cumulative denominator 16 audited + 8 pending + 40 unopened = 64",
    )
    expect(obs_report["cumulative_denominator"]["within_total_caps"],
           "cumulative charges within total caps")

    print("ALL COMPARATOR CHECKS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
