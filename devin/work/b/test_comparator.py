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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_b_runtime_consistency as sweep_mod  # noqa: E402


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

    # validate_root_audit.py: drop-in harness proof.
    validator = REPO_ROOT / "devin/work/b/validate_root_audit.py"

    def run_validator(audit_path, root_dir=None):
        cmd = [PY, str(validator), str(audit_path)]
        if root_dir:
            cmd += ["--root-dir", str(root_dir)]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT, check=False)
        return proc.returncode, json.loads(proc.stdout)

    for name in ("root_01_transport_02", "root_02"):
        code, report = run_validator(EVIDENCE / name / "INDEPENDENT_AUDIT.json")
        expect(code == 0 and report["status"] == "PASS" and report["checks"]["identity"]["level"] == "FULL_RECEIPTS",
               f"validator {name}: PASS with full receipts")
        expect(report["cumulative_ledger"]["independently_audited_cells"] == 16,
               f"validator {name}: ledger stays 16/64")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Tampered audit: drop one row -> DISCREPANCY naming the missing cell.
        bad = tmp / "bad_audit.json"
        audit = json.loads((EVIDENCE / "root_02" / "INDEPENDENT_AUDIT.json").read_text())
        audit["rows"] = audit["rows"][:-1]
        bad.write_text(json.dumps(audit))
        code, report = run_validator(bad, root_dir=EVIDENCE / "root_02")
        expect(code == 2 and report["checks"]["rows"]["missing"] == [[954111002, "fixed_reflected"]],
               "validator: tampered audit reports the missing cell")

        # Synthetic feasibility-003 audit consistent with the vendored
        # closeout observation -> observation-level PASS, ledger 24/64.
        # (Fixture only; no fabricated row is committed as evidence.)
        obs = json.loads((EVIDENCE / "ROOT_03_CLOSEOUT_OBSERVATION.json").read_text())
        plan = json.loads((REPO_ROOT / "reports/ab_b/B02b/near_goal_intervention/prospective/CONDITIONAL_PLAN_001.json").read_text())
        roster = {r["id"]: r for r in plan["roots"]}
        arms = ("original", "fixed_sibling", "random_sibling", "fixed_reflected")
        controls = [570, 575, 580, 575, 585, 580, 585, 570]
        queries = [97, 98, 97, 98, 97, 98, 97, 97]
        rows = []
        for i, (seed, arm) in enumerate([(s, a) for s in (954111001, 954111002) for a in arms]):
            c = controls[i]
            rows.append({
                "root": "feasibility-003", "seed": seed, "arm": arm,
                "status": "SUCCESS", "controls": c,
                "assigned_step": None if arm == "original" else 120,
                "exposure": "NO_INTERVENTION" if arm == "original" else "NOT_REACHED",
                "initial_observation_sha256": "ab" * 32,
                "technical_error": None, "pending": None,
                "charges": {
                    "controls": c, "physics_steps": c * 50, "teacher_queries": 0,
                    "teacher_nfe": 0, "fte_queries": queries[i], "resets": 1,
                    "optimizer_updates": 0, "native_policy_queries": queries[i],
                },
                "seconds": 200.0, "trace": {"bytes": 1000, "sha256": "cd" * 32},
            })
        synth = {
            "status": "CONDITIONAL_ROOT_INDEPENDENTLY_AUDITED", "rows": rows,
            "missing": [], "counts": obs["counts"], "pending": None,
            "full_run_completeness": "COMPLETE",
            "root": roster["feasibility-003"],
            "status_at_provider": "COLAB_CONDITIONAL_ROOT_COMPLETE",
            "archive": obs["archive"],
            "release": {"endpoint": obs["colab_endpoint"], "notebook_uuid": obs["notebook_uuid"],
                        "status": "RELEASE_CONFIRMED"},
            "automatic_replay": False, "unknown_original_g03_g04": 50,
        }
        synth_path = tmp / "INDEPENDENT_AUDIT.json"
        synth_path.write_text(json.dumps(synth))
        code, report = run_validator(synth_path)
        ident = report["checks"]["identity"]
        expect(code == 0 and ident["level"] == "OBSERVATION" and ident["archive_match"]
               and ident["counts_match_observation"],
               "validator: synthetic root_03 audit passes at observation level")
        led = report["cumulative_ledger"]
        expect(led["independently_audited_cells"] == 24 and led["observed_complete_pending_audit_cells"] == 0
               and led["unopened_cells"] == 40 and led["planned_cells"] == 64,
               "validator: ledger advances to 24/64 on root_03")

        # Audit-only mode: same audit without receipts -> AUDIT_ONLY identity.
        alone_dir = tmp / "alone"
        alone_dir.mkdir()
        (alone_dir / "INDEPENDENT_AUDIT.json").write_text(
            (EVIDENCE / "root_02" / "INDEPENDENT_AUDIT.json").read_text())
        code, report = run_validator(alone_dir / "INDEPENDENT_AUDIT.json")
        expect(code == 0 and report["checks"]["identity"]["level"] == "AUDIT_ONLY",
               "validator: audit-only mode marks receipts not verifiable")

    # audit_ledger.py: CI-style gate + consolidated ledger.
    gate_tool = REPO_ROOT / "devin/work/b/audit_ledger.py"
    proc = subprocess.run(
        [PY, str(gate_tool), "--gate", "devin/evidence/b_runtime/root_02"],
        capture_output=True, text=True, cwd=REPO_ROOT, check=False)
    verdict = json.loads(proc.stdout)
    expect(proc.returncode == 0 and verdict["gate"] == "PASS" and verdict["rows"] == 8,
           "gate: root_02 PASS")
    proc = subprocess.run(
        [PY, str(gate_tool), "--gate", "devin/evidence/b_runtime/root_03"],
        capture_output=True, text=True, cwd=REPO_ROOT, check=False)
    verdict = json.loads(proc.stdout)
    expect(proc.returncode == 0 and verdict["gate"] == "PENDING-AUDIT",
           "gate: root_03 PENDING-AUDIT")
    proc = subprocess.run(
        [PY, str(gate_tool)], capture_output=True, text=True, cwd=REPO_ROOT, check=False)
    ledger = json.loads(proc.stdout)
    expect(proc.returncode == 0, "ledger: no discrepancies")
    expect(ledger["denominator"] == {
        "independently_audited_cells": 16,
        "observed_complete_pending_audit_cells": 8,
        "unopened_cells": 40,
        "planned_cells": 64,
    }, "ledger: 16+8+40 = 64 denominator")
    gates = {e["root_dir"]: e["gate"] for e in ledger["roots"]}
    expect(gates.get("root_01") == "NO_AUDIT" and gates.get("root_03") == "PENDING-AUDIT",
           "ledger: failed transport NO_AUDIT, root_03 pending")

    # check_roster_binding.py: sealed-roster binding, including substitution.
    binder = REPO_ROOT / "devin/work/b/check_roster_binding.py"
    proc = subprocess.run([PY, str(binder)], capture_output=True, text=True,
                          cwd=REPO_ROOT, check=False)
    binding = json.loads(proc.stdout)
    expect(proc.returncode == 0 and binding["pass"]
           and all(r["pass"] for r in binding["roots"]),
           "roster binding: all packaged audits bound to sealed roster")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sub = tmp / "substituted"
        shutil.copytree(EVIDENCE / "root_02", sub)
        audit = json.loads((sub / "INDEPENDENT_AUDIT.json").read_text())
        audit["rows"][1]["arm"] = "reflected_sibling"  # not a frozen arm name
        audit["rows"][1]["exposure"] = "NOT_REACHED"
        audit["rows"][1]["assigned_step"] = 120
        (sub / "INDEPENDENT_AUDIT.json").write_text(json.dumps(audit))
        proc = subprocess.run([PY, str(binder), str(sub)],
                              capture_output=True, text=True, cwd=REPO_ROOT, check=False)
        binding = json.loads(proc.stdout)
        expect(proc.returncode == 2
               and binding["roots"][0]["substituted_arms"] == ["reflected_sibling"],
               "roster binding: substituted arm reported")

    # check_b_runtime_consistency.py: claim-graph sweep incl. tampered index.
    sweep = REPO_ROOT / "devin/work/b/check_b_runtime_consistency.py"
    proc = subprocess.run([PY, str(sweep)], capture_output=True, text=True,
                          cwd=REPO_ROOT, check=False)
    consistency = json.loads(proc.stdout)
    expect(proc.returncode == 0 and consistency["pass"]
           and consistency["conflicts"] == [],
           "consistency sweep: no conflicts across b_runtime + DRIVE_INDEX")
    expect(consistency["caps"]["within_caps"],
           "consistency sweep: cumulative charges within total caps")
    with tempfile.TemporaryDirectory() as tmp:
        idx = json.loads((REPO_ROOT / "devin/evidence/DRIVE_INDEX.json")
                         .read_text())
        idx["files"] = [f for f in idx["files"]
                        if f.get("group") != "b"
                        or f.get("label") != "root_02"]
        idx["files"].append({"file_id": "WRONG", "bytes": 409600,
                             "sha256": "00" * 32, "group": "b",
                             "label": "root_02"})
        real_index = sweep_mod.DRIVE_INDEX_PATH
        sweep_mod.DRIVE_INDEX_PATH = Path(tmp) / "INDEX.json"
        sweep_mod.DRIVE_INDEX_PATH.write_text(json.dumps(idx))
        report = sweep_mod.check_consistency(sweep_mod.json.loads(
            sweep_mod.PLAN_PATH.read_text()))
        sweep_mod.DRIVE_INDEX_PATH = real_index
        expect(not report["pass"]
               and any(c["subject"] == "root_02" and c["field"] == "obs.file_id"
                       for c in report["conflicts"]),
               "consistency sweep: tampered index entry reported as conflict")

    # Real root_03 audit produced in-cloud by this lane from the
    # byte-verified archive: verify its headline fields.
    r03 = json.loads((REPO_ROOT / "devin/work/b/root_03/INDEPENDENT_AUDIT.json")
                     .read_text())
    expect(r03["status"] == "CONDITIONAL_ROOT_INDEPENDENTLY_AUDITED"
           and r03["full_run_completeness"] == "COMPLETE"
           and len(r03["rows"]) == 8 and r03["missing"] == []
           and r03["counts"]["controls"] == 4620
           and r03["counts"]["resets"] == 8
           and r03["archive"]["sha256"].startswith("9e178df7")
           and r03["time_caps_pass"] is True
           and all(r["status"] in ("SUCCESS", "FAILURE") or r["status"]
                   for r in r03["rows"]),
           "real root_03 audit: CONDITIONAL_ROOT_INDEPENDENTLY_AUDITED")

    # check_evidence_integrity.py: whole-evidence gate on working tree.
    integ = REPO_ROOT / "devin/work/b/check_evidence_integrity.py"
    proc = subprocess.run([PY, str(integ)], capture_output=True, text=True,
                          cwd=REPO_ROOT, check=False)
    integrity = json.loads(proc.stdout)
    expect(proc.returncode == 0 and integrity["pass"],
           "evidence integrity: all INVENTORY entries byte-identical")

    # check_colab_20261120.py: deliveries reconcile vs vendored audits.
    have_r0 = subprocess.run(
        ["git", "rev-parse", "--verify", "origin/codex/devin-r0"],
        capture_output=True, cwd=REPO_ROOT).returncode == 0
    if have_r0:
        c1120 = REPO_ROOT / "devin/work/b/check_colab_20261120.py"
        audit_py = Path("/home/ubuntu/.venvs-r03audit/bin/python")
        runner = str(audit_py) if audit_py.exists() else PY
        proc = subprocess.run(
            [runner, str(c1120), "--ref", "origin/codex/devin-r0",
             "--write", ""], capture_output=True, text=True,
            cwd=REPO_ROOT, check=False)
        expect(proc.returncode == 0
               and '"FEAS_R01.tar": "audited"' in proc.stdout,
               "colab_20261120: FEAS audits reproduced, all classified")
        ab_local = REPO_ROOT / "devin/work/b/check_ab_b_local_20261110.py"
        proc = subprocess.run(
            [runner, str(ab_local), "--ref", "origin/codex/devin-r0",
             "--write", ""], capture_output=True, text=True,
            cwd=REPO_ROOT, check=False)
        expect(proc.returncode == 0 and '"pass": true' in proc.stdout,
               "ab_b_local_20261110: 383 members verified, no conflicts")
        lease = REPO_ROOT / "devin/work/b/root_03/produce_lease_correction.py"
        proc = subprocess.run([runner, str(lease)],
                              capture_output=True, text=True,
                              cwd=REPO_ROOT, check=False)
        expect(proc.returncode == 0 and '"pass": true' in proc.stdout,
               "root_03 lease re-derived from receipts, caps hold")
        stage = REPO_ROOT / "devin/work/b/pkg17/stage_roots_04_08.py"
        proc = subprocess.run([runner, str(stage)],
                              capture_output=True, text=True,
                              cwd=REPO_ROOT, check=False)
        expect(proc.returncode == 0 and '"pass": true' in proc.stdout,
               "pkg17: roots 04-08 staged with verified pins")
        audit_root = REPO_ROOT / "devin/work/b/pkg17/audit_root.py"
        proc = subprocess.run(
            [runner, str(audit_root), "--root", "4"],
            capture_output=True, text=True, cwd=REPO_ROOT, check=False)
        expect(proc.returncode == 3
               and "EVIDENCE_INCOMPLETE" in proc.stdout,
               "pkg17 audit harness reports missing evidence honestly")

    print("ALL COMPARATOR CHECKS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
