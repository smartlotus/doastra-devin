#!/usr/bin/env python3
"""CI-style audit gate and consolidated ledger for DoAstra B conditional roots.

For each packaged root evidence directory under devin/evidence/b_runtime/ this
emits a PASS/FAIL verdict plus its cumulative 64-cell ledger row, and builds
the consolidated AUDIT_LEDGER.json: per-root denominators and the cumulative
audited/pending/unopened split.

  python3 devin/work/b/audit_ledger.py                 # full ledger to stdout
  python3 devin/work/b/audit_ledger.py --gate <dir>    # single root verdict
  python3 devin/work/b/audit_ledger.py --write <path>  # ledger to file

Exit 0 when every audited root passes, 2 on any discrepancy.
Read-only; offline; no provider calls; no run control.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_root import REPO_ROOT, DEFAULT_PLAN, load_json  # noqa: E402
from validate_root_audit import validate  # noqa: E402

B_RUNTIME = REPO_ROOT / "devin/evidence/b_runtime"
OBSERVATION_PATH = B_RUNTIME / "ROOT_03_CLOSEOUT_OBSERVATION.json"
EXPECTED_ROWS = 8


def gate(root_dir, plan):
    """Verdict for one packaged root directory."""
    root_dir = Path(root_dir)
    audit_path = root_dir / "INDEPENDENT_AUDIT.json"
    if audit_path.exists():
        report = validate(audit_path, root_dir, plan)
        return {
            "root_dir": root_dir.name,
            "root_id": (load_json(audit_path).get("root") or {}).get("id"),
            "gate": report["status"],
            "level": report["checks"]["identity"].get("level"),
            "rows": report["checks"]["rows"]["present"],
            "failed_checks": [k for k, c in report["checks"].items() if not c["pass"]],
        }
    if root_dir.name == "root_03" and OBSERVATION_PATH.exists():
        obs = load_json(OBSERVATION_PATH)
        return {
            "root_dir": "root_03",
            "root_id": "feasibility-003",
            "gate": "PENDING-AUDIT",
            "level": "OBSERVATION",
            "rows": EXPECTED_ROWS,
            "observation_terminal": obs.get("terminal"),
            "observation_archive_readback": obs.get("archive_acceptance_readback"),
            "independent_audit": obs.get("root_03_independent_audit"),
        }
    return {"root_dir": root_dir.name, "gate": "NO_AUDIT", "rows": 0}


def build_ledger(plan):
    entries = []
    cumulative = 0
    total_charges = {k: 0 for k in plan["total_caps"]}
    for d in sorted(p for p in B_RUNTIME.iterdir() if p.is_dir()):
        audit_path = d / "INDEPENDENT_AUDIT.json"
        if audit_path.exists():
            audit = load_json(audit_path)
            if (audit.get("root") or {}).get("id") not in {r["id"] for r in plan["roots"]}:
                continue
        verdict = gate(d, plan)
        if verdict["gate"] == "PASS":
            cumulative += verdict["rows"]
            for k, v in (load_json(audit_path).get("counts") or {}).items():
                if k in total_charges:
                    total_charges[k] += v
        elif verdict["gate"] == "PENDING-AUDIT":
            for k, v in (load_json(OBSERVATION_PATH).get("counts") or {}).items():
                if k in total_charges:
                    total_charges[k] += v
        verdict["cumulative_audited_cells"] = cumulative
        entries.append(verdict)
    audited = sum(e["rows"] for e in entries if e["gate"] == "PASS")
    pending = sum(e["rows"] for e in entries if e["gate"] == "PENDING-AUDIT")
    total = plan["paired_cells"]
    return {
        "schema": "doastra-b-conditional-audit-ledger-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "authority": "offline packaged evidence only; original owner retains runtime",
        "roots": entries,
        "denominator": {
            "independently_audited_cells": audited,
            "observed_complete_pending_audit_cells": pending,
            "unopened_cells": total - audited - pending,
            "planned_cells": total,
        },
        "cumulative_charges_vs_total_caps": {
            k: {"observed": total_charges[k], "cap": plan["total_caps"][k]}
            for k in plan["total_caps"]
        },
        "within_total_caps": all(
            total_charges[k] <= plan["total_caps"][k] for k in plan["total_caps"]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path, help="single root evidence directory")
    parser.add_argument("--write", type=Path, help="also write the ledger JSON to this path")
    parser.add_argument("--plan", type=Path, default=REPO_ROOT / DEFAULT_PLAN)
    args = parser.parse_args()
    plan = load_json(args.plan)
    if args.gate:
        verdict = gate(args.gate, plan)
        print(json.dumps(verdict, indent=2, sort_keys=True))
        return 0 if verdict["gate"] in ("PASS", "PENDING-AUDIT") else 2
    ledger = build_ledger(plan)
    text = json.dumps(ledger, indent=2, sort_keys=True)
    print(text)
    if args.write:
        args.write.write_text(text + "\n")
    failed = [e for e in ledger["roots"] if e["gate"] == "DISCREPANCY"]
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
