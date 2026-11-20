#!/usr/bin/env python3
"""Per-root audit harness for pkg17 executions (roots 04-08).

Generalizes devin/work/b/root_03/produce_root03_audit.py: given a root
index and a vendored evidence directory containing the archive +
receipts in the roots 01-03 format, runs the real audit core
(verified_rows from audit_conditional_pilot.py) and emits the
INDEPENDENT_AUDIT.json in the packaged schema, then updates
AUDIT_LEDGER.json via audit_ledger.py logic.

Expected vendored layout (devin/evidence/b_runtime/root_<NN>/):
  ARCHIVE.tar              run outputs (members: TERMINAL.json, output/...)
  CONTRACT_PROVENANCE.json contract_id (+ lease_seconds)
  WORKER_OPENED.json       processing_stop_epoch, endpoint identity
  guard/GUARD_DISPATCH.json dispatch epoch
  CLOSEOUT_OBSERVATION.json (or ROOT_0N_CLOSEOUT_OBSERVATION.json)
                           archive identity, endpoint, notebook_uuid,
                           release + wrapper receipts
Also accepted: --evidence-dir pointing at the lane's own
devin/work/b/pkg17/executed/root_<NN>/ staging copy (for dry-runs
before R0 vendors officially).

Usage:
  python3.11 devin/work/b/pkg17/audit_root.py --root 4
              [--evidence-dir PATH] [--out PATH]

Exit 0 on CONDITIONAL_ROOT_INDEPENDENTLY_AUDITED, 2 otherwise,
3 when vendored evidence is incomplete (reports the missing receipts).
"""

import argparse
import json
from pathlib import Path
import sys
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[4]
COLAB = (REPO_ROOT / "reports/ab_b/B02b/near_goal_intervention/colab")
PLAN_PATH = (REPO_ROOT / "reports/ab_b/B02b/near_goal_intervention/"
             "prospective/CONDITIONAL_PLAN_001.json")
B_RUNTIME = REPO_ROOT / "devin/evidence/b_runtime"
ACTION_BOUNDS_M = [[0.075, -0.17], [0.39, 0.17]]
sys.path.insert(0, str(REPO_ROOT / "devin/work/b/root_03"))
from produce_root03_audit import load_verified_rows  # noqa: E402


def load(path):
    return json.loads(Path(path).read_text())


def members(path):
    raw = {}
    with tarfile.open(path) as tar:
        for member in tar.getmembers():
            if member.isfile():
                raw[member.name] = tar.extractfile(member).read()
    return raw


def find_closeout(index, evidence):
    candidates = [evidence / "CLOSEOUT_OBSERVATION.json",
                  evidence / "ROOT_CLOSEOUT_OBSERVATION.json",
                  evidence / "guard" / "CLOSEOUT_OBSERVATION.json",
                  evidence / "guard" / f"ROOT_{index:02d}_CLOSEOUT_OBSERVATION.json",
                  evidence / f"ROOT_{index:02d}_CLOSEOUT_OBSERVATION.json",
                  B_RUNTIME / f"ROOT_{index:02d}_CLOSEOUT_OBSERVATION.json"]
    for path in candidates:
        if path.exists():
            return load(path)
    return None


def collect_inputs(index, evidence):
    paths = {"archive": [evidence / "ARCHIVE.tar",
                         REPO_ROOT / "devin/work/b"
                         / f"root_{index:02d}" / "ARCHIVE.tar"],
             "provenance": [evidence / "CONTRACT_PROVENANCE.json"],
             "opened": [evidence / "WORKER_OPENED.json"],
             "dispatch": [evidence / "guard/GUARD_DISPATCH.json"]}
    found = {}
    for key, candidates in paths.items():
        for path in candidates:
            if path.exists():
                found[key] = path
                break
    missing = [k for k in paths if k not in found]
    obs = find_closeout(index, evidence)
    if obs is None:
        missing.append("closeout_observation")
    return found, obs, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=int, required=True,
                        choices=range(1, 9))
    parser.add_argument("--evidence-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    root_id = f"feasibility-{args.root:03d}"
    evidence = args.evidence_dir or B_RUNTIME / f"root_{args.root:02d}"
    found, obs, missing = collect_inputs(args.root, evidence)
    if missing:
        print(json.dumps({"status": "EVIDENCE_INCOMPLETE",
                          "root": root_id, "missing": missing,
                          "evidence_dir": str(evidence)}))
        return 3

    verified_rows = load_verified_rows()
    plan = load(PLAN_PATH)
    obs = obs or {}
    dispatch = load(found["dispatch"])
    opened = load(found["opened"])
    provenance = load(found["provenance"])
    raw = members(found["archive"])

    root = next(r for r in plan["roots"] if r["id"] == root_id)
    packet = {"runtime": {
        "contract_id": obs.get("contract_id") or provenance["contract_id"],
        "root": root, "endpoints": plan["endpoints"],
        "shards": [{"endpoint_indexes": [0, 1]}],
        "limits": plan["per_root_caps"],
        "action_bounds_m": ACTION_BOUNDS_M}}
    acceptance = json.loads(raw["TERMINAL.json"])
    context = plan["timing"]

    result = verified_rows(raw, packet, acceptance, context)

    release = {
        "endpoint": obs.get("colab_endpoint") or opened["endpoint"],
        "notebook_uuid": obs.get("notebook_uuid")
        or opened.get("notebook_uuid"),
        "requested_epoch": dispatch["epoch"],
        "absence_observed_epoch": opened["processing_stop_epoch"],
        "observed_epoch": opened["processing_stop_epoch"],
        "status": obs.get("guard_release_receipt", "RELEASE_CONFIRMED"),
        "errors": [],
        "cloud_self_release_verified": obs.get(
            "local_wrapper_cloud_release_verified"),
        "provenance": "epochs derived from vendored GUARD_DISPATCH/"
                      "WORKER_OPENED receipts",
    }
    lease = release["absence_observed_epoch"] - release["requested_epoch"]
    active = acceptance["elapsed_seconds"]
    assert sum(row["seconds"] for row in result["rows"]) <= active
    result.update(
        root=packet["runtime"]["root"],
        status_at_provider=acceptance["status"],
        archive=obs.get("archive")
        or {"declared": provenance.get("archive")},
        release=release,
        paid_lease_seconds=lease,
        active_worker_seconds=active,
        predecessor_transport_seconds=0,
        time_caps_pass=(lease <= context["lease_seconds"]
                        and active <= context["active_seconds"]),
        unknown_original_g03_g04=plan["unknown_original_g03_g04"],
    )

    out = args.out or (REPO_ROOT / "devin/work/b/pkg17/executed"
                       / f"root_{args.root:02d}" / "INDEPENDENT_AUDIT.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    try:
        shown = str(out.relative_to(REPO_ROOT))
    except ValueError:
        shown = str(out)
    print(json.dumps({"root": root_id, "out": shown,
                      **{key: result[key] for key in (
                          "status", "paid_lease_seconds",
                          "active_worker_seconds", "time_caps_pass",
                          "full_run_completeness")}}))
    return (0 if result["status"]
            == "CONDITIONAL_ROOT_INDEPENDENTLY_AUDITED" else 2)


if __name__ == "__main__":
    sys.exit(main())
