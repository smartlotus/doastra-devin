#!/usr/bin/env python3
"""Produce the real root_03 independent audit from the vendored archive.

Runs the audit core of reports/ab_b/B02b/near_goal_intervention/colab/
audit_conditional_pilot.py — verified_rows() — over the byte-verified
root_03 archive (Drive file 1y8POxX4SOGfKajDOTVuW0LuOUVah1dVK, 2,119,680
bytes, sha256 9e178df7…, vendored by R0 on codex/devin-r0 and copied here).

Inputs (all vendored/frozen, no provider calls):
  - ARCHIVE.tar            member name -> bytes, same layout the in-cloud
                           audit reads via archive_reader.members()
  - CONDITIONAL_PLAN_001   frozen plan: roster root, endpoints, per-root
                           caps (packet limits), timing context
  - action_bounds_m        [[0.075,-0.17],[0.39,0.17]] from the frozen B02b
                           contract (same bound audited for root_01/root_02)
  - ROOT_03_CLOSEOUT_OBSERVATION + root_03 WORKER_OPENED/GUARD_DISPATCH
                           for release identity and the paid-lease window

Run:
  uv venv /tmp/r03audit --python 3.11 && uv pip install \
      --python /tmp/r03audit/bin/python numpy scipy
  /tmp/r03audit/bin/python devin/work/b/root_03/produce_root03_audit.py

Emits devin/work/b/root_03/INDEPENDENT_AUDIT.json in the same schema as
the packaged root_01_transport_02/root_02 audits. Exit 0 on
CONDITIONAL_ROOT_INDEPENDENTLY_AUDITED, 2 otherwise.
"""

import json
from pathlib import Path
import sys
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[4]
COLAB = REPO_ROOT / "reports/ab_b/B02b/near_goal_intervention/colab"
PLAN_PATH = REPO_ROOT / "reports/ab_b/B02b/near_goal_intervention/prospective/CONDITIONAL_PLAN_001.json"
B_RUNTIME = REPO_ROOT / "devin/evidence/b_runtime"
HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "ARCHIVE.tar"
ACTION_BOUNDS_M = [[0.075, -0.17], [0.39, 0.17]]


def load(path):
    return json.loads(Path(path).read_text())


def members(path):
    raw = {}
    with tarfile.open(path) as tar:
        for member in tar.getmembers():
            if member.isfile():
                raw[member.name] = tar.extractfile(member).read()
    return raw


def load_verified_rows():
    """Exec audit_conditional_pilot.verified_rows in isolation.

    The module's import chain pulls live-runtime helpers (transport,
    drive_relay) that cannot load offline; the audit core itself needs
    only json/sys/operator.HERE. This executes the function's real source
    so the row-level audit logic is identical to the in-cloud run.
    """
    import ast
    import types
    source = (COLAB / "audit_conditional_pilot.py").read_text()
    tree = ast.parse(source)
    func = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "verified_rows")
    code = compile(ast.Module(body=[func], type_ignores=[]), source, "exec")
    ns = {"json": json, "sys": sys,
          "operator": types.SimpleNamespace(HERE=COLAB)}
    exec(code, ns)
    return ns["verified_rows"]


def main():
    verified_rows = load_verified_rows()

    plan = load(PLAN_PATH)
    obs = load(B_RUNTIME / "ROOT_03_CLOSEOUT_OBSERVATION.json")
    dispatch = load(B_RUNTIME / "root_03/guard/GUARD_DISPATCH.json")
    opened = load(B_RUNTIME / "root_03/WORKER_OPENED.json")
    raw = members(ARCHIVE)

    root = next(r for r in plan["roots"] if r["id"] == "feasibility-003")
    packet = {"runtime": {
        "contract_id": obs["contract_id"],
        "root": root,
        "endpoints": plan["endpoints"],
        "shards": [{"endpoint_indexes": [0, 1]}],
        "limits": plan["per_root_caps"],
        "action_bounds_m": ACTION_BOUNDS_M,
    }}
    acceptance = json.loads(raw["TERMINAL.json"])
    context = plan["timing"]

    result = verified_rows(raw, packet, acceptance, context)

    # Outer fields mirroring audit_conditional_pilot.run(); epochs come
    # from the vendored guard dispatch + worker-opened receipts since the
    # original INTENT/CONTROLLER_FINAL are not in evidence.
    release = {
        "endpoint": obs["colab_endpoint"],
        "notebook_uuid": obs["notebook_uuid"],
        "requested_epoch": dispatch["epoch"],
        "absence_observed_epoch": opened["processing_stop_epoch"],
        "observed_epoch": opened["processing_stop_epoch"],
        "status": obs["guard_release_receipt"],
        "errors": [],
        "cloud_self_release_verified": obs["local_wrapper_cloud_release_verified"],
        "provenance": "epochs derived from vendored GUARD_DISPATCH/WORKER_OPENED "
                      "receipts (INTENT/CONTROLLER_FINAL not in evidence)",
    }
    lease = release["absence_observed_epoch"] - release["requested_epoch"]
    active = acceptance["elapsed_seconds"]
    assert sum(row["seconds"] for row in result["rows"]) <= active
    result.update(
        root=packet["runtime"]["root"],
        status_at_provider=acceptance["status"],
        archive=obs["archive"],
        release=release,
        paid_lease_seconds=lease,
        active_worker_seconds=active,
        predecessor_transport_seconds=0,
        time_caps_pass=(lease <= context["lease_seconds"]
                        and active <= context["active_seconds"]),
        unknown_original_g03_g04=plan["unknown_original_g03_g04"],
    )

    out = HERE / "INDEPENDENT_AUDIT.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({key: result[key] for key in (
        "status", "paid_lease_seconds", "active_worker_seconds",
        "time_caps_pass", "full_run_completeness")}))
    return 0 if result["status"] == "CONDITIONAL_ROOT_INDEPENDENTLY_AUDITED" else 2


if __name__ == "__main__":
    sys.exit(main())
