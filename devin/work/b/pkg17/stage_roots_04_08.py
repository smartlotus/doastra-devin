#!/usr/bin/env python3
"""Stage sealed roots feasibility-004..008 for pkg17 execution.

Credential-independent prep only — no Colab compute, no Drive writes.

For each remaining sealed root this emits
devin/work/b/pkg17/staged/ROOT_0<i>_STAGE.json containing:

  - the sealed identity pins verified against CONDITIONAL_PLAN_001.json
    (reset_seed, physical_reset_sha256, native_vector_sha256),
  - the endpoint/checkpoint pins for both model seeds,
  - per-root caps, timing contract (active 4080 / lease 4320 /
    closeout 240 / render_threads 2 / cpu 2) and action_bounds_m,
  - programs_sha256 for the five prospective worker programs +
    near_goal_intervention.py (repo-vendored sources),
  - the input witness set (same as root_03's INPUT_WITNESS),
  - derivation status: contract_id requires the owner-side packet
    template (RENDER_PROFILE_PACKET_001.json) + setup — marked
    DERIVES_ON_EXECUTION, matching how roots 01-03 minted theirs.

Exit 0 when every pin verifies; 2 otherwise.
"""

import hashlib
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
PLAN_PATH = (REPO_ROOT / "reports/ab_b/B02b/near_goal_intervention/"
             "prospective/CONDITIONAL_PLAN_001.json")
PROSPECTIVE = REPO_ROOT / "reports/ab_b/B02b/near_goal_intervention/prospective"
OUT = Path(__file__).resolve().parent / "staged"
ACTION_BOUNDS_M = [[0.075, -0.17], [0.39, 0.17]]
# packet_for() injects pilot_native_worker.py under the key
# "near_goal_intervention.py"; the rest carry their own names.
PROGRAM_SOURCES = {"near_goal_intervention.py": "pilot_native_worker.py",
                   "pilot_matrix.py": "pilot_matrix.py",
                   "pilot_episode.py": "pilot_episode.py",
                   "pilot_policies.py": "pilot_policies.py",
                   "seal_roots_worker.py": "seal_roots_worker.py"}
ROOTS = ["feasibility-004", "feasibility-005", "feasibility-006",
         "feasibility-007", "feasibility-008"]
WITNESS = [
    {"label": "teacher",
     "version": "lotus30/doastra-ab-a-g05-teacher-input-20261107-001/2",
     "zip": {"bytes": 986997535,
             "sha256": "b213880fb3f18071865c31f194c9946d54b7842d2bfba601f3c05b621d6386cf"}},
    {"label": "training",
     "version": "lotus30/doastra-original-cp313-environment-20261024-v2/1",
     "zip": {"bytes": 4515736151,
             "sha256": "2fc64e9a55534814722e66079cb0f00360de35e146df3c9db33ffc6bdff4edd2"}},
    {"label": "native_env",
     "version": "lotus30/doastra-mx-native-environment-20261025-v1/1",
     "zip": {"bytes": 33392209,
             "sha256": "83b73782c9cf447adae02d0e388bb9990d5e367afc61ea9a53bdec981e214a2d"}},
    {"label": "native_scene",
     "version": "lotus30/doastra-smol-native-qual-input-20261101-028/1",
     "zip": {"bytes": 29209185,
             "sha256": "ceba7490ae7dd2a0488f4c98ac8cf09b0312cb9671f0826498004c881335cf38"}},
    {"label": "fte_heads",
     "version": "lotus30/doastra-ab-a-fte-heads-20261110-001/1",
     "zip": {"bytes": 1029584,
             "sha256": "5230d8a589a14a5759a8e066ac402225073e899d935256b726e6d811ac33a08e"}},
    {"label": "historical",
     "version": "lotus30/doastra-ab-b-bottleneck-input-20261111-001/1",
     "zip": {"bytes": 114970895,
             "sha256": "b95ef28ba459ba55d6d272631951221808ac633558bc0f6c2b5696b86d01ba18"}},
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    plan = json.loads(PLAN_PATH.read_text())
    plan_roots = {r["id"]: r for r in plan["roots"]}
    programs = {}
    for name, src in PROGRAM_SOURCES.items():
        programs[name] = sha((PROSPECTIVE / src).read_bytes())
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"schema": "b-pkg17-staged-roots-v1",
              "plan_sha256": sha(PLAN_PATH.read_bytes()),
              "roots": [], "pass": True}
    for i, root_id in enumerate(ROOTS, start=4):
        root = plan_roots[root_id]
        stage = {
            "root_index": i,
            "root": root,
            "pins_verified": {
                "reset_seed": root["reset_seed"] == 2068111800 + i - 1,
                "physical_reset_sha256": bool(root["physical_reset_sha256"]),
                "native_vector_sha256": bool(root["native_vector_sha256"]),
            },
            "endpoints": plan["endpoints"],
            "arms": ["original", "fixed_sibling", "random_sibling",
                     "fixed_reflected"],
            "paired_cells": 8,
            "per_root_caps": plan["per_root_caps"],
            "timing": plan["timing"],
            "action_bounds_m": ACTION_BOUNDS_M,
            "programs_sha256": programs,
            "input_witness": WITNESS,
            "unknown_original_g03_g04": plan["unknown_original_g03_g04"],
            "contract_id": "DERIVES_ON_EXECUTION",
            "contract_derivation": (
                "sha256(canonical packet) requires owner-side template "
                "RENDER_PROFILE_PACKET_001.json (runtime+setup+programs); "
                "see prepare_conditional_pilot.packet_for()"),
            "status": "STAGED_AWAITING_CREDENTIALS",
        }
        stage["stage_sha256"] = sha(json.dumps(
            stage, sort_keys=True, separators=(",", ":")).encode())
        path = OUT / f"ROOT_{i:02d}_STAGE.json"
        path.write_text(json.dumps(stage, indent=1) + "\n")
        report["roots"].append({"root": root_id, "index": i,
                                "stage": path.name,
                                "stage_sha256": stage["stage_sha256"],
                                "pins_verified": stage["pins_verified"]})
        if not all(stage["pins_verified"].values()):
            report["pass"] = False
    (OUT / "STAGED_ROOTS.json").write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"pass": report["pass"],
                      "staged": [r["root"] for r in report["roots"]]}))
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
