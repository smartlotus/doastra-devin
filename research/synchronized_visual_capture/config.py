"""Explicit fixed-run preparation, identity and authorization checks."""
import hashlib
import json
from pathlib import Path

from research.skill_recovery import common

ROOT = common.ROOT
PLAN = ROOT / "plans/20261016_synchronized_visual_capture"
REPORT = ROOT / "reports/synchronized_visual_capture_20261016"
RUN = ROOT / "runs/synchronized_visual_capture_20261016"
DRAFT, FROZEN = PLAN / "CONTRACT_DRAFT_V4.json", PLAN / "CONTRACT_FROZEN.json"
PRIOR = ROOT / "plans/20261015_privileged_native_cut_feasibility/SYNCHRONIZED_VISUAL_CAPTURE_CONTRACT_DRAFT_V2.json"
LABEL = "同步视觉回放资格"
BATS = [a + LABEL + b + ".bat" for a, b in
        (("发车", ""), ("暂停", ""), ("恢复", ""), ("监控", ""), ("查看", "状态"), ("检查", "准备"))]
CAPS = dict(controls=166, substeps=8300, rendered_pairs=170,
            native_restores=4, backend_initializations=4)
CASES = [dict(key="6101|recovery|2161015004", cut_step=360, controls=130),
         dict(key="6102|recovery|2161015008", cut_step=300, controls=36)]


def digest(c):
    return hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def build():
    p = common.read_json(PRIOR)
    old_path = ROOT / "plans/20261015_privileged_native_cut_feasibility/CONTRACT_FROZEN.json"
    old = common.read_json(old_path)
    if common.read_json(ROOT / old["run"] / "RESULT.json")["status"] != "COMPLETE":
        raise ValueError("closed source required")
    inputs = dict(p["inputs"])
    for name in ("reports/privileged_native_cut_feasibility_20261015/INDEPENDENT_FULL_AUDIT_V2_20261016.json",
                 "plans/20261015_privileged_native_cut_feasibility/SYNCHRONIZED_VISUAL_CAPTURE_CONTRACT_DRAFT_V2.json"):
        inputs[name] = common.sha256_file(ROOT / name)
    names = set(old["sources"])
    names.update(x.relative_to(ROOT).as_posix() for x in Path(__file__).parent.glob("*.py"))
    names.update(BATS + ["operations/synchronized_visual_capture/entry.ps1", "scripts/fte_detach.ps1",
                        "scripts/fte_detached_worker.ps1", "tests/test_synchronized_visual_capture_runtime.py"])
    c = dict(schema="synchronized-visual-capture-v4", status="PREPARED_NOT_AUTHORIZED",
             launch_authorized=False, authorization_source=None, automatic_downstream=False,
             run=RUN.relative_to(ROOT).as_posix(), source_run=old["run"],
             source_cut_run=old["source_run"], source_contract_digest=old["digest"],
             cases=[dict(x, files=y["files"]) for x, y in zip(CASES, p["cases"])],
             caps=CAPS, case_controls={x["key"]: x["controls"] for x in CASES},
             seconds_cap=1200, parity_atol=old["parity_atol"], truth_atol=old["truth_atol"],
             camera_health=old["camera_health"], inputs=inputs,
             sources={name: common.sha256_file(ROOT / name) for name in sorted(names)},
             native_resources=old["native_resources"], independent_states=0, resets=0,
             teacher_queries=0, policy_forwards=0, training_updates=0, trial_controls=0,
             demonstration_admitted=False,
             window_rule="n+2 observations cut-1..cut+n; n+1 native endpoints; input[i:i+2], executed labels[i:i+6]. Genuine prior frame bound to cut, all other frames newly rendered.",
             timing="Charge worker execution and owned cleanup, excluding clean pause/resource queue. Crash wall gap conservatively charged. Time/STOP checked at at-most-six-action checkpoint boundaries; admitted chunk/checkpoint/cleanup may finish after deadline.",
             interruption="No free replay. A ledger batch can reconcile only against the matching complete checkpoint. Unknown physical work refuses resume.",
             quality_scope="Synchronized windows only. First-hit paths cannot pass original stable-hold demonstration gate. No dataset admission or automatic downstream.")
    c["digest"] = digest(c)
    return c


def validate(c, authorized=False):
    if c.get("digest") != digest({k:v for k,v in c.items() if k != "digest"}):
        raise ValueError("contract digest mismatch")
    if (c.get("schema") != "synchronized-visual-capture-v4" or c.get("caps") != CAPS
        or c.get("run") != RUN.relative_to(ROOT).as_posix() or c.get("seconds_cap") != 1200
        or [{k:x[k] for k in ("key", "cut_step", "controls")} for x in c.get("cases", [])] != CASES
        or any(c.get(k) != 0 for k in ("resets","teacher_queries","policy_forwards","training_updates","trial_controls","independent_states"))
        or c.get("automatic_downstream") is not False or c.get("demonstration_admitted") is not False):
        raise ValueError("fixed replay-only scope changed")
    if authorized and (c.get("status") != "FROZEN_AUTHORIZED" or c.get("launch_authorized") is not True
                       or not c.get("authorization_source")):
        raise ValueError("specific synchronized capture human launch instruction required")
    old = common.read_json(ROOT / "plans/20261015_privileged_native_cut_feasibility/CONTRACT_FROZEN.json")
    for name, expected in dict(source_run=old["run"], source_cut_run=old["source_run"],
                               source_contract_digest=old["digest"], native_resources=old["native_resources"],
                               camera_health=old["camera_health"], parity_atol=old["parity_atol"],
                               truth_atol=old["truth_atol"],
                               case_controls={x["key"]:x["controls"] for x in CASES}).items():
        if c.get(name) != expected:
            raise ValueError("source/measurement semantics changed: " + name)
    required = {p.relative_to(ROOT).as_posix() for p in Path(__file__).parent.glob("*.py")}
    required.update(old["sources"])
    required.update(BATS + ["operations/synchronized_visual_capture/entry.ps1", "scripts/fte_detach.ps1",
                            "scripts/fte_detached_worker.ps1", "tests/test_synchronized_visual_capture_runtime.py"])
    if not required <= set(c["sources"]):
        raise ValueError("incomplete source closure")
    if not set(common.read_json(PRIOR)["inputs"]) <= set(c["inputs"]):
        raise ValueError("incomplete source input closure")
    for name,h in {**c["inputs"], **c["sources"]}.items():
        path = (ROOT / name).resolve()
        path.relative_to(ROOT.resolve())
        if common.sha256_file(path) != h:
            raise ValueError("source/input drift: " + name)
    for name,h in c["native_resources"].items():
        if common.sha256_file(Path(name)) != h:
            raise ValueError("read-only native resource changed")
    return c
