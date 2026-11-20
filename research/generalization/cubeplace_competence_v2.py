"""S2 protocol: C_BASELINE_COMPETENCE_V2 - one factor, one new pool, one small gate.

Purpose (plan 02 section 4 / plan 03 section 13 / plan 04 section 11): CubePlace students have not
demonstrated task competence at this recipe, so before any spatial-method matrix is funded, one
single-factor experiment decides whether the baseline itself can be made competent.

Factor selection follows the plan's rule rather than a preference: A05's installed-library audit
proved a real posterior/prior mismatch, but that defect exists only in the RC1 consistency arms.
Nothing found so far explains why plain BC behaviour students fail the full task, so the allowed
factor is  random ResNet-18 initialisation  versus  a fixed pretrained ResNet-18 visual backbone .
The two candidate factors are never run together, and results never choose which one to run.

CPU-offline tooling. Nothing here trains, collects, renders or launches.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCHEMA = "c-baseline-competence-executable-v2"
PROTOCOL = "C_BASELINE_COMPETENCE_V2"
PARENT_PROTOCOL = "L1_MODEL_MASTER_20260929_V1_EVIDENCE_GATED"
STATUS = "PLANNED_BOUND_NO_LAUNCH"

TASK = "cube_place"
ARMS = ("RANDOM_INIT", "PRETRAINED_INIT")
SEEDS = [886101, 886102]                      # fresh; checked against occupancy at freeze
UPDATES = 10_000
FINAL_STEP_LABEL = "step_010000"
HOME_RESETS_PER_MODEL = 50
MODELS = len(ARMS) * len(SEEDS)               # 4
EPISODES = MODELS * HOME_RESETS_PER_MODEL     # 200 fresh home attempts
PURPOSE = "research"

#: The single registered information disclosure stays exactly as the historical recipe declared it;
#: no additional object or goal ground truth is introduced by this protocol.
INPUT_CONTRACT = "two RGB streams + 6 served joints + the registered goal_reference channel " \
                 "(access recorded as simulator_geometry); unchanged from RC1/C01"
SUCCESS_CONTRACT = ("the full-task predicate unchanged from the frozen lab task spec: lifted once, "
                    "landed inside goal tolerance, released, retracted and stable")

#: Weight identity. Verified locally rather than downloaded: the cached file name carries the
#: sha256 prefix and matches the torchvision model zoo URL for this build.
PRETRAINED_WEIGHT = {
    "torchvision_enum": "ResNet18_Weights.IMAGENET1K_V1",
    "url": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
    "local_path": "C:/Users/28389/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth",
    "bytes": 46_830_571,
    "sha256": "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
    "md5": "e0b1c919e74f9a193d36871d9964bf7d",
    "name_hash_self_consistent": True,
    "download_required": False,
    "project_torch_home_path": "extensions: .runtime/torch/hub/checkpoints/resnet18-f37072fd.pth",
    "provisioning": ("scripts/run.ps1 and the audit wrapper set TORCH_HOME inside the project, so "
                     "torchvision resolves the weight there and would fetch it if absent. The "
                     "verified file is copied from the user cache into the project TORCH_HOME and "
                     "re-hashed; that copy is a local operation, never a network fetch"),
    "incident_20261001": ("the first CPU fixture run did download the 46.8 MB file, because the "
                          "fixture pointed TORCH_HOME at the project while only the user cache had "
                          "the file. Recorded here rather than hidden. The fixture now asserts the "
                          "project copy exists and fails instead of downloading"),
    "licence_metadata": "NOT EXPOSED by the installed torchvision build (meta fields returned "
                        "None), so the licence is recorded as unverified rather than asserted; "
                        "ImageNet-derived weights are typically restricted to non-commercial "
                        "research, which must be confirmed before any release of this artefact",
    "verify_at_load": "recompute sha256 and refuse a mismatch before construction",
}

#: Measured on this machine from the lab's own training receipts, not extrapolated from a plan.
COST_BASIS = {
    "training_seconds_per_model_10000_updates": {
        "observed": [466.515, 490.781, 498.234, 533.266, 567.563, 570.750, 593.172,
                      637.891, 686.062, 711.187],
        "max": 711.187,
        "source": "extensions/manipulation_lab/runs/training/*/progress.json elapsed_seconds "
                  "for COMPLETE 10000-update c01_/d1_pool2_/st_s1_/m1_exp10000_ runs"},
    "evaluation_seconds_per_50_home_resets": {
        "observed": [45.235, 132.359, 157.578, 170.313], "max": 170.313,
        "source": "extensions/manipulation_lab/runs/evaluation/*_home_*/progress.json"},
    "collection_seconds_per_pair_attempt": {"measured": None,
                                            "source": "absent; must be measured by the collector's "
                                                      "own elapsed ledger before the cap is trusted"},
    "overhead_fraction": 0.15,
}
CAP_HOURS = 2.0

#: Data admission. Existing CubePlace demonstrations are already exposed to earlier candidates, so
#: they cannot become a blind set by re-splitting; a new family-disjoint pool is mandatory.
DATA = {
    "pool": "one newly collected, frozen, family-disjoint CubePlace pool, byte-identical for both arms",
    "family_rule": "family = generation queue + base reset seed; a shifted derivative keeps its "
                    "base family; train/validation/test are assigned at family level before frames "
                    "or windows are generated",
    "minimum_base_families": 24,
    "no_expansion_to_500": "the retired 500-episode expansion plan stays retired; this protocol "
                            "does not reopen it",
    "historical_pools": "exposed; reference only, never re-split into a pseudo-blind set",
    "collector": "extensions/manipulation_lab/scripts/rc1_collect_pairs_20260930.py pattern, "
                 "reused through a new home-only cohort entry; the lab's own recorder offers only "
                 "the default and m1_transport profiles",
}

#: Engineering-admission gate, explicitly a new proposal in the plan's own words.
GATE = {
    "each_candidate_seed_min_successes": 10,
    "each_candidate_seed_of": 50,
    "mean_advantage_over_matched_control_min_pp": 10.0,
    "unit": "full-task success rate on fresh home resets",
    "meaning": "engineering admission only: it says the baseline can learn the task at this recipe. "
               "It is not a spatial-generalisation result and not a significance test",
}
VERDICTS = ("BASELINE_QUALIFIED", "BASELINE_NOT_QUALIFIED_CLOSE_VERSION",
            "DATA_INSUFFICIENT", "TECHNICALLY_INADMISSIBLE", "BLOCKED_DEPENDENCY")

#: The one code change this protocol needs, stated before it is made.
REQUIRED_CODE_CHANGE = {
    "file": "extensions/manipulation_lab/src/manipulation_lab/learning.py",
    "finding": "model() hardcodes pretrained_backbone_weights=None at line 116, and "
               "runtime_identity() records initialization "
               "'random_resnet18_random_act_no_download', so the pretrained arm cannot be "
               "expressed today",
    "change": "add one TrainSpec field (pretrained_backbone_weights: str | None = None) with "
              "validation, pass it into ACTConfig, and let runtime_identity report the actual "
              "initialisation instead of the constant string",
    "why_minimal": "the field defaults to None, so the existing RANDOM_INIT recipe and every "
                   "historical behaviour stay byte-identical; only an explicit request changes "
                   "initialisation",
    "identity_consequence": "storage.identity() hashes every file under src/, so this patch makes "
                            "future lab runs compute a new identity. No historical run is resumed "
                            "or rewritten by it, and the original bytes are captured before editing",
    "status": "NOT_APPLIED - deferred until S2 is actually dispatched, so S1's line is untouched",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def estimate() -> dict:
    train_h = MODELS * COST_BASIS["training_seconds_per_model_10000_updates"]["max"] / 3600
    eval_h = MODELS * COST_BASIS["evaluation_seconds_per_50_home_resets"]["max"] / 3600
    subtotal = train_h + eval_h
    total = subtotal * (1 + COST_BASIS["overhead_fraction"])
    return {"models": MODELS, "training_hours": round(train_h, 3),
            "evaluation_hours": round(eval_h, 3), "overhead_fraction": COST_BASIS["overhead_fraction"],
            "projected_active_hours_excluding_collection": round(total, 3),
            "cap_hours": CAP_HOURS,
            "collection_hours": "UNKNOWN - measured per attempt is absent, so the cap cannot be "
                                "certified until the collector's own elapsed ledger is read",
            "time_admissible_pending_collection": total <= CAP_HOURS}


def weight_check() -> dict:
    path = Path(PRETRAINED_WEIGHT["local_path"])
    out = {"expected_sha256": PRETRAINED_WEIGHT["sha256"], "expected_bytes": PRETRAINED_WEIGHT["bytes"],
           "present": path.is_file()}
    if out["present"]:
        actual = sha256(path)
        out["actual_sha256"] = actual
        out["bytes"] = path.stat().st_size
        out["match"] = actual == PRETRAINED_WEIGHT["sha256"] \
            and path.stat().st_size == PRETRAINED_WEIGHT["bytes"]
    else:
        out["match"] = False
        out["consequence"] = ("without a locally verified file this arm needs an explicit download "
                              "authorisation; it is never fetched implicitly")
    return out


def seed_occupancy_check() -> dict:
    """Reject a seed that any structured config or run manifest already uses."""
    keys = ("seed", "optimizer_seeds", "seed_base", "base_seed")
    hits = []

    def visit(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in keys:
                    values = value if isinstance(value, list) else [value]
                    for item in values:
                        if isinstance(item, int) and item in SEEDS:
                            hits.append({"seed": item, "path": path + "." + key})
                visit(value, path + "." + str(key))
        elif isinstance(node, list):
            for index, item in enumerate(node):
                visit(item, f"{path}[{index}]")

    for base in (ROOT / "extensions/manipulation_lab/configs", ROOT / "configs",
                 ROOT / "plans"):
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.json")):
            if path.stat().st_size > 4_000_000:
                continue
            try:
                visit(json.loads(path.read_text(encoding="utf-8-sig")),
                      path.relative_to(ROOT).as_posix())
            except Exception:  # noqa: BLE001
                continue
    return {"seeds": SEEDS, "collisions": hits, "clean": not hits}


def code_change_state() -> dict:
    """Check the required patch on disk instead of trusting a static note."""
    path = ROOT / "extensions/manipulation_lab/src/manipulation_lab/learning.py"
    text = path.read_text(encoding="utf-8-sig") if path.is_file() else ""
    return {"file_present": bool(text),
            "spec_field_present": "pretrained_backbone_weights: str | None = None" in text,
            "validation_present": "must be a torchvision ResNet18 weight name" in text,
            "passed_into_config": "pretrained_backbone_weights=spec.pretrained_backbone_weights" in text,
            "sha256": hashlib.sha256(text.encode()).hexdigest()[:12] if text else None}


def admission() -> dict:
    est = estimate()
    weights = weight_check()
    seeds = seed_occupancy_check()
    patch = code_change_state()
    blockers = []
    if not weights.get("match"):
        blockers.append("pretrained weight file is not locally verified; a download needs explicit "
                        "authorisation")
    if not seeds["clean"]:
        blockers.append(f"seed collision: {seeds['collisions'][:3]}")
    if not est["time_admissible_pending_collection"]:
        blockers.append("projected hours exceed the cap")
    if COST_BASIS["collection_seconds_per_pair_attempt"]["measured"] is None:
        blockers.append("new-cohort collection cost is unmeasured, so the 2 h cap is provisional")
    if not (patch["spec_field_present"] and patch["validation_present"]
            and patch["passed_into_config"]):
        blockers.append(f"required TrainSpec patch incomplete: {patch}")
    blockers.append("no qualified family-disjoint new CubePlace pool exists yet")
    blockers.append("S1 holds the single GPU; this stage must run serially after it")
    return {"schema": "c-baseline-competence-admission-v2", "protocol": PROTOCOL,
            "verdict": "BLOCKED_DEPENDENCY" if blockers else "READY_FOR_AUTHORIZATION",
            "blockers": blockers, "cost": est, "weights": weights, "seed_audit": seeds,
            "required_code_change": REQUIRED_CODE_CHANGE,
            "decided_before_any_result": True,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat()}


def main() -> int:
    out = ROOT / "reports" / "research_audit_20261001" / "rev_001" / "S2_ADMISSION.json"
    report = admission()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                  encoding="utf-8", newline="\n")
    print(json.dumps({"verdict": report["verdict"], "weights_match": report["weights"].get("match"),
                      "seeds_clean": report["seed_audit"]["clean"],
                      "projected_hours_excluding_collection":
                          report["cost"]["projected_active_hours_excluding_collection"],
                      "cap_hours": report["cost"]["cap_hours"],
                      "blockers": len(report["blockers"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
