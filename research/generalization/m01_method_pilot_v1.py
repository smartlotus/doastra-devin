"""L1_CHUNK_VALIDITY_PILOT_V2 - the S3 (M00/M01) single-candidate method pilot on PushT.

Purpose (plan 03 sections 14-15, plan 04 section 12 P-M): test one candidate - a consistency
regulariser attached to the latent branch the served policy actually uses, with a padding-masked
chunk-validity reduction - against its two matched controls on one newly collected, family-split
paired PushT cohort.

Stage mapping: **S3 = M00/M01**.  ``reports/l1_model_master_20261001/CHAIN_CONTRACT.md`` puts this
stage behind S2's decision file *and* behind S3 admission, and names ``METHOD_NOT_ADMITTED`` a legal
research end state.  This module is written so that end state is reachable today: the paired cohort
and its pair table do not exist yet, the calibration and extra-forward costs have no receipt, and the
difference review is the only new input that could be produced on paper.

CPU-offline tooling.  Nothing here trains, renders, collects, rolls out or launches;
``execution_enabled`` is false in every artifact it writes.  A launch additionally needs the
structured marker named in ``authorization_reference``, an idle GPU and enough disk at dispatch.

Every number below is bound either to a measured receipt on disk or to an explicit pre-results
decision.  None of them is chosen after seeing a result.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCHEMA = "l1-m01-method-pilot-executable-v1"
PROTOCOL = "L1_CHUNK_VALIDITY_PILOT_V2"
PARENT_PROTOCOL = "L1_MODEL_MASTER_20260929_V1_EVIDENCE_GATED"
DECISION_VERSION = "V1_PRE_RESULTS_FROZEN"
STATUS = "EXECUTABLE_BOUND_NO_LAUNCH"

METHOD_MODULE = "research/generalization/deploy_consistency_v1.py"
PROTOCOL_KIND = "single-candidate method development pilot"

# ------------------------------------------------------------------ design ----
COHORT = "queue_m1"                       # one qualified training cohort, newly collected
ARMS = ("PAIRED_BC", "UNIFORM_CONSISTENCY", "VALIDITY_WEIGHTED")
OPTIMIZER_SEEDS = [4431, 4432]            # fresh; re-checked against the structured registry
SEEDS_PER_ARM = len(OPTIMIZER_SEEDS)
ARMS_COUNT = len(ARMS)
MODEL_COUNT = ARMS_COUNT * SEEDS_PER_ARM   # 6 students
CONDITIONS = ("home", "joint_x_m020", "joint_x_p020", "joint_y_m020", "joint_y_p020")
SHIFTED_CONDITIONS = tuple(c for c in CONDITIONS if c != "home")
RESETS_PER_CELL = 50
CELL_COUNT = MODEL_COUNT * len(CONDITIONS)   # 30 cells
EPISODES = CELL_COUNT * RESETS_PER_CELL       # 1,500 attempted resets
FINAL_STEP = 5000
PREFIX_STEP = 100
MIN_VALID_PER_CELL = 40
MAX_STEPS = 1000
SUCCESS_DXY_M = 0.015
SUCCESS_YAW_DEG = 5.0

#: Evaluation reset windows.  One per optimizer seed, shared by all three arms so every contrast is
#: computed on the same reset set (plan 04 section 4).  S1 uses 152000-152199 and the historical
#: lines use 150000-150999, so 153000+ is disjoint from all of them; the check is programmatic.
EVALUATION_WINDOW_BASE = 153000

#: Demonstration collection attempt window for the one cohort (home plus the four shifted cells, so
#: the frozen student-data contract's five-cell train/validation requirement can be met).
COHORT_SEED_WINDOW = [46000, 46079]
ATTEMPTS_PER_COHORT = 80
MIN_QUALIFIED_PER_COHORT = 42
TRAIN_PER_COHORT = 32
VALIDATION_PER_COHORT = 10
SPARE_ATTEMPTS_PER_COHORT = ATTEMPTS_PER_COHORT - MIN_QUALIFIED_PER_COHORT
COHORT_CELLS = ("home", "target_x_m020", "target_x_p020", "target_y_m020", "target_y_p020")
#: Provisional cell mix, mirroring the shape S1 had to adopt for the same contract reason
#: (research/generalization/rc0_replication_v2.py PLAN_SHAPE_DEVIATION).  It is NOT the pairing: the
#: joint-perturbation requirement below is still unresolved, and freeze refuses until the actual
#: collector contract is read rather than assumed.
TRAIN_CELL_COUNTS = {"home": 8, "target_x_m020": 8, "target_x_p020": 8,
                     "target_y_m020": 4, "target_y_p020": 4}
VALIDATION_CELL_COUNTS = {cell: 2 for cell in COHORT_CELLS}

#: The one structural risk this stage inherits, stated before any attempt is spent.
PAIRING_SHAPE_CONSTRAINT = {
    "what_the_frozen_contract_admits": (
        "src/spatial/student_data.py:8,84-86 restricts a training bundle to the five registered "
        "CELLS (home plus the four target_* shifts), requires all five in BOTH the train and the "
        "validation partition, and rejects any seed shared between them"),
    "what_the_method_needs": (
        "paired rows whose two sides differ by a declared perturbation whose registered displacement "
        "is the thing being predicted, drawn from the same shift family the bundle admits "
        "(target_* +/-20 mm, a declared target_translation), split by family so a pair never crosses "
        "the train/validation boundary; evaluation stays joint_* as the question states"),
    "open_question": (
        "resolved by reading the two definitions against each other rather than by assumption: the "
        "registered collector CAN emit paired rows, but only inside spatial.student_data.CELLS "
        "(home + target_*), so joint_* cannot be the training partner without prepare_bundle dropping "
        "it. The shifted partner is target_* and the guard "
        "m01_paired_collect_v1.cohort_plan_problems refuses a plan that tries otherwise."),
    "handling": "freeze still refuses until the pair table comes from real collected rows; the "
                "material is bound by scripts/l1_m01_paired_collect_v1.py --collect then "
                "--bind, never by an invented table",
    "status_at_this_write": "DESIGN_RESOLVED_MATERIAL_PENDING",
}
HOME_SHIFT_RATIO = "40 base reset families, each collected once as home and once as one registered " \
                   "target_* derivative: 40 home : 40 shifted = 80 episodes. The whole family is " \
                   "assigned to one split (families 0-29 train, 30-39 validation) so no pair crosses " \
                   "the train/validation boundary"
COLLECTION_CELL_MIX = {
    "base_reset_families": 40,
    "home_episodes_per_family": 1,
    "shifted_derivatives_per_family": 1,
    "shifted_kinds": ["target_x_m020", "target_x_p020", "target_y_m020", "target_y_p020"],
    "attempt_ceiling": ATTEMPTS_PER_COHORT,
    "rule": "a shifted derivative keeps its base family, so 40 families is 40 independent units and "
            "80 episodes; collecting more derivatives of the same base reset does not add a family",
    "plan_code_disagreement": (
        "the pilot question names joint-shifted PushT and joint_* stays the evaluation condition, "
        "but the training cohort must live in the cells the student bundle accepts "
        "(spatial.student_data.CELLS = home + target_*), which excludes joint_*. Collecting joint_* "
        "as the shifted partner would pay for episodes prepare_bundle then drops, so the pairing "
        "partner is target_* (a declared target_translation) while evaluation stays joint_*. "
        "Recorded rather than silently resolved."),
}

#: Frozen pair-material floors.  Set before any result exists; plan 04 section 12 requires both an
#: ESS necessary condition AND a frozen family-support floor, and forbids inventing a floor that
#: happens to fit.  These numbers are the plan's own shape (25 % ESS) plus a one-pair-per-family
#: minimum over the 40 registered families.
PAIR_FLOORS = {
    "minimum_base_families": 24,
    "minimum_pairs": 24,
    "minimum_family_pairs": 1,
    "minimum_pair_ess_fraction": 0.25,
    "source": "plan 04 section 12 (pair ESS >= 25 % is a necessary condition; the frozen "
              "family-support floor is the binding one)",
}

FAMILY_RULE = ("family_id = cohort + '|' + base reset seed; one base reset is one family, and a "
               "shifted derivative of it keeps the same family, so N symmetric shifts of one reset "
               "are not N independent queues")
SELECTION_RULE = ("order the qualified episodes by sha256(id) ascending, take the first "
                  f"{TRAIN_PER_COHORT} as train and the next {VALIDATION_PER_COHORT} as validation; "
                  "the remainder stays collected-but-unused and is recorded, never folded into train")

LAMBDA = 1.0
ACTION_REPRESENTATION = "ABS"
TAU_FLOOR_M = 1e-3
#: The legal, first-class end state of this stage.  Import-shared with the method module so a single
#: string names it everywhere; a missing pair table or an uncertifiable budget reaches it directly.
METHOD_NOT_ADMITTED = "METHOD_NOT_ADMITTED"
METHOD_ADMITTED = "METHOD_ADMITTED"
TAU_NOTE = ("tau is the pre-registered median expert chunk physical residual over the cohort's train "
            "families, floored at 1e-3 m.  RC1's calibrated 7.52 mm is NOT transferable (plan 04 "
            "section 7.3).")

#: Occupied seed ranges read from structured sources, not from prose.  Anything reserved that touches
#: one of these is fatal at freeze time.
OCCUPIED_SEED_RANGES = [
    {"range": [4401, 4409], "source": "configs/generalization/l1_visual_shift_v1.json / v3"},
    {"range": [4411, 4412], "source": "configs/generalization/l1_rc0_v1.json (RC0, executed)"},
    {"range": [4421, 4422], "source": "research/generalization/rc0_replication_v2.py (S1, RUNNING)"},
    {"range": [42001, 42100], "source": "student campaign demonstration seeds"},
    {"range": [43000, 43039], "source": "S1 cohort queue_a seed window"},
    {"range": [43100, 43139], "source": "S1 cohort queue_b seed window"},
    {"range": [150000, 150999], "source": "V1/V3/RC0-era evaluation windows"},
    {"range": [152000, 152199], "source": "S1 replication evaluation windows (running)"},
    {"range": [885001, 885002], "source": "RC1 lab optimizer seeds (closed negative)"},
    {"range": [886101, 886102], "source": "research/generalization/cubeplace_competence_v2.py (S2)"},
    {"range": [893000, 893024], "source": "RC1 lab reset base (closed negative)"},
]

# ------------------------------------------------------------------ cost ------
#: Cost is read from measured receipts at admission time; nothing here is extrapolated from a plan.
COST_LEDGER = "reports/l1_model_master_20260929/m04_decision/COST_LEDGER.json"
EXPERT_RECEIPT = ("runs/expert_smoke_d971eedeb2f3490eb286da600f003292/elapsed.json "
                  "(4 attempted, 4 accepted, 24.891 s)")
EXPERT_RECEIPT_ATTEMPTS = 4
CAP_HOURS = 8.0
OVERHEAD_FRACTION = 0.15

BUDGET_AUTHORIZATION = {
    "proposed_cap_hours": 8.0,
    "bound_cap_hours": CAP_HOURS,
    "source": "plan 04 section 12 P-M, '8 active hours, including paired collection, calibration, "
              "extra forward, training, evaluation and recovery'",
    "s1_revision_does_not_transfer": ("the user's 15 h revision on 2026-10-01 was recorded for S1 "
                                      "(`LAUNCH_AUTHORIZATION_RC0_REPLICATION_V2.json`); a cap is a "
                                      "per-stage decision and is never inherited across stages"),
    "decided_before_any_result": True,
    "owner_authorization": "NOT_GRANTED - this stage needs its own explicit instruction",
    "certified": False,
    "blocking_cost_inputs": ["pairing_calibration_seconds", "deployment_extra_forward_seconds",
                             "paired_expert_attempt_seconds"],
    "what_a_result_must_not_change": ["arms", "lambda", "optimizer seeds", "resets per cell",
                                      "final step", "gate thresholds", "family rule",
                                      "checkpoint retention policy"],
}

DISK_BYTES_PER_MODEL_FULL_RETENTION = 3.7e9
DISK_BYTES_PER_MODEL_FINAL_ONLY = 6.2e8
MIN_FREE_DISK_BYTES = 16_000_000_000

RETENTION = {
    "policy": "final_only_after_verification",
    "keeps": ["checkpoints/step_005000", "train_state.json", "terminal.json", "logs"],
    "removes": ["intermediate step_* checkpoints of the SAME new run, after the final checkpoint "
                "exists and its recorded checksum verifies"],
    "historical_runs_touched": False,
    "ledger": "checkpoint_retention.jsonl (one row per deleted path with its byte size)",
    "rng_neutrality_evidence": ("student_contract_v3.py validation_l1 preserve_rng=True restores the "
                                "RNG around every save-time validation pass, so checkpoint cadence "
                                "and retention cannot alter the optimizer or sample stream"),
    "peak_disk_bytes_estimate": int(2 * DISK_BYTES_PER_MODEL_FULL_RETENTION),
    "implementation": "scripts/l1_m01_method_pilot_v1_train.py:retention_prune, mirroring "
                      "scripts/l1_rc0_replication_v2_train.py:retention_prune",
    "reason": "six students at full retention exceed the free space on C:, so intermediates are "
              "pruned only after the final checkpoint verifies",
}

# ------------------------------------------------------------------- gate -----
GATE = {
    "treatment_arm": "VALIDITY_WEIGHTED",
    "control_arms": ["PAIRED_BC", "UNIFORM_CONSISTENCY"],
    "mean_dG_min_pp_vs_each_control": 5.0,
    "require_each_seed_dG_positive_vs_each_control": True,
    "mean_dH_min_pp_vs_each_control": 0.0,
    "min_common_valid_per_cell": MIN_VALID_PER_CELL,
    "cap_hours": CAP_HOURS,
    "unit": "percentage points; per model per condition first, then equal weight over the four "
            "shifted conditions, then over the two optimizer seeds",
    "independent_units": "the cohort is the only independent data queue; optimizer seeds are "
                         "repeated fits, and the 50 resets inside a cell are not independent "
                         "replications (plan 04 section 4)",
    "meaning": "an investment decision gate, not a significance test; passing it licenses a "
               "development signal only, never a method confirmation (plan 03 section 14)",
    "on_failure": "close this method version; no extra seed, no lambda search, no re-weighting, no "
                  "changed endpoint",
}
VERDICTS = ("METHOD_ADMITTED", "METHOD_NOT_ADMITTED", "POSITIVE_DEV_SIGNAL",
            "CLOSE_METHOD_AT_THIS_VERSION", "OBSERVED_HOME_TRADEOFF", "DATA_INSUFFICIENT",
            "TECHNICALLY_INADMISSIBLE", "NOT_DISTINCT_CLASSIFY_AS_BASELINE")

# --------------------------------------------------------------- locations ----
AUTH_MARKER = "reports/l1_m00_admission_20261001/LAUNCH_AUTHORIZATION_M01_METHOD_PILOT.json"
ADMISSION_DIR = "reports/l1_m00_admission_20261001"
DIFFERENCE_REVIEW = f"{ADMISSION_DIR}/M00_DIFFERENCE_REVIEW.md"
COHORT_ROOT_TEMPLATE = "runs/l1_m01_method_pilot_cohort_" + COHORT
RUN_ROOT_TEMPLATE = "runs/l1_m01_method_pilot_{digest12}"
PAIR_TABLE_PATH = f"reports/l1_m00_admission_20261001/PAIR_TABLE_{COHORT}.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


# --------------------------------------------------------- measured receipts --
def measured_training_and_evaluation_seconds() -> dict:
    """Per-model training and per-cell evaluation seconds, straight from the RC0 ledger."""
    path = ROOT / COST_LEDGER
    if not path.is_file():
        raise FileNotFoundError(f"the measured cost ledger is absent: {path}")
    ledger = read_json(path)
    by = {"training": [], "evaluation": []}
    for unit in ledger["units"]:
        kind = unit.get("kind")
        seconds = unit.get("elapsed_seconds")
        if kind in by and isinstance(seconds, (int, float)) and seconds > 0:
            by[kind].append(float(seconds))
    if len(by["training"]) < 2 or len(by["evaluation"]) < 2:
        raise ValueError("the ledger does not carry enough measured units to bound a cost")
    return {
        "training_seconds_per_model": {"min": min(by["training"]), "max": max(by["training"]),
                                       "n_units": len(by["training"]), "source": COST_LEDGER},
        "evaluation_seconds_per_cell": {"min": min(by["evaluation"]), "max": max(by["evaluation"]),
                                        "n_units": len(by["evaluation"]), "source": COST_LEDGER},
        "ledger_protocol": ledger.get("protocol"),
        "ledger_total_recorded_hours": ledger.get("total_recorded_hours"),
    }


def measured_expert_attempt_seconds() -> dict:
    """Per-attempt collection cost from the expert-smoke receipt.  Fails closed if it is absent."""
    path = ROOT / EXPERT_RECEIPT.split(" ")[0]
    if not path.is_file():
        raise FileNotFoundError(f"the expert collection receipt is absent: {path}")
    seconds = float(read_json(path)["seconds"])
    return {"measured": seconds / EXPERT_RECEIPT_ATTEMPTS, "total_seconds": seconds,
            "attempts": EXPERT_RECEIPT_ATTEMPTS, "source": EXPERT_RECEIPT,
            "scope_limit": ("this is a home-cell simulation-expert attempt on PushT; a paired "
                            "collection attempt spends one base reset plus one registered shifted "
                            "derivative, so it is a LOWER bound and the calibration step that turns "
                            "it into a pair row has no receipt at all")}


def estimate(cfg=None) -> dict:
    """The pre-results resource model: measured inputs only, unmeasured inputs as UNKNOWN."""
    basis = measured_training_and_evaluation_seconds()
    expert = measured_expert_attempt_seconds()
    train_h = MODEL_COUNT * basis["training_seconds_per_model"]["max"] / 3600
    eval_h = CELL_COUNT * basis["evaluation_seconds_per_cell"]["max"] / 3600
    collect_h = ATTEMPTS_PER_COHORT * expert["measured"] / 3600
    known = train_h + eval_h + collect_h
    total = known * (1 + OVERHEAD_FRACTION)
    return {
        "arithmetic": {
            "training": f"{MODEL_COUNT} students x {basis['training_seconds_per_model']['max']:.3f} "
                        f"s = {train_h * 3600:.1f} s = {train_h:.3f} h",
            "evaluation": f"{CELL_COUNT} cells x {basis['evaluation_seconds_per_cell']['max']:.3f} s "
                          f"= {eval_h * 3600:.1f} s = {eval_h:.3f} h",
            "paired_collection": f"{ATTEMPTS_PER_COHORT} attempts x {expert['measured']:.5f} s = "
                                 f"{collect_h * 3600:.1f} s = {collect_h:.3f} h",
            "overhead": f"x(1 + {OVERHEAD_FRACTION}) on the measured subtotal",
        },
        "training_hours": round(train_h, 3), "evaluation_hours": round(eval_h, 3),
        "paired_collection_hours": round(collect_h, 3),
        "overhead_fraction": OVERHEAD_FRACTION,
        "measured_subtotal_hours": round(known, 3),
        "projected_active_hours_known_inputs": round(total, 3),
        "cap_hours": CAP_HOURS,
        "time_admissible_on_known_inputs": total <= CAP_HOURS,
        "unmeasured_inputs": {
            "pairing_calibration_seconds": {"value": None,
                                            "reason": "no receipt exists for computing the expert "
                                                      "chunk physical residual over a cohort"},
            "deployment_extra_forward_seconds_per_update": {"value": None,
                                                             "reason": "the deployment-branch forward "
                                                                       "is one extra differentiable "
                                                                       "forward per micro-batch; its "
                                                                       "cost has never been measured "
                                                                       "on this device"},
            "paired_expert_attempt_seconds": {"value": None,
                                              "reason": "only a home-only single-episode attempt has "
                                                        "been measured"},
        },
        "certified": False,
        "certification_rule": ("an unmeasured cost input blocks certification; the charged timing "
                               f"prefix ({PREFIX_STEP} updates inside its own {FINAL_STEP}-update "
                               "schedule, with and without the regulariser) is the intended probe, "
                               "and it may not be skipped because the projected hours already fit"),
        "headroom_hours_if_probe_agrees": round(CAP_HOURS - total, 3),
        "disk": {"bytes_per_model_full_retention": DISK_BYTES_PER_MODEL_FULL_RETENTION,
                 "bytes_per_model_final_only": DISK_BYTES_PER_MODEL_FINAL_ONLY,
                 "peak_bytes_if_serial_final_only": int(2 * DISK_BYTES_PER_MODEL_FULL_RETENTION),
                 "minimum_free_bytes": MIN_FREE_DISK_BYTES,
                 "retention_policy": RETENTION["policy"]},
    }


# ------------------------------------------------------------- seed audit ----
def cohort_windows():
    windows, cursor = [], EVALUATION_WINDOW_BASE
    for seed in OPTIMIZER_SEEDS:
        windows.append({"optimizer_seed": seed, "seed_base": cursor, "count": RESETS_PER_CELL})
        cursor += RESETS_PER_CELL
    return windows


def reserved_ranges():
    ranges = [(min(OPTIMIZER_SEEDS), max(OPTIMIZER_SEEDS))]
    ranges += [(w["seed_base"], w["seed_base"] + w["count"] - 1) for w in cohort_windows()]
    ranges.append((COHORT_SEED_WINDOW[0], COHORT_SEED_WINDOW[1]))
    return ranges


def scan_structured_seeds(roots=None):
    """Re-read structured seed fields from configs, plans, run manifests and reports at freeze time."""
    keys = ("seed", "optimizer_seeds", "seed_base", "base_seed", "reset_seed")
    occupied = []

    def visit(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in keys:
                    if isinstance(value, list):
                        occupied.extend((int(v), f"{path}.{key}") for v in value
                                        if isinstance(v, int))
                    elif isinstance(value, int):
                        occupied.append((value, f"{path}.{key}"))
                visit(value, f"{path}.{key}")
        elif isinstance(node, list):
            for index, item in enumerate(node):
                visit(item, f"{path}[{index}]")

    roots = roots or [ROOT / "configs", ROOT / "plans", ROOT / "reports",
                      ROOT / "extensions/manipulation_lab/configs"]
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.json")):
            if path.stat().st_size > 8_000_000:
                continue
            try:
                visit(read_json(path), path.relative_to(ROOT).as_posix())
            except (json.JSONDecodeError, UnicodeDecodeError, OSError):
                continue
    return occupied


def overlap_report():
    """Any reserved range touching an occupied range or another reserved range is fatal."""
    occupied = []
    for entry in OCCUPIED_SEED_RANGES:
        lo, hi = entry["range"]
        for start, end in reserved_ranges():
            if max(lo, start) <= min(hi, end):
                occupied.append({"reserved": [start, end], "occupied": [lo, hi],
                                 "source": entry["source"]})
    ranges = reserved_ranges()
    self_collision = [[list(ranges[i]), list(ranges[j])]
                      for i in range(len(ranges)) for j in range(i + 1, len(ranges))
                      if max(ranges[i][0], ranges[j][0]) <= min(ranges[i][1], ranges[j][1])]
    scanned = scan_structured_seeds()
    hits = sorted({(value, path) for value, path in scanned
                   for start, end in reserved_ranges() if start <= value <= end})
    return {"reserved": [list(r) for r in ranges],
            "occupied_violations": occupied, "self_collisions": self_collision,
            "structured_scan_hits": [{"seed": v, "path": p} for v, p in hits][:20],
            "structured_scan_entries": len(scanned),
            "clean": not occupied and not self_collision}


# ------------------------------------------------------- difference review ----
VERDICT_LINE = re.compile(r"^novelty_verdict\s*:\s*([A-Z_]+)\s*$", re.MULTILINE)


def difference_review_state() -> dict:
    """Read M00's written difference review, including its single verdict line.

    The plan forbids forcing a method claim, so a review that concludes
    ``NOT_DISTINCT_CLASSIFY_AS_BASELINE`` is not a detail to argue past - it ends the candidate.
    """
    path = ROOT / DIFFERENCE_REVIEW
    out = {"path": DIFFERENCE_REVIEW, "present": path.is_file(), "verdict": None,
           "n_citations": 0, "readable": False}
    if not out["present"]:
        out["consequence"] = "M00 has no written difference review, so the candidate is unadmitted"
        return out
    text = path.read_text(encoding="utf-8")
    out["readable"] = True
    out["bytes"] = len(text.encode())
    match = VERDICT_LINE.search(text)
    out["verdict"] = match.group(1) if match else "MALFORMED_NO_VERDICT_LINE"
    out["n_citations"] = len(re.findall(r"https?://[^\s)\]]+", text))
    out["distinct"] = out["verdict"] == "DISTINCT_METHOD_CANDIDATE"
    if not out["distinct"]:
        out["consequence"] = ("the review does not license a method paper; plan 03 section 14 "
                              "requires classifying the candidate as baseline or replication "
                              "instead of forcing a method claim")
    return out


# -------------------------------------------------------------- pair material --
def pair_material_state(bundle=None, pair_table=None) -> dict:
    """Ask the method module whether the paired cohort is sufficient.  Absent material is a state."""
    from research.generalization import deploy_consistency_v1 as method

    out = {"cohort_bundle_present": False, "pair_table_present": False, "verdict": None,
           "failures": [], "material": None, "tau": None}
    bundle_path = ROOT / bundle if bundle else None
    table_path = ROOT / pair_table if pair_table else None
    if bundle_path is not None and bundle_path.is_file():
        out["cohort_bundle_present"] = True
    if table_path is not None and table_path.is_file():
        out["pair_table_present"] = True
    if not out["pair_table_present"]:
        out["verdict"] = method.METHOD_NOT_ADMITTED
        out["failures"] = [f"no frozen pair table at {PAIR_TABLE_PATH}: pairing sufficiency cannot "
                           "be measured before the cohort exists, and the plan forbids admitting a "
                           "pilot on material described as 'to be obtained'"]
        return out
    table = method.load_pair_table(table_path)
    tau = method.calibrate_tau(table, floor=TAU_FLOOR_M)
    material = method.pair_material_report(
        table, tau=tau["tau_m"],
        **{key: value for key, value in PAIR_FLOORS.items()
           if key != "source"})
    out["tau"] = tau
    out["material"] = material
    out["verdict"] = "SUFFICIENT" if material["verdict"] == "SUFFICIENT" \
        else method.METHOD_NOT_ADMITTED
    out["failures"] = list(material["failures"])
    return out


# ------------------------------------------------------------------ config ----
def build_config():
    basis = measured_training_and_evaluation_seconds()
    est = estimate()
    return {
        "schema": SCHEMA, "protocol": PROTOCOL, "protocol_id": PROTOCOL,
        "parent_protocol_id": PARENT_PROTOCOL, "decision_version": DECISION_VERSION,
        "status": STATUS, "execution_enabled": False, "created_at_utc": now_utc(),
        "research_track": "L1 long-term track; S3 = plan 03 sections 14-15, the single-candidate "
                          "method development pilot",
        "question": "Does a consistency regulariser attached to the latent branch the served policy "
                    "actually uses, under a padding-masked chunk-validity reduction and matched "
                    "paired exposure, beat both of its matched controls on joint-shifted PushT?",
        "method": {
            "module": METHOD_MODULE,
            "loss_identity": "chunk-validity-consistency-v2",
            "branch_identity": "act-prior-zero-latent-v1",
            "mask_identity": "two-sided-pad-intersection-v1",
            "schedule_identity": "shared-batch-schedule-v1",
            "integration": "the build_model injectable of research/generalization/"
                           "student_contract_v3.py plus an instance-level forward binding; no "
                           "frozen module is edited",
            "action_representation": ACTION_REPRESENTATION,
            "lambda": LAMBDA, "lambda_rule": "fixed at 1.0, no search; a failed CPU numerical-scale "
                                             "admission stops the design",
            "tau_rule": TAU_NOTE,
            "arms_differ_only_in": "the sampling/weighting of the paired material; frames, schedule, "
                                   "lambda and branch definition are shared",
            "extra_forward_rows_per_micro_batch": {"PAIRED_BC": 0, "UNIFORM_CONSISTENCY": 2,
                                                   "VALIDITY_WEIGHTED": 2},
            "closed_negative_it_repairs": {
                "protocol": "L1_RC1_LOCAL_CONSISTENCY_PILOT_V1",
                "task_line": "CubePlace (a register entry naming RC1 as PushT is wrong)",
                "what_was_learned": "tau 7.52 mm pairing calibration, lambda 3.0 for the weighted "
                                    "arm (so weight and strength moved together), 12 students to "
                                    "step_005000, 1,500 planned / 1,493 observed spatial episodes, "
                                    "the gate not passed, weighted 7.25 pp BEHIND BC; and, from the "
                                    "installed-bytes audit, that the regulariser constrained the "
                                    "posterior branch serving never uses",
                "status": "CLOSE_CANDIDATE_NEGATIVE_RESULT - not re-run, not re-tuned, not reused "
                          "as a result for this candidate",
                "sources": ["extensions/manipulation_lab/reports/rc1_pilot_decision_20260930/"
                            "CLAIM_LEDGER.md",
                            "reports/research_audit_20261001/rev_001/RC1_CORRECTION.md",
                            "reports/research_audit_20261001/rev_001/"
                            "LATENT_PATH_INSTALLED_AUDIT.json"]},
        },
        "primary_estimand": {
            "dG_per_seed": "equal-weight mean over the four shifted conditions of (p_treatment - "
                           "p_control) for that optimizer seed",
            "primary": "equal weight over the two optimizer seeds; the cohort is one data queue",
            "home_guard_dH": "the same pooling applied to the home condition",
            "pooling_rule": "per model per condition first; a condition with a reduced eligible "
                            "denominator keeps its own denominator and is not silently down-weighted",
            "unit": "percentage points",
            "matching": "all three arms of one seed share one reset window, so contrasts are paired "
                        "on identical resets"},
        "success_predicate": {"max_dxy_m": SUCCESS_DXY_M, "max_yaw_error_deg": SUCCESS_YAW_DEG,
                              "max_steps": MAX_STEPS,
                              "note": "the registered PushT predicate, unchanged from RC0 and S1"},
        "arms": list(ARMS), "cohort": COHORT, "optimizer_seeds": list(OPTIMIZER_SEEDS),
        "counts": {"models": MODEL_COUNT, "cells": CELL_COUNT, "attempted_episodes": EPISODES,
                   "resets_per_cell": RESETS_PER_CELL, "final_step": FINAL_STEP},
        "data": {
            "cohort_to_be_collected": {
                "cohort": COHORT, "attempt_ceiling": ATTEMPTS_PER_COHORT,
                "qualification_floor": MIN_QUALIFIED_PER_COHORT,
                "train": TRAIN_PER_COHORT, "validation": VALIDATION_PER_COHORT,
                "train_cell_counts": dict(TRAIN_CELL_COUNTS),
                "validation_cell_counts": dict(VALIDATION_CELL_COUNTS),
                "spare_attempts": SPARE_ATTEMPTS_PER_COHORT,
                "home_shift_ratio": HOME_SHIFT_RATIO, "cell_mix": COLLECTION_CELL_MIX,
                "seed_window": list(COHORT_SEED_WINDOW), "cells": list(COHORT_CELLS),
                "run_root": COHORT_ROOT_TEMPLATE},
            "pairing_shape_constraint": dict(PAIRING_SHAPE_CONSTRAINT),
            "pair_table_path": PAIR_TABLE_PATH,
            "pair_floors": dict(PAIR_FLOORS),
            "collection_source": "simulation_expert",
            "family_rule": FAMILY_RULE, "selection_rule": SELECTION_RULE,
            "split_discipline": "train/validation/test assignment happens at FAMILY level before any "
                                "frame or window is generated; tau and the pair weights may only "
                                "touch train families",
            "bundle_abs": "UNBOUND_UNTIL_COLLECTED",
            "bundle_sha256": "",
            "pair_table_sha256": "",
            "deployment_input_whitelist": "two RGB streams (224x224) plus five served joint angles; "
                                          "no object or goal ground truth may enter the policy "
                                          "input, and expert-only truth may not be promoted to a "
                                          "deployment input by being used in training",
            "insufficient_data_terminal": "DATA_INSUFFICIENT",
            "method_terminal": "METHOD_NOT_ADMITTED"},
        "training": {"contract_version": "student-contract-v3", "final_step": FINAL_STEP,
                     "prefix_step": PREFIX_STEP,
                     "checkpoint_selection": "final_step_005000, never validation-best",
                     "microbatch": 4, "accumulate": 4, "warmup": 500, "lr": 1e-4,
                     "augmentation": "the V3 visual-shift augmentation as a common background recipe, "
                                     "derived per (protocol_digest, arm, optimizer_seed) exactly as "
                                     "RC0 and S1 did; the consistency term re-fetches BOTH sides of a "
                                     "pair un-augmented so no pair is confounded by a training-only "
                                     "visual difference",
                     "shared_stream_requirement": "all three arms consume one replayable batch "
                                                  "schedule; the arm name is not an input to the "
                                                  "draw, and lambda=0 never switches the data stream",
                     "pause_resume_contract": "project-root STOP plus an elapsed cap through the "
                                              "frozen trainer; resume replays the same stream",
                     "checkpoint_retention": RETENTION,
                     "no_frozen_file_modified": True},
        "evaluation": {"conditions": list(CONDITIONS), "resets_per_cell": RESETS_PER_CELL,
                       "windows": cohort_windows(), "windows_shared_across_arms": True,
                       "inference_seed_rule": "1000000 + reset_seed",
                       "minimum_valid_per_cell": MIN_VALID_PER_CELL,
                       "initial_success_exclusion": "pre-policy geometric rule (dxy <= 0.015 m and "
                                                    "yaw <= 5 deg at reset), identical in all arms",
                       "max_steps": MAX_STEPS,
                       "episode_categories": "PLANNED = COMPLETED_ELIGIBLE + EXCLUDED_PREPOLICY + "
                                             "TECHNICAL_FAILURE + INCOMPLETE_BUDGET_OR_PAUSE + "
                                             "NOT_STARTED; a missing episode is never a policy "
                                             "failure"},
        "serialisation": {"gpu": "one job at a time, one arm after another",
                          "reason": "single 8 GB device; GPU and rendering stay serial, and S1 owns "
                                    "the device until it completes or halts"},
        "budget": {"cost_basis_read_at_build": basis, "estimate": est,
                   "total_active_hours_cap": CAP_HOURS,
                   "owner_budget_decision": BUDGET_AUTHORIZATION,
                   "cost_counting_rule": "active seconds per job from the trainer and eval ledgers, "
                                         "plus collection, calibration, extra-forward, load, save "
                                         "and recovery recorded separately; a missing record is "
                                         "UNKNOWN and blocks certification, never zero",
                   "disk_gate": {"minimum_free_bytes": MIN_FREE_DISK_BYTES,
                                 "checked_at": "dispatch time, re-measured immediately before any "
                                               "launch; a shortfall blocks rather than deleting "
                                               "historical evidence"},
                   "no_extension_rule": "an exhausted budget identity is never resumed with more "
                                        "time; retries reuse the original identity and remaining "
                                        "budget only"},
        "gate": dict(GATE), "verdicts": list(VERDICTS),
        "seed_audit": {"status": "REQUIRED_AT_FREEZE",
                       "reserved_ranges": [list(r) for r in reserved_ranges()],
                       "occupied_ranges_declared": OCCUPIED_SEED_RANGES,
                       "evaluation_windows": [[w["seed_base"], w["seed_base"] + w["count"] - 1]
                                              for w in cohort_windows()]},
        "chain_position": {
            "stage": "S3", "plan_sections": ["03 section 14", "03 section 15", "04 section 12"],
            "entry_conditions": ["S1 complete or halted with its analysis written",
                                 "S2 decision file written",
                                 "corrected deployment-branch implementation with passing CPU tests",
                                 "A07 semantics tests passing",
                                 "written literature-difference review with a distinct verdict",
                                 "a qualified paired cohort with sufficient pair material",
                                 "a certified budget and a new explicit authorization"],
            "terminates_legally_as": "METHOD_NOT_ADMITTED"},
        "authorization_reference": {"marker": AUTH_MARKER,
                                    "required_fields": ["schema", "execution_enabled=true",
                                                        "authorized_by_user", "authorized_actions",
                                                        "protocol_digest12", "cap_hours", "run"],
                                    "note": "absent until the user writes it; every driver refuses "
                                            "to dispatch without it, and no S1 or RC0 marker may be "
                                            "reused for this stage"},
        "evidence_directory": ADMISSION_DIR,
        "source_closure": {"file_count": None, "closure_sha256": None},
    }


def source_hashes():
    """Explicit closure over what this pilot's execution actually depends on.

    It re-globs the frozen sets on purpose: the resulting closure is stored inside the config before
    the digest is taken, so a later dispatch reads the stored snapshot instead of re-globbing a tree
    that other stages are still editing.
    """
    patterns = ["scripts/l1_rc0_train.py", "scripts/l1_rc0_eval.py",
                "scripts/l1_m01_method_pilot_*.py", "scripts/run.ps1",
                "research/generalization/deploy_consistency_v1.py",
                "research/generalization/m01_method_pilot_v1.py",
                "research/generalization/student_contract_v3.py",
                "research/generalization/execution_control.py",
                "research/generalization/visual_shift_training.py",
                "src/spatial/student_train.py", "src/spatial/student_data.py",
                "src/spatial/workflow.py", "src/spatial/core.py", "src/spatial/backend.py",
                "src/spatial/runtime.py"]
    files = {}
    for pattern in patterns:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file():
                files[path.relative_to(ROOT).as_posix()] = sha256(path)
    return files


def validate(cfg):
    """Fail closed on any unbound, drifted or colliding field before a launch can be produced."""
    errors = []
    if cfg["schema"] != SCHEMA or cfg["status"] != STATUS:
        errors.append("protocol identity mismatch")
    if cfg["execution_enabled"] is not False:
        errors.append("this protocol never enables execution by itself")
    if len(cfg["arms"]) != 3 or list(cfg["arms"]) != list(ARMS):
        errors.append("the three mandated arms drifted")
    if sorted(cfg["optimizer_seeds"]) != sorted(OPTIMIZER_SEEDS):
        errors.append("optimizer seeds drifted")
    if cfg["method"]["lambda"] != LAMBDA:
        errors.append("lambda drifted from its frozen value")
    if cfg["method"]["branch_identity"] != "act-prior-zero-latent-v1":
        errors.append("the constrained branch identity drifted")
    if len(cfg["evaluation"]["conditions"]) != 5:
        errors.append("evaluation condition structure drifted")
    if cfg["counts"]["models"] != MODEL_COUNT or cfg["counts"]["cells"] != CELL_COUNT \
            or cfg["counts"]["attempted_episodes"] != EPISODES:
        errors.append("model/cell/episode count drift")
    windows = cfg["evaluation"]["windows"]
    if len(windows) != len(OPTIMIZER_SEEDS):
        errors.append("one evaluation window per optimizer seed required")
    for i in range(len(windows)):
        for j in range(i + 1, len(windows)):
            a, b = windows[i], windows[j]
            if max(a["seed_base"], b["seed_base"]) \
                    <= min(a["seed_base"] + a["count"] - 1, b["seed_base"] + b["count"] - 1):
                errors.append(f"evaluation windows overlap: {a['seed_base']}, {b['seed_base']}")
    overlaps = overlap_report()
    if not overlaps["clean"]:
        errors.append(f"seed collision: {overlaps['occupied_violations'][:3]} "
                      f"{overlaps['self_collisions'][:3]}")
    if cfg["gate"] != dict(GATE):
        errors.append("investment gate drifted after freeze")
    if cfg["data"]["pair_table_path"] != PAIR_TABLE_PATH:
        errors.append("pair table path drifted")
    entry = cfg["data"]["cohort_to_be_collected"]
    if sum(entry["train_cell_counts"].values()) != entry["train"]:
        errors.append("train cell counts do not sum to the train allocation")
    if sum(entry["validation_cell_counts"].values()) != entry["validation"]:
        errors.append("validation cell counts do not sum to the validation allocation")
    if set(entry["train_cell_counts"]) != set(COHORT_CELLS) \
            or set(entry["validation_cell_counts"]) != set(COHORT_CELLS):
        errors.append("the student-data contract requires all five registered CELLS in both "
                      "partitions")
    if entry["attempt_ceiling"] < entry["qualification_floor"]:
        errors.append("attempt ceiling below qualification floor")
    lo, hi = entry["seed_window"]
    for other in OCCUPIED_SEED_RANGES:
        olo, ohi = other["range"]
        if max(lo, olo) <= min(hi, ohi):
            errors.append(f"cohort seed window {entry['seed_window']} collides with "
                          f"{olo}-{ohi} from {other['source']}")
    if cfg["budget"]["estimate"]["time_admissible_on_known_inputs"] is False:
        errors.append(f"projected {cfg['budget']['estimate']['projected_active_hours_known_inputs']} "
                      f"h already exceeds the {cfg['budget']['estimate']['cap_hours']} h cap")
    if cfg["budget"]["estimate"]["certified"] is not False:
        errors.append("the cost estimate may not claim certification while inputs are unmeasured")
    return errors


def canonical_run_root(digest_value):
    return ROOT / RUN_ROOT_TEMPLATE.format(digest12=digest_value[:12])


def protocol_digest(cfg):
    # `_bound_tau` and `_bound_pair_material` decide what trains, so they belong inside the identity;
    # `_freeze_path` is the lone exclusion because load_frozen attaches it after verifying the file.
    payload = json.dumps({k: v for k, v in cfg.items() if k != "_freeze_path"},
                         sort_keys=True, ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()


def freeze(run_root=None, cfg=None, extra_checks=None):
    """Write FREEZE.json.  The digest is taken once, after every mutation, and names the run root."""
    cfg = cfg or build_config()
    errors = validate(cfg)
    if errors:
        raise ValueError("protocol is not admissible: " + "; ".join(errors))
    material = pair_material_state(cfg["data"].get("bundle_abs"), cfg["data"]["pair_table_path"])
    if material["verdict"] != "SUFFICIENT":
        raise ValueError(f"{METHOD_NOT_ADMITTED}: {material['failures']}")
    review = difference_review_state()
    if not review.get("distinct"):
        raise ValueError(f"the difference review does not license a method pilot: {review}")
    if not cfg["data"]["bundle_abs"] or not cfg["data"]["bundle_sha256"]:
        raise ValueError("cannot freeze before the paired cohort bundle and pair table exist and are "
                         "hashed; collect, select by family and calibrate on train families first")
    cfg["source_closure"] = {"files": source_hashes()}
    cfg["source_closure"]["file_count"] = len(cfg["source_closure"]["files"])
    cfg["source_closure"]["closure_sha256"] = hashlib.sha256(json.dumps(
        cfg["source_closure"]["files"], sort_keys=True).encode()).hexdigest()
    cfg["_bound_pair_material"] = material["material"]
    cfg["_bound_tau"] = material["tau"]
    cfg["_bound_difference_review"] = review
    cfg.pop("_freeze_path", None)
    digest_value = protocol_digest(cfg)
    canonical = canonical_run_root(digest_value)
    run_root = canonical if run_root is None else Path(run_root)
    if run_root.name != canonical.name:
        raise ValueError(f"run root {run_root.name} does not carry the freeze digest "
                         f"{digest_value[:12]}; freeze into {canonical.name} or pass None")
    run_root.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "l1-m01-method-pilot-freeze-v1", "protocol": PROTOCOL,
               "protocol_digest": digest_value, "digest12": digest_value[:12],
               "frozen_at": now_utc(), "execution_enabled": False, "config": cfg,
               "checks": {"seed_audit": overlap_report(), "estimate": cfg["budget"]["estimate"],
                          "pair_material": material, "difference_review": review,
                          "installed_act": _installed(), "git_head": _head(),
                          **(extra_checks or {})}}
    path = run_root / "FREEZE.json"
    if path.is_file():
        stored = read_json(path)
        if stored["protocol_digest"] != digest_value:
            raise ValueError("freeze digest drift; revise into a new version instead")
        return stored
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return payload


def _installed():
    from research.generalization import deploy_consistency_v1 as method
    return method.installed_act_state()


def _head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True,
                              text=True, timeout=30).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def load_frozen(run_root=None):
    """Read the frozen bytes a dispatch actually runs on and re-verify their digest."""
    if run_root is None:
        raise FileNotFoundError("pass a run root or a FREEZE.json path")
    given = Path(run_root)
    path = given if given.name == "FREEZE.json" else given / "FREEZE.json"
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"no FREEZE.json at {path}; freeze it before dispatch")
    record = read_json(path)
    cfg = record["config"]
    digest_value = protocol_digest(cfg)
    if digest_value != record["protocol_digest"]:
        raise ValueError("FREEZE.json internal digest mismatch")
    errors = validate(cfg)
    if errors:
        raise ValueError("frozen protocol no longer validates: " + "; ".join(errors))
    installed = _installed()
    if not installed["match"]:
        raise ValueError("the installed ACT build is no longer the audited one; the branch this "
                         f"regulariser constrains is unestablished: {installed['actual_sha256']}")
    cfg["_freeze_path"] = str(path.relative_to(ROOT)).replace("\\", "/")
    return cfg, digest_value


def require_launch_authorization(action, cfg, digest=None, run_root=None):
    """Bind the requested action to the frozen protocol and to this campaign's root."""
    from research.generalization import execution_control

    digest = digest or protocol_digest(cfg)
    root = canonical_run_root(digest)
    if run_root is not None and not Path(run_root).resolve().is_relative_to(root.resolve()):
        raise ValueError(f"job run {run_root} is not inside the authorized campaign root {root}")
    return execution_control.require_authorized(
        ROOT / cfg["authorization_reference"]["marker"], action, digest,
        cfg["budget"]["total_active_hours_cap"], run_root=str(root))


def training_jobs(cfg=None):
    """One cohort x three arms x two optimizer seeds = six students."""
    jobs, windows = [], cohort_windows()
    digest_value = protocol_digest(cfg) if cfg is not None else "TBD"
    root = RUN_ROOT_TEMPLATE.format(digest12=digest_value[:12])
    for arm in ARMS:
        for seed in OPTIMIZER_SEEDS:
            window = next(w for w in windows if w["optimizer_seed"] == seed)
            jobs.append({"cohort": COHORT, "arm": arm, "optimizer_seed": seed,
                         "model_id": f"{arm}_{seed}", "updates": FINAL_STEP,
                         "prefix_step": PREFIX_STEP,
                         "reset_window": [window["seed_base"],
                                          window["seed_base"] + window["count"] - 1],
                         "bundle": (cfg["data"]["bundle_abs"] if cfg is not None
                                    else "UNBOUND_UNTIL_COLLECTED"),
                         "bundle_sha256": (cfg["data"]["bundle_sha256"] if cfg is not None else ""),
                         "pair_table": PAIR_TABLE_PATH,
                         "lambda": LAMBDA if arm != "PAIRED_BC" else 0.0,
                         "run": f"{root}/train_{arm}_seed{seed}"})
    return jobs


def evaluation_cells(cfg, digest12):
    """The 30 cells with the checkpoint each cell must serve from."""
    cells = []
    for job in training_jobs(cfg):
        for condition in CONDITIONS:
            window = next(w for w in cohort_windows()
                          if w["optimizer_seed"] == job["optimizer_seed"])
            cells.append({
                "id": f"{job['arm']}_{job['optimizer_seed']}_{condition}",
                "cohort": COHORT, "arm": job["arm"], "optimizer_seed": job["optimizer_seed"],
                "model_id": job["model_id"], "condition": condition,
                "seed_base": window["seed_base"], "count": RESETS_PER_CELL,
                "checkpoint": f"{job['run']}/checkpoints/step_{FINAL_STEP:06d}",
                "max_steps": MAX_STEPS,
                "run": f"{RUN_ROOT_TEMPLATE.format(digest12=digest12)}/eval_{job['arm']}_"
                       f"seed{job['optimizer_seed']}_{condition}"})
    if len(cells) != CELL_COUNT:
        raise ValueError("evaluation cell count drifted")
    return cells


# --------------------------------------------------------------- admission ----
def admission(cfg=None):
    """The compiler's answer.  ``METHOD_NOT_ADMITTED`` is a first-class terminal state here."""
    from research.generalization import deploy_consistency_v1 as method

    cfg = cfg or build_config()
    errors = validate(cfg)
    review = difference_review_state()
    material = pair_material_state(cfg["data"].get("bundle_abs"), cfg["data"]["pair_table_path"])
    installed = _installed()
    est = cfg["budget"]["estimate"]
    marker = ROOT / AUTH_MARKER
    s2 = ROOT / "reports" / "research_audit_20261001" / "rev_001" / "S2_ADMISSION.json"
    #: The rev_001 file is the pre-run CPU admission, not S2's outcome.  Reading only that would keep
    #: S3 blocked forever after S2 finished, so the live decision file is preferred and the old one is
    #: only a fallback for a campaign that has not dispatched yet.
    s2_decision = (ROOT / "extensions" / "manipulation_lab" / "reports"
                   / "c_base_competence_v2_20261001" / "S2_DECISION.json")
    s1_freeze = list((ROOT / "runs").glob("l1_rc0_replication_v2_*/FREEZE.json"))
    s1_terminal = None
    for _freeze in s1_freeze:
        _analysis = _freeze.parent / "ANALYSIS.json"
        if _analysis.is_file():
            s1_terminal = read_json(_analysis).get("verdict")
    blockers = []
    blockers.extend(f"validation: {e}" for e in errors)
    if review["verdict"] is None:
        blockers.append(f"difference review absent at {DIFFERENCE_REVIEW}")
    elif review["verdict"] == "NOT_DISTINCT_CLASSIFY_AS_BASELINE":
        blockers.append("the written difference review classifies the candidate as baseline or "
                       "replication; plan 03 section 14 forbids forcing a method claim, so this "
                       "candidate ends as NOT_DISTINCT_CLASSIFY_AS_BASELINE")
    elif review["verdict"] != "DISTINCT_METHOD_CANDIDATE":
        blockers.append(f"difference review verdict is unreadable: {review['verdict']}")
    if material["verdict"] != "SUFFICIENT":
        blockers.extend(material["failures"])
    if not material["cohort_bundle_present"]:
        blockers.append("the paired cohort bundle is unbound; no qualified family-split paired "
                       "PushT pool exists yet")
    if not installed["match"]:
        blockers.append(f"installed ACT build is not the audited one: {installed}")
    if not est["certified"]:
        blockers.append("cost is not certified: "
                        + ", ".join(sorted(est["unmeasured_inputs"]))
                        + " have no receipt; the charged timing prefix is the intended probe")
    if not est["time_admissible_on_known_inputs"]:
        blockers.append(f"measured inputs already project "
                        f"{est['projected_active_hours_known_inputs']} h against the "
                        f"{est['cap_hours']} h cap")
    s2_terminal = ("BASELINE_QUALIFIED", "BASELINE_NOT_QUALIFIED_CLOSE_VERSION",
                   "DATA_INSUFFICIENT", "TECHNICALLY_INADMISSIBLE")
    if s2_decision.is_file() or s2.is_file():
        source = s2_decision if s2_decision.is_file() else s2
        try:
            verdict = read_json(source).get("verdict")
        except (OSError, ValueError):
            verdict = "UNREADABLE"
        if verdict not in s2_terminal:
            blockers.append(f"S2 has not reached a terminal decision ({source.name} verdict is "
                            f"{verdict!r}); the chain contract puts S3 behind it")
    else:
        blockers.append("S2's decision file does not exist yet; the chain contract puts S3 behind it")
    if s1_freeze and s1_terminal is None:
        blockers.append("S1 has not written a terminal ANALYSIS.json yet; the single GPU is its own "
                        "until it completes or halts")
    if marker.is_file():
        blockers.append("an authorization marker must be written by the user, never by this module")

    state = {
        "schema": "l1-m01-method-pilot-admission-v1", "protocol": PROTOCOL,
        "protocol_digest12": protocol_digest(cfg)[:12],
        "verdict": METHOD_NOT_ADMITTED if blockers else "READY_FOR_AUTHORIZATION",
        "terminal_if_not_admitted": METHOD_NOT_ADMITTED,
        "legal_terminal_states": list(VERDICTS),
        "blockers": blockers,
        "counts": {"models": MODEL_COUNT, "cells": CELL_COUNT, "attempted_episodes": EPISODES},
        "cost": est, "difference_review": review, "pair_material": material,
        "installed_act": installed, "seed_audit": overlap_report(),
        "authorization_marker_present": marker.is_file(),
        "authorization_may_not_be_reused": "the S1 RC0-replication marker and every RC1 marker bind "
                                           "to their own protocol digests and cap hours",
        "what_this_does_not_prove": ("admission is an engineering gate.  It does not show the "
                                     "candidate works, is novel beyond the written review, or is "
                                     "confirmed; six students on one cohort is a development signal"),
        "created_utc": now_utc(), "decided_before_any_result": True,
    }
    return state


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--admission", action="store_true",
                        help="print the admission verdict and every blocker; dispatches nothing")
    action.add_argument("--emit-plan", action="store_true",
                        help="write the bound config json under the evidence directory")
    action.add_argument("--cost-arithmetic", action="store_true",
                        help="print the measured cost basis and its arithmetic")
    action.add_argument("--seed-audit", action="store_true",
                        help="print the structured seed collision report")
    action.add_argument("--freeze", action="store_true",
                        help="write FREEZE.json under the digest-named run root")
    parser.add_argument("--run-root", default=None)
    args = parser.parse_args(argv)

    if args.cost_arithmetic:
        print(json.dumps(estimate(), indent=2, sort_keys=True))
        return 0
    if args.seed_audit:
        print(json.dumps(overlap_report(), indent=2, sort_keys=True))
        return 0
    if args.admission:
        report = admission()
        out = ROOT / ADMISSION_DIR
        out.mkdir(parents=True, exist_ok=True)
        (out / "M01_ADMISSION.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        print(json.dumps({"verdict": report["verdict"], "blockers": report["blockers"],
                          "pair_material": report["pair_material"]["verdict"],
                          "difference_review": report["difference_review"]["verdict"],
                          "projected_hours_known_inputs":
                              report["cost"]["projected_active_hours_known_inputs"],
                          "cap_hours": report["cost"]["cap_hours"],
                          "cost_certified": report["cost"]["certified"]},
                         indent=2, sort_keys=True, default=str))
        return 0
    cfg = build_config()
    if args.emit_plan:
        path = ROOT / ADMISSION_DIR / "M01_PROTOCOL_PLAN.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{path} errors={validate(cfg)}")
        return 0
    try:
        payload = freeze(ROOT / args.run_root if args.run_root else None, cfg)
    except ValueError as exc:
        print(json.dumps({"verdict": METHOD_NOT_ADMITTED, "reason": str(exc)}, indent=2))
        return 2
    print(json.dumps({"digest12": payload["digest12"],
                      "freeze": str(canonical_run_root(payload["protocol_digest"])
                                    / "FREEZE.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
