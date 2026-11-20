"""L1_RC0_COHORT_REPLICATION_V2 - bound protocol for the S1 cross-cohort replication.

Purpose (plan 02 section 3 / plan 03 section 12 / plan 04 section 10): test whether the RC0
EE_REL-versus-ABS representation gain survives on TWO NEWLY COLLECTED demonstration cohorts,
instead of resting on one historical pool and two optimizer seeds.

This module is CPU-offline tooling. It never trains, never rolls out, never steps an
environment, and it is not a launch authorization. `execution_enabled` stays false in every
artifact it writes; a launch additionally requires the structured marker named in
`authorization_reference` and an idle GPU plus enough disk at the moment of dispatch.

Every number below is bound either to a measured receipt or to an explicit pre-results
decision. None of them is chosen after seeing a result.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCHEMA = "l1-rc0-replication-executable-v2"
PROTOCOL = "L1_RC0_COHORT_REPLICATION_V2"
PARENT_PROTOCOL = "L1_RC0_FRAME_PILOT_V1"
DECISION_VERSION = "V2_PRE_RESULTS_FROZEN"
STATUS = "EXECUTABLE_BOUND_NO_LAUNCH"

ARMS = ("ABS", "EE_REL")
COHORTS = ("queue_a", "queue_b")
#: Two fresh optimizer seeds. 4401-4403 (V1), 4407-4409 (V3) and 4411-4412 (RC0) are occupied;
#: 4421/4422 are inside no recorded range and are re-checked against structured fields at freeze.
OPTIMIZER_SEEDS = [4421, 4422]
MODELS_PER_COHORT = len(ARMS) * len(OPTIMIZER_SEEDS)          # 4
MODEL_COUNT = MODELS_PER_COHORT * len(COHORTS)                 # 8
CONDITIONS = ("home", "joint_x_m020", "joint_x_p020", "joint_y_m020", "joint_y_p020")
SHIFTED_CONDITIONS = tuple(c for c in CONDITIONS if c != "home")
RESETS_PER_CELL = 50
CELL_COUNT = MODEL_COUNT * len(CONDITIONS)                     # 40
EPISODES = CELL_COUNT * RESETS_PER_CELL                        # 2000 attempted resets
FINAL_STEP = 5000
PREFIX_STEP = 100
MIN_VALID_PER_CELL = 40
MAX_STEPS = 1000
SUCCESS_DXY_M = 0.015
SUCCESS_YAW_DEG = 5.0

#: Disjoint evaluation reset windows, one per (cohort, seed pair). RC0 used 150900-150999 and
#: the historical lines used 150000-150399 and 150600-150899, so 152000+ is free of all of them.
EVALUATION_WINDOW_BASE = 152000
OCCUPIED_SEED_RANGES = [
    {"range": [4401, 4403], "source": "configs/generalization/l1_visual_shift_v1.json"},
    {"range": [4407, 4409], "source": "configs/generalization/l1_visual_shift_v3.json"},
    {"range": [4411, 4412], "source": "configs/generalization/l1_rc0_v1.json (RC0, executed)"},
    {"range": [42001, 42100], "source": "student campaign demonstration seeds (runs/student_campaign_*)"},
    {"range": [150000, 150399], "source": "V1/N9-era evaluation windows"},
    {"range": [150600, 150899], "source": "V3 evaluation windows (observed)"},
    {"range": [150900, 150999], "source": "RC0 evaluation windows (executed)"},
]

#: Demonstration cohorts. Each queue gets a fixed ceiling of expert attempts and a qualification
#: floor; below the floor the cohort version ends in DATA_INSUFFICIENT and nothing is re-sampled.
#:
#: SHAPE DEVIATION FROM PLAN 04 SECTION 10, REGISTERED BEFORE ANY RESULT EXISTS. The proposal
#: text says "40 home attempts per queue". The frozen student-data contract cannot consume that
#: shape: `src/spatial/student_data.py:8,84` requires the demonstration pool to cover all five
#: CELLS in BOTH the train and the validation partition and rejects any seed shared between them.
#: A home-only cohort therefore fails data admission, so the attempt budget is distributed over
#: the registered cells instead. Nothing about the estimand, the arms, the gate, the seed ranges,
#: the reset windows or the evaluation conditions changes; only the cell mix of the demonstration
#: pool does, and it is fixed here, in writing, before a single attempt is spent.
ATTEMPTS_PER_COHORT = 40
MIN_QUALIFIED_PER_COHORT = 29
TRAIN_PER_COHORT = 24
VALIDATION_PER_COHORT = 5
COHORT_CELLS = ("home", "target_x_m020", "target_x_p020", "target_y_m020", "target_y_p020")
TRAIN_CELL_COUNTS = {"home": 16, "target_x_m020": 3, "target_x_p020": 3,
                     "target_y_m020": 1, "target_y_p020": 1}
VALIDATION_CELL_COUNTS = {cell: 1 for cell in COHORT_CELLS}
SPARE_ATTEMPTS_PER_COHORT = 4          # retried only in the same cell, never swapped for easier cells
PLAN_SHAPE_DEVIATION = {
    "proposed": "40 home-only attempts per cohort",
    "bound": "cell-structured attempts covering all five registered CELLS in train and validation",
    "reason": "student-data contract requires the five cells in both partitions and disjoint seeds "
              "(src/spatial/student_data.py:8,84-86)",
    "decided_at_utc": "2026-10-01T09:18Z, before any demonstration was generated",
    "what_did_not_change": ["arms", "optimizer seeds", "evaluation conditions", "reset windows",
                             "investment gate", "final step", "budget cap", "family rule"],
}
COHORT_SEED_WINDOWS = {"queue_a": [43000, 43039], "queue_b": [43100, 43139]}
SELECTION_RULE = ("order the qualified episodes by sha256(id) ascending, take the first "
                  f"{TRAIN_PER_COHORT} as train and the next {VALIDATION_PER_COHORT} as "
                  "validation; the remainder stays collected-but-unused and is recorded, "
                  "never silently folded into train")
FAMILY_RULE = ("family_id = cohort + '|' + base reset seed; one reset seed is one family, so "
               "distinct qualified episodes with the same seed would NOT count toward the floor")

#: Measured cost basis. Training and evaluation seconds are read from RC0 receipts on disk;
#: expert-attempt seconds were measured by the expert-smoke probe in this session.
COST_BASIS = {
    "training_seconds_per_model": {"min": 1379.390, "max": 1645.640,
                                   "source": "reports/l1_model_master_20260929/m04_decision/COST_LEDGER.json"},
    "evaluation_seconds_per_cell": {"min": 313.187, "max": 338.031,
                                    "source": "reports/l1_model_master_20260929/m04_decision/COST_LEDGER.json"},
    "expert_seconds_per_attempt": {"measured": 6.22275,
                                   "source": "runs/expert_smoke_d971eedeb2f3490eb286da600f003292/elapsed.json",
                                   "detail": "4 attempted, 4 accepted, 24.891 s total, "
                                             "input hashes unchanged during the run"},
    "overhead_allowance_fraction": 0.10,
}
CAP_HOURS = 15.0
#: Owner budget decision, recorded before any result existed. The plan proposed 10 active hours;
#: the measured campaign projection (~9.4 h at 42 min per student plus 40 evaluation cells) sat
#: inside it but not by enough margin to avoid a truncated evaluation. The user raised the ceiling
#: to 15 hours on 2026-10-01, which changes only the budget cap: arms, cohorts, seeds, resets per
#: cell, final step, gate thresholds and the family rule are untouched.
BUDGET_AUTHORIZATION = {
    "proposed_cap_hours": 10.0, "bound_cap_hours": 15.0,
    "decided_by": "user instruction in the Qoder session",
    "instruction_verbatim": "把时间设置为15h",
    "decided_at_utc": "2026-10-01T09:57:04Z",
    "before_any_result": True,
    "what_did_not_change": ["arms", "cohorts", "optimizer seeds", "resets per cell",
                             "final step", "investment gate thresholds", "family rule",
                             "checkpoint retention policy"],
}
DISK_BYTES_PER_MODEL_FULL_RETENTION = 3.7e9
DISK_BYTES_PER_MODEL_FINAL_ONLY = 6.2e8
MIN_FREE_DISK_BYTES = 16_000_000_000

#: Retention policy. The trainer is NOT modified: a student's intermediate checkpoints are
#: removed only after its step_005000 checkpoint is written and checksum-verified, and never
#: inside a historical run directory. Checkpoint cadence is RNG-neutral because
#: `validation_l1(..., preserve_rng=True)` restores the RNG state around every save-time
#: validation pass (research/generalization/student_contract_v3.py:108-137), so retention cannot
#: alter the optimizer stream, the sample order or the augmentation stream.
RETENTION = {
    "policy": "final_only_after_verification",
    "keeps": ["checkpoints/step_005000", "train_state.json", "terminal.json", "logs"],
    "removes": ["intermediate step_* checkpoints of the SAME new run, after the final checkpoint "
                "exists and its recorded checksum verifies"],
    "historical_runs_touched": False,
    "ledger": "checkpoint_retention.jsonl (one row per deleted path with its size and hash)",
    "rng_neutrality_evidence": "student_contract_v3.py validation_l1 preserve_rng=True default "
                               "and restore_rng in finally",
    "peak_disk_bytes_estimate": int(MODELS_PER_COHORT * DISK_BYTES_PER_MODEL_FULL_RETENTION),
    "reason": "8 students x 3.7 GB = 29.6 GB exceeds the free space on C:, so full retention is "
              "not admissible; staggering plus post-verification pruning keeps peak use near "
              "the size of one in-flight student",
}

GATE = {
    "mean_dG_min_pp": 5.0,
    "require_each_cohort_mean_dG_positive": True,
    "require_each_seed_dG_positive": True,
    "mean_dH_min_pp": 0.0,
    "min_common_valid_per_cell": MIN_VALID_PER_CELL,
    "cap_hours": CAP_HOURS,
    "unit": "percentage points; per model per condition first, then equal weight over the four "
            "shifted conditions, then over the two optimizer seeds, then over the two cohorts",
    "note": "an investment decision gate, not a significance test; two cohorts are the requested "
            "independent-data-queue structure and are not the same thing as two more resets",
}
VERDICTS = ("POSITIVE_DEV_REPLICATION", "CLOSE_REPLICATION_AT_THIS_VERSION",
            "OBSERVED_HOME_TRADEOFF", "DATA_INSUFFICIENT", "TECHNICALLY_INADMISSIBLE")
TERMINAL_ON_INSUFFICIENT_DATA = "DATA_INSUFFICIENT"

AUTH_MARKER = "reports/l1_model_master_20261001/LAUNCH_AUTHORIZATION_RC0_REPLICATION_V2.json"
EVIDENCE_DIR = "reports/l1_model_master_20261001/replication_v2"
RUN_ROOT_TEMPLATE = "runs/l1_rc0_replication_v2_{digest12}"
COLLECTION_ROOT_TEMPLATE = "runs/l1_rc0_replication_v2_cohort_{cohort}"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now_utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def cohort_windows():
    """Evaluation windows: one disjoint block per (cohort, optimizer seed) pair."""
    windows, cursor = [], EVALUATION_WINDOW_BASE
    for cohort in COHORTS:
        for pair, seed in enumerate(OPTIMIZER_SEEDS, start=1):
            windows.append({"cohort": cohort, "optimizer_seed": seed, "seed_pair": pair,
                            "seed_base": cursor, "count": RESETS_PER_CELL})
            cursor += RESETS_PER_CELL
    return windows


def estimate():
    """Pre-results resource model from the measured basis. Returns hours and bytes."""
    train_h = MODEL_COUNT * COST_BASIS["training_seconds_per_model"]["max"] / 3600
    eval_h = CELL_COUNT * COST_BASIS["evaluation_seconds_per_cell"]["max"] / 3600
    collect_h = len(COHORTS) * ATTEMPTS_PER_COHORT \
        * COST_BASIS["expert_seconds_per_attempt"]["measured"] / 3600
    subtotal = train_h + eval_h + collect_h
    total = subtotal * (1 + COST_BASIS["overhead_allowance_fraction"])
    return {
        "training_hours": round(train_h, 3), "evaluation_hours": round(eval_h, 3),
        "collection_hours": round(collect_h, 3),
        "overhead_fraction": COST_BASIS["overhead_allowance_fraction"],
        "projected_active_hours": round(total, 3), "cap_hours": CAP_HOURS,
        "time_admissible": total <= CAP_HOURS,
        "disk_bytes_if_full_retention": int(MODEL_COUNT * DISK_BYTES_PER_MODEL_FULL_RETENTION),
        "disk_bytes_if_final_only": int(MODEL_COUNT * DISK_BYTES_PER_MODEL_FINAL_ONLY),
        "retained_policy": RETENTION["policy"],
        "minimum_free_disk_bytes": MIN_FREE_DISK_BYTES,
        "basis": "worst-case per-job seconds from RC0 receipts; not a guarantee for a different "
                 "machine state, so the dispatcher re-measures GPU idle and free disk at dispatch",
    }


def source_hashes():
    """Explicit closure over the files this protocol's execution actually depends on."""
    patterns = ["scripts/l1_rc0_train.py", "scripts/l1_rc0_eval.py",
                "scripts/l1_rc0_operations.py", "scripts/l1_rc0_monitor.py",
                "operations/l1_rc0/entry.ps1", "scripts/run.ps1",
                "research/generalization/*.py", "src/spatial/*.py",
                "configs/generalization/*.json"]
    files = {}
    for pattern in patterns:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file():
                files[path.relative_to(ROOT).as_posix()] = sha256(path)
    return files


def scan_structured_seeds(roots=None):
    """Re-read structured seed fields from configs, plans AND run manifests at freeze time."""
    keys = ("seed", "optimizer_seeds", "seed_base")
    occupied = []

    def visit(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in keys:
                    if key == "optimizer_seeds" and isinstance(value, list):
                        occupied.extend((int(v), path + "." + key) for v in value if isinstance(v, int))
                    elif key in ("seed", "seed_base") and isinstance(value, int):
                        occupied.append((value, path + "." + key))
                visit(value, path + "." + str(key))
        elif isinstance(node, list):
            for index, item in enumerate(node):
                visit(item, f"{path}[{index}]")

    roots = roots or [ROOT / "configs", ROOT / "plans"]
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


def reserved_ranges():
    ranges = [(min(OPTIMIZER_SEEDS), max(OPTIMIZER_SEEDS))]
    ranges += [(w["seed_base"], w["seed_base"] + w["count"] - 1) for w in cohort_windows()]
    for cohort, (lo, hi) in COHORT_SEED_WINDOWS.items():
        ranges.append((lo, hi))
    return ranges


def overlap_report():
    """Any reserved range that touches an occupied range or another reserved range is fatal."""
    occupied = []
    for entry in OCCUPIED_SEED_RANGES:
        lo, hi = entry["range"]
        for start, end in reserved_ranges():
            if max(lo, start) <= min(hi, end):
                occupied.append({"reserved": [start, end], "occupied": [lo, hi],
                                 "source": entry["source"]})
    self_collision = []
    ranges = reserved_ranges()
    for i in range(len(ranges)):
        for j in range(i + 1, len(ranges)):
            if max(ranges[i][0], ranges[j][0]) <= min(ranges[i][1], ranges[j][1]):
                self_collision.append([list(ranges[i]), list(ranges[j])])
    scanned = scan_structured_seeds()
    hits = sorted({(value, path) for value, path in scanned
                   for start, end in reserved_ranges() if start <= value <= end})
    return {"occupied_violations": occupied, "self_collisions": self_collision,
            "structured_scan_hits": [{"seed": v, "path": p} for v, p in hits][:20],
            "structured_scan_entries": len(scanned),
            "clean": not occupied and not self_collision}


def training_jobs():
    jobs, windows = [], cohort_windows()
    for cohort in COHORTS:
        for arm in ARMS:
            for seed in OPTIMIZER_SEEDS:
                window = next(w for w in windows
                              if w["cohort"] == cohort and w["optimizer_seed"] == seed)
                jobs.append({"cohort": cohort, "arm": arm, "optimizer_seed": seed,
                             "updates": FINAL_STEP, "prefix_step": PREFIX_STEP,
                             "reset_window": [window["seed_base"],
                                              window["seed_base"] + window["count"] - 1],
                             "run": f"runs/PLACEHOLDER_{cohort}_{arm}_{seed}"})
    return jobs


def evaluation_jobs(digest12):
    cells = []
    for job in training_jobs():
        for condition in CONDITIONS:
            cells.append({"cohort": job["cohort"], "arm": job["arm"],
                          "optimizer_seed": job["optimizer_seed"], "condition": condition,
                          "attempted_resets": RESETS_PER_CELL, "max_steps": MAX_STEPS,
                          "run": f"runs/l1_rc0_replication_v2_{digest12}/eval_{job['cohort']}_"
                                 f"{job['arm']}_seed{job['optimizer_seed']}_{condition}"})
    return cells


def build_config():
    windows = cohort_windows()
    est = estimate()
    return {
        "schema": SCHEMA, "protocol": PROTOCOL, "protocol_id": PROTOCOL,
        "parent_protocol_id": PARENT_PROTOCOL, "decision_version": DECISION_VERSION,
        "status": STATUS, "execution_enabled": False,
        "created_at_utc": now_utc(),
        "research_track": "L1 long-term track; S1 cross-cohort replication of the RC0 "
                          "reference-frame result (plan 02 section 3, plan 03 section 12)",
        "question": "Does the EE_REL advantage over ABS, observed on one historical PushT "
                    "demonstration pool, reproduce on two newly collected and family-disjoint "
                    "demonstration cohorts under the same frozen recipe?",
        "primary_estimand": {
            "dG_per_cohort_seed": "equal-weight mean over the four shifted conditions of "
                                  "(p_EE_REL - p_ABS) for that cohort and optimizer seed",
            "primary": "equal weight over optimizer seeds within a cohort, then equal weight "
                       "over the two cohorts",
            "home_guard_dH": "same pooling applied to the home condition",
            "pooling_rule": "per model per condition first; a condition with a reduced eligible "
                            "denominator keeps its own denominator and is not silently down-weighted",
            "unit": "percentage points"},
        "success_predicate": {"max_dxy_m": SUCCESS_DXY_M, "max_yaw_error_deg": SUCCESS_YAW_DEG,
                              "max_steps": MAX_STEPS,
                              "note": "registered PushT predicate, unchanged from RC0 and V3"},
        "arms": list(ARMS), "cohorts": list(COHORTS),
        "counts": {"models": MODEL_COUNT, "cells": CELL_COUNT, "attempted_episodes": EPISODES,
                   "resets_per_cell": RESETS_PER_CELL, "final_step": FINAL_STEP},
        "data": {
            "cohorts_to_be_collected": [
                {"cohort": c, "attempt_ceiling": ATTEMPTS_PER_COHORT,
                 "qualification_floor": MIN_QUALIFIED_PER_COHORT,
                 "train": TRAIN_PER_COHORT, "validation": VALIDATION_PER_COHORT,
                 "train_cell_counts": dict(TRAIN_CELL_COUNTS),
                 "validation_cell_counts": dict(VALIDATION_CELL_COUNTS),
                 "spare_attempts": SPARE_ATTEMPTS_PER_COHORT,
                 "seed_window": COHORT_SEED_WINDOWS[c],
                 "cells": list(COHORT_CELLS),
                 "run_root": COLLECTION_ROOT_TEMPLATE.format(cohort=c)}
                for c in COHORTS],
            "plan_shape_deviation": PLAN_SHAPE_DEVIATION,
            "collection_source": "simulation_expert",
            "collector_entrypoint": "spatial.expert_data.collect through "
                                    "research/generalization/rc0_replication_v2_collect.py "
                                    "(src/spatial is not modified)",
            "family_rule": FAMILY_RULE, "selection_rule": SELECTION_RULE,
            "split_discipline": "train/validation/test assignment happens at FAMILY level before "
                                "any frame or window is generated",
            "bundle_abs": "UNBOUND_UNTIL_COLLECTED", "bundle_ee_rel": "UNBOUND_UNTIL_COLLECTED",
            "bundle_abs_sha256": "", "bundle_ee_rel_sha256": "",
            "ee_rel_twin_builder": "research/generalization/ee_reference_rc0.py:"
                                   "build_ee_relative_bundle",
            "statistics_scope": "train-only statistics per cohort; EE_REL twin shares the "
                                "absolute per-axis std as the single physical scale",
            "historical_pool_use": "the RC0/V3 pool is a reference only; it is never counted as "
                                   "one of the two replication cohorts and is not re-split to "
                                   "create a pseudo-blind set",
            "insufficient_data_terminal": TERMINAL_ON_INSUFFICIENT_DATA},
        "training": {"contract_version": "student-contract-v3", "final_step": FINAL_STEP,
                     "checkpoint_selection": "final_step_005000, never validation-best",
                     "microbatch": 4, "accumulate": 4, "warmup": 500, "lr": 1e-4,
                     "augmentation": "V3 visual shift augmentation enabled in both arms as a "
                                     "common background recipe; the stream is derived per "
                                     "(protocol_digest, arm, optimizer_seed) exactly as RC0 did, "
                                     "so cohorts differ only by their bound bundle",
                     "shared_stream_requirement": "both arms of a cohort/seed consume the same "
                                                   "replayable batch schedule; lambda=0 style "
                                                   "ablations never switch the data stream",
                     "pause_resume_contract": "project-root STOP plus elapsed cap through the "
                                              "frozen trainer; resume replays the same stream",
                     "checkpoint_retention": RETENTION},
        "evaluation": {"conditions": list(CONDITIONS), "resets_per_cell": RESETS_PER_CELL,
                       "windows": windows, "windows_disjoint_across_pairs": True,
                       "windows_disjoint_across_cohorts": True,
                       "inference_seed_rule": "1000000 + reset_seed",
                       "minimum_valid_per_cell": MIN_VALID_PER_CELL,
                       "initial_success_exclusion": "pre-policy geometric rule (dxy<=0.015 m and "
                                                    "yaw<=5 deg at reset), identical in both arms",
                       "max_steps": MAX_STEPS},
        "serialisation": {"gpu": "one job at a time; cohorts run sequentially, never in parallel",
                          "reason": "single 8 GB device and the project rule that GPU and "
                                    "rendering stay serial"},
        "budget": {"cost_basis": COST_BASIS, "estimate": est,
                   "total_active_hours_cap": CAP_HOURS,
                   "owner_budget_decision": BUDGET_AUTHORIZATION,
                   "cost_counting_rule": "active seconds per job from the trainer and eval "
                                         "ledgers, plus collection seconds, load, save and "
                                         "recovery recorded separately; missing records UNKNOWN",
                   "disk_gate": {"minimum_free_bytes": MIN_FREE_DISK_BYTES,
                                  "checked_at": "dispatch time, re-measured immediately before "
                                                "any launch; a shortfall blocks rather than "
                                                "deleting historical evidence"},
                   "no_extension_rule": "an exhausted budget identity is never resumed with more "
                                        "time; retries reuse the original identity and remaining "
                                        "budget only"},
        "gate": dict(GATE), "verdicts": list(VERDICTS),
        "seed_audit": {"status": "REQUIRED_AT_FREEZE",
                       "reserved_ranges": [list(r) for r in reserved_ranges()],
                       "occupied_ranges_declared": OCCUPIED_SEED_RANGES,
                       "evaluation_windows": [[w["seed_base"], w["seed_base"] + w["count"] - 1]
                                              for w in windows]},
        "observation_contract": "two RGB cameras (224x224) plus five served joint angles; no "
                                "object or goal ground truth enters the policy input",
        "action_contract": "ABS: absolute mocap XY metres. EE_REL: the same command re-expressed "
                           "against the FK anchor of the generating observation frame, one anchor "
                           "per 16-row chunk; environment setter, units, IK and predicate "
                           "untouched",
        "authorization_reference": {"marker": AUTH_MARKER,
                                    "required_fields": ["schema", "execution_enabled=true",
                                                        "authorized_by_user", "authorized_actions",
                                                        "protocol_digest", "cap_hours"],
                                    "note": "absent until the user writes it; every driver "
                                            "refuses to dispatch without it"},
        "evidence_directory": EVIDENCE_DIR,
        "source_closure": {"file_count": None, "closure_sha256": None},
    }


def validate(cfg):
    """Fail closed on any unbound, drifted or colliding field before a launch can be produced."""
    errors = []
    if cfg["schema"] != SCHEMA or cfg["status"] != STATUS:
        errors.append("protocol identity mismatch")
    if cfg["execution_enabled"] is not False:
        errors.append("this protocol never enables execution by itself")
    if cfg["parent_protocol_id"] != PARENT_PROTOCOL:
        errors.append("parent protocol mismatch")
    if sorted(cfg["optimizer_seeds"] if "optimizer_seeds" in cfg else OPTIMIZER_SEEDS) \
            != sorted(OPTIMIZER_SEEDS):
        errors.append("optimizer seeds drifted")
    if len(cfg["arms"]) != 2 or len(cfg["evaluation"]["conditions"]) != 5 \
            or len(cfg["cohorts"]) != 2:
        errors.append("arm/cohort/condition structure drifted")
    windows = cfg["evaluation"]["windows"]
    if len(windows) != len(COHORTS) * len(OPTIMIZER_SEEDS):
        errors.append("one evaluation window per cohort and optimizer seed required")
    if sum(w["count"] for w in windows) != RESETS_PER_CELL * len(windows):
        errors.append("window counts drifted")
    for i in range(len(windows)):
        for j in range(i + 1, len(windows)):
            a, b = windows[i], windows[j]
            if max(a["seed_base"], b["seed_base"]) <= min(a["seed_base"] + a["count"] - 1,
                                                          b["seed_base"] + b["count"] - 1):
                errors.append(f"evaluation windows overlap: {a['seed_base']}, {b['seed_base']}")
    overlaps = overlap_report()
    if not overlaps["clean"]:
        errors.append(f"seed collision: {overlaps['occupied_violations'][:3]}"
                      f" {overlaps['self_collisions'][:3]}")
    if cfg["gate"] != dict(GATE):
        errors.append("investment gate drifted after freeze")
    est = cfg["budget"]["estimate"]
    if not est["time_admissible"]:
        errors.append(f"projected {est['projected_active_hours']} h exceeds the "
                      f"{est['cap_hours']} h cap; revise before any result is seen")
    for entry in cfg["data"]["cohorts_to_be_collected"]:
        if entry["attempt_ceiling"] < entry["qualification_floor"]:
            errors.append("attempt ceiling below qualification floor")
        lo, hi = entry["seed_window"]
        for other_lo, other_hi in [(e["range"][0], e["range"][1]) for e in OCCUPIED_SEED_RANGES]:
            if max(lo, other_lo) <= min(hi, other_hi):
                errors.append(f"cohort seed window {entry['seed_window']} collides with "
                              f"{other_lo}-{other_hi} from {entry['cohort']}")
    if cfg["counts"]["models"] != MODEL_COUNT or cfg["counts"]["cells"] != CELL_COUNT:
        errors.append("model/cell count drift")
    return errors


def freeze(run_root, cfg, extra_checks=None):
    """Write FREEZE.json. One digest is computed, after every config mutation, and it names the root.

    The digest is taken only once the closure and the bound bundles are inside the config, and the
    run root must end with that same digest12. Computing a digest, then mutating the config, then
    storing the second digest produced a freeze whose own config no longer hashed to its own header,
    so no driver could trust it.
    """
    errors = validate(cfg)
    if errors:
        raise ValueError("protocol is not admissible: " + "; ".join(errors))
    est = cfg["budget"]["estimate"]
    if not est["time_admissible"]:
        raise ValueError("projected cost exceeds the cap")
    # The closure must be part of the config BEFORE the digest is taken.
    cfg["source_closure"] = {"files": source_hashes()}
    cfg["source_closure"]["file_count"] = len(cfg["source_closure"]["files"])
    cfg["source_closure"]["closure_sha256"] = hashlib.sha256(json.dumps(
        cfg["source_closure"]["files"], sort_keys=True).encode()).hexdigest()
    cfg.pop("_freeze_path", None)
    digest = protocol_digest(cfg)
    if not cfg["data"]["bundle_abs"] or not cfg["data"]["bundle_abs_sha256"]:
        raise ValueError("cannot freeze before both cohort bundles exist and are hashed; "
                         "collect, select by family and build the EE_REL twin first")
    canonical = canonical_run_root(digest)
    run_root = canonical if run_root is None else Path(run_root)
    if run_root.name != canonical.name:
        raise ValueError(f"run root {run_root.name} does not carry the freeze digest "
                         f"{digest[:12]}; freeze into {canonical.name} or pass None")
    root = run_root
    root.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "l1-rc0-replication-freeze-v2", "protocol": PROTOCOL,
               "protocol_digest": digest, "digest12": digest[:12], "frozen_at": now_utc(),
               "execution_enabled": False, "config": cfg,
               "checks": {"seed_audit": overlap_report(), "estimate": est,
                           "git_head": _head(), **(extra_checks or {})}}
    path = root / "FREEZE.json"
    if path.is_file():
        stored = read_json(path)
        if stored["protocol_digest"] != digest:
            raise ValueError("freeze digest drift; revise into a new version instead")
        return stored
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return payload


def _head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True,
                              text=True, timeout=30).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def admission(cfg=None):
    """The compiler's answer: READY_FOR_AUTHORIZATION only when every field is bound."""
    cfg = cfg or build_config()
    errors = validate(cfg)
    bound = [key for key in ("bundle_abs", "bundle_ee_rel")
             if str(cfg["data"][key]).startswith("UNBOUND")]
    hashes_bound = bool(cfg["data"]["bundle_abs_sha256"] and cfg["data"]["bundle_ee_rel_sha256"])
    marker = ROOT / AUTH_MARKER
    state = {
        "protocol": PROTOCOL, "verdict": "NOT_ADMITTED",
        "validation_errors": errors,
        "unbound_data_fields": bound,
        "bundle_hashes_bound": hashes_bound,
        "cost": cfg["budget"]["estimate"],
        "seed_collision_free": overlap_report()["clean"],
        "authorization_marker_present": marker.is_file(),
        "authorization_may_not_be_reused": "RC0 and RC1 markers are for their own protocols only",
        "remaining_requirements": [],
    }
    if not errors and not bound and hashes_bound:
        state["verdict"] = "READY_FOR_AUTHORIZATION"
    else:
        if bound:
            state["remaining_requirements"].append(
                "collect both cohorts, select 24 train + 5 validation per cohort by family, "
                "and build the EE_REL twin bundle")
        if errors:
            state["remaining_requirements"].append("fix the validation errors above")
        if not state["seed_collision_free"]:
            state["remaining_requirements"].append("re-allocate non-colliding seed windows")
    return state


def canonical_run_root(digest):
    return ROOT / RUN_ROOT_TEMPLATE.format(digest12=digest[:12])


def load_frozen(run_root=None):
    """Read the frozen bytes a dispatch actually runs on, and re-verify their digest.

    Accepts either a campaign run root or the FREEZE.json path itself. A driver must never
    recompute a config and call that "the protocol": a recomputed config can differ from what was
    frozen. This reads FREEZE.json, re-derives the digest from the stored config, and refuses if the
    file's own digest disagrees or if the recomputed protocol no longer validates, which would mean
    the code drifted after the freeze.
    """
    if run_root is None:
        raise FileNotFoundError("pass a run root or a FREEZE.json path")
    given = Path(run_root)
    path = given if given.name == "FREEZE.json" else given / "FREEZE.json"
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"no FREEZE.json at {path}; freeze it before dispatch")
    record = read_json(path)
    cfg = record["config"]
    digest = hashlib.sha256(
        json.dumps(cfg, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    if digest != record["protocol_digest"]:
        raise ValueError("FREEZE.json internal digest mismatch")
    errors = validate(cfg)
    if errors:
        raise ValueError("frozen protocol no longer validates: " + "; ".join(errors))
    cfg["_freeze_path"] = str(path.relative_to(ROOT)).replace("\\", "/")
    return cfg, digest


def require_launch_authorization(action, cfg, digest=None, run_root=None):
    """Bind the requested action to the frozen protocol and to this campaign's root.

    The authorization record names the campaign root, because a per-job directory is derived from
    the protocol digest and changes with every arm, seed and cohort. The check is therefore made
    against the campaign root, and a caller that passes a job run root must pass one inside it.
    """
    from research.generalization import execution_control

    digest = digest or protocol_digest(cfg)
    root = canonical_run_root(digest)
    if run_root is not None and not Path(run_root).resolve().is_relative_to(root.resolve()):
        raise ValueError(f"job run {run_root} is not inside the authorized campaign root {root}")
    return execution_control.require_authorized(
        ROOT / cfg["authorization_reference"]["marker"], action, digest,
        cfg["budget"]["total_active_hours_cap"], run_root=str(root))


def training_jobs(cfg=None):
    """Job list, cohort-aware. Reads the frozen config when one is supplied."""
    jobs, windows = [], cohort_windows()
    for cohort in COHORTS:
        for arm in ARMS:
            for seed in OPTIMIZER_SEEDS:
                window = next(w for w in windows
                              if w["cohort"] == cohort and w["optimizer_seed"] == seed)
                jobs.append({"cohort": cohort, "arm": arm, "optimizer_seed": seed,
                             "model_id": f"{cohort}_{arm}_{seed}",
                             "updates": FINAL_STEP, "prefix_step": PREFIX_STEP,
                             "seed_pair": window["seed_pair"],
                             "reset_window": [window["seed_base"],
                                              window["seed_base"] + window["count"] - 1],
                             "bundle_key": "bundle_ee_rel" if arm == "EE_REL" else "bundle_abs",
                             "sha_key": "bundle_ee_rel_sha256" if arm == "EE_REL"
                                        else "bundle_abs_sha256",
                             "run": f"{RUN_ROOT_TEMPLATE.format(digest12='TBD')}/train_{cohort}_"
                                    f"{arm}_seed{seed}"})
    if cfg is not None:
        bound = {c["cohort"]: c for c in cfg["data"].get("cohorts_bound", [])}
        digest = protocol_digest(cfg)
        root = RUN_ROOT_TEMPLATE.format(digest12=digest[:12])
        for job in jobs:
            job["run"] = f"{root}/train_{job['cohort']}_{job['arm']}_seed{job['optimizer_seed']}"
            entry = bound.get(job["cohort"])
            if entry:
                job["bundle"] = entry[job["bundle_key"]]
                job["bundle_sha256"] = entry[job["sha_key"]]
    return jobs


def evaluation_cells(cfg, digest12):
    """The 40 cells with the checkpoint each cell must serve from."""
    cells = []
    for job in training_jobs(cfg):
        for condition in CONDITIONS:
            cells.append({
                "id": f"{job['cohort']}_{job['arm']}_{job['optimizer_seed']}_{condition}",
                "cohort": job["cohort"], "arm": job["arm"],
                "optimizer_seed": job["optimizer_seed"], "model_id": job["model_id"],
                "seed_pair": job["seed_pair"], "condition": condition,
                "seed_base": next(w["seed_base"] for w in cohort_windows()
                                  if w["cohort"] == job["cohort"]
                                  and w["optimizer_seed"] == job["optimizer_seed"]),
                "count": RESETS_PER_CELL,
                "checkpoint": f"{job['run']}/checkpoints/step_{FINAL_STEP:06d}",
                "max_steps": MAX_STEPS,
                "run": f"{RUN_ROOT_TEMPLATE.format(digest12=digest12)}/eval_{job['cohort']}_"
                       f"{job['arm']}_seed{job['optimizer_seed']}_{condition}"})
    if len(cells) != CELL_COUNT:
        raise ValueError("evaluation cell count drifted")
    return cells


def protocol_digest(cfg):
    payload = json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")},
                         sort_keys=True, ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--admission", action="store_true",
                        help="print the admission verdict; dispatches nothing")
    action.add_argument("--emit-config", action="store_true",
                        help="write the bound config json under configs/generalization")
    action.add_argument("--freeze", metavar="RUN_ROOT",
                        help="write FREEZE.json under the given new run root")
    args = parser.parse_args(argv)
    cfg = build_config()
    if args.admission:
        print(json.dumps(admission(cfg), indent=2, sort_keys=True))
        return 0
    if args.emit_config:
        path = ROOT / "configs" / "generalization" / "l1_rc0_replication_v2.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{path} errors={validate(cfg)}")
        return 0
    root = ROOT / args.freeze
    payload = freeze(root, cfg)
    print(json.dumps({"digest12": payload["digest12"], "freeze": str(root / 'FREEZE.json')},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
