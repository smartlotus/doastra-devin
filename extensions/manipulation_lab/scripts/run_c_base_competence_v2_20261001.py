"""S2 / C_BASELINE_COMPETENCE_V2 campaign driver - one factor, one new pool, one small gate.

Authority
---------
* Frozen protocol: ``research/generalization/cubeplace_competence_v2.py`` - imported, never edited.
  Its constants (arms, seeds, updates, models, resets, cap, gate, weight identity) are the single
  source of truth, and drift in them is a hard blocker rather than a silent fallback.
* Plan 03 section 13 (C00/C01) and plan 04 section 11 (P-C) in
  ``plans/20261001_evidence_repair_and_research/``.
* Chain contract ``reports/l1_model_master_20261001/CHAIN_CONTRACT.md`` and chain step
  ``s2_cost_probe_and_campaign`` in ``reports/l1_s1_s2_s3_chain_20261001/CHAIN_STEPS.json``, which
  runs ``--dispatch --authorization <S2 marker>`` and reads
  ``extensions/manipulation_lab/reports/c_base_competence_v2_20261001/S2_DECISION.json``.

What this driver removes
------------------------
The frozen CPU admission today reads BLOCKED_DEPENDENCY with three blockers.  Two of them are
removable only by measuring and collecting, which is exactly what this driver does:

1. ``--cost-probe`` measures on the real lab stack (a) expert collection seconds per accepted
   attempt on the *new* base reset seeds, (b) per-update training seconds at the admitted
   10,000-update recipe, (c) per-reset closed-loop evaluation seconds.  Tiny but real samples
   (6 attempts, 300 updates, 6 resets), raw seconds plus the full projection arithmetic for
   4 models + 200 resets and the input receipt hashes, into ``COST_BASIS_MEASURED.json``.
   Certification is recomputed from that file and refuses when any of the three components is
   missing.
2. ``--collect`` collects the new home pool on a fresh, registry-verified base reset seed block,
   proves family disjointness against every dataset bundle (group-hash level, not prose), and keeps
   attempted-vs-accepted accounting honest: an accepted shortfall writes ``FINISHED_FAILED``; it
   never pads, relabels or reuses an exposed pool.

``--train`` / ``--evaluate`` run one unit each; ``--dispatch`` is the serial unattended loop
(cost-probe -> certify cap -> collect -> 4 trainings -> 4x50 fresh home resets -> analyse);
``--analyse`` applies the frozen gate; ``--status`` and ``--admission`` are read-only.

The single factor, and how it is proved
---------------------------------------
The two arms differ ONLY by ``TrainSpec.pretrained_backbone_weights``: ``RANDOM_INIT`` passes
``None`` (the historical path, byte-for-byte unchanged) and ``PRETRAINED_INIT`` passes
``ResNet18_Weights.IMAGENET1K_V1``.  ``storage.identity()`` binds the whole source closure, but
``learning.runtime_identity()`` in this build still records the constant string
``random_resnet18_random_act_no_download`` even when the knob is set - the frozen protocol also
asked for that string to be made honest, and that part of the patch was not applied (this task does
not own ``src/**``).  So the driver keeps its OWN arm receipt ``ARMS_RECEIPT.json``: it re-reads the
value from the lab's training manifest AND proves the actual backbone bytes by hashing
``backbone.conv1`` in the committed checkpoint against the locally verified weight file.  A silent
fallback to the same initialisation is caught, not assumed away.

Two documented plan/code disagreements (repeated in ``S2_ANALYSIS.md``)
----------------------------------------------------------------------
* Batch size: plan 04 P-C says the rest of the recipe is inherited field-by-field, and every
  CubePlace 10,000-update manifest in this lab uses ``batch_size=4``; the delegated instruction said
  ``batch 8``.  ``RECIPE`` stays at the inherited 4 and the certification is computed from measured
  seconds, so an explicit change to 8 re-measures and may legitimately refuse the 2 h cap.
* What the cap covers: ``cubeplace_competence_v2.estimate()`` projects "excluding collection" while
  plan 04 section 11 says the 2 active hours "include new preparation/recovery cost".  Both
  projections are computed and BOTH must pass before certification.

Safety
------
No-args prints help and exits 2.  Every dispatch action requires ``--authorization <marker>`` bound
to this protocol (another stage's marker is refused with exit 6).  The project-root STOP file is
checked before every child launch.  Nothing here deletes, overwrites or re-splits a historical run,
pool, gate or decision.  Heavy work always goes through the frozen lab CLI as a child of the
production interpreter, with the project-local cache environment and ``HF_HUB_OFFLINE`` /
``HF_DATASETS_OFFLINE`` set, so no arm can fetch weights implicitly.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

LAB = Path(__file__).resolve().parents[1]
PROJECT = LAB.parents[1]
PROD_PY = Path(r"C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe")

SCHEMA = "c-base-competence-v2-driver-20261001"
PROTOCOL = "C_BASELINE_COMPETENCE_V2"
TAG = "c_base_v2"
DATE = "20261001"

STOP = PROJECT / "STOP"
CAMPAIGN_LOCK = PROJECT / ".runtime/campaign.lock"
REPORT_DIR = LAB / "reports" / "c_base_competence_v2_20261001"
COST_BASIS = REPORT_DIR / "COST_BASIS_MEASURED.json"
DATA_VERSION = REPORT_DIR / "DATA_VERSION.json"
ARM_RECEIPTS = REPORT_DIR / "ARMS_RECEIPT.json"
CAP_LEDGER = REPORT_DIR / "CAP_LEDGER.json"
AUTHORED_CONFIGS = REPORT_DIR / "AUTHORED_CONFIGS.json"
ADMISSION_JSON = REPORT_DIR / "S2_ADMISSION.json"
DECISION_JSON = REPORT_DIR / "S2_DECISION.json"
DECISION_MD = REPORT_DIR / "S2_ANALYSIS.md"
LOG_PATH = REPORT_DIR / "campaign_log.jsonl"
PID_LOCK = LAB / ".runtime/c_base_competence_v2.pid"
#: read-only index of the frozen protocol's own CPU admission; never overwritten here
PROTOCOL_ADMISSION = PROJECT / "reports/research_audit_20261001/rev_001/S2_ADMISSION.json"

#: plan 04 section 1 exit-code convention; the parent must still read the structured receipts.
EXIT_OK, EXIT_USAGE, EXIT_PAUSED, EXIT_BUDGET, EXIT_FAILED, EXIT_BLOCKED = 0, 2, 3, 4, 5, 6

TERMINAL_INCOMPLETE = ("PAUSED", "BUDGET_EXHAUSTED", "BUDGET_OVERRUN", "FAILED", "RUNNING",
                       "LOADING", "NO_RECEIPT")
TRANSIENT = ("Main project STOP/lock exists",
             "Another compute process is listed by nvidia-smi",
             "Cannot establish exclusive GPU/render ownership")

ARM_ORDER = ("RANDOM_INIT", "PRETRAINED_INIT")
#: The single factor.  Nothing else may differ between these two values.
ARM_WEIGHT = {"RANDOM_INIT": None, "PRETRAINED_INIT": "ResNet18_Weights.IMAGENET1K_V1"}

#: Inherited field-by-field from every historical CubePlace 10,000-update run (c01_/d1_pool2_/
#: st_s1_/m1_exp10000_ manifests all agree).  ``max_seconds`` is deliberately absent: the admitted
#: per-model active budget comes from the measured cost basis so four trainings cannot silently
#: blow the campaign cap.
RECIPE = {"updates": 10000, "batch_size": 4, "learning_rate": 0.0001, "chunk_size": 16,
          "action_steps": 4, "dim_model": 128, "encoder_layers": 2, "checkpoint_every": 250,
          "device": "cuda", "purpose": "research", "resource_scope": "shared_project",
          "sampling_mode": "uniform", "task_reference": "goal_position_v1"}

#: New-cohort collection plan.  Plan 04 section 5 type A: expert generation attempts, each of which
#: costs one try whether or not the expert succeeds.
POOL_QUEUE_ID = f"{TAG}_cohort_{DATE}"
POOL_RUN_BASE = f"runs/expert/{TAG}_cohort_{DATE}_001"
POOL_DATASET = f"datasets/{TAG}_pool_{DATE}"
POOL_ATTEMPTS = 48
POOL_MIN_ACCEPTED_FAMILIES = 24          # frozen protocol DATA.minimum_base_families
POOL_SPLIT_SEED = 906099

#: Seed blocks.  Every value here is checked against the structured registry before use.
POOL_SEED_BASE = 906000
EVAL_SEED_BASE = 907000
PROBE_COLLECTION_SEED_BASE = 905990
PROBE_EVAL_SEED_BASE = 905970
PROBE_TRAIN_SEED = 886111

PROBE_COLLECTION_ATTEMPTS = 6
PROBE_TRAIN_UPDATES = 300
PROBE_TRAIN_MAX_SECONDS = 600
PROBE_EVAL_RESETS = 6
PROBE_RUN_COLLECTION = f"runs/expert/{TAG}_costprobe_collection_{DATE}_001"
PROBE_RUN_TRAINING = f"runs/training/{TAG}_costprobe_train_{DATE}_001"
PROBE_RUN_EVALUATION = f"runs/evaluation/{TAG}_costprobe_eval_{DATE}_001"
#: Timing-only reference checkpoint for the evaluation probe: same architecture and recipe as the
#: RANDOM_INIT arm, known to fail at full episode length (C01: 0/50), i.e. the pessimistic timing
#: case.  Read-only; the campaign never trains or evaluates from it.
PROBE_EVAL_CHECKPOINTS = ("runs/training/c01_small13_seed883101_20260930_001/checkpoints/step_010000",
                          "runs/training/c01_small13_seed883201_20260930_001/checkpoints/step_010000")
PROBE_TRAIN_DATASET = "datasets/m1_research_20260925_001"

#: A frozen recovery allowance, declared before any result, so "the cap includes preparation and
#: recovery cost" (plan 04 P-C) is not silently satisfied by an empty term.
RESUME_ALLOWANCE_SECONDS = 300.0
MIN_PER_MODEL_BUDGET_FLOOR = 300

#: Structured registries that define "already used".  Prose reports are deliberately not here.
REGISTRY_GLOBS = (
    ("lab_dataset_bundles", LAB, "datasets/*/bundle.json"),
    ("lab_expert_manifests", LAB, "runs/expert/*/manifest.json"),
    ("lab_evaluation_manifests", LAB, "runs/evaluation/*/manifest.json"),
    ("lab_runtime_evaluation_manifests", LAB, ".runtime/evaluation/*/manifest.json"),
    ("lab_training_manifests", LAB, "runs/training/*/manifest.json"),
    ("lab_runtime_training_manifests", LAB, ".runtime/training/*/manifest.json"),
    ("lab_dev_dataset_bundles", LAB, ".runtime/datasets/*/bundle.json"),
    ("lab_rehearsal_manifests", LAB, ".runtime/rehearsals/*/manifest.json"),
    ("lab_configs", LAB, "configs/**/*.json"),
    ("lab_plans", LAB, "plans/**/*.json"),
    ("project_configs", PROJECT, "configs/**/*.json"),
    ("project_plans", PROJECT, "plans/**/*.json"),
    ("project_run_manifests", PROJECT, "runs/**/manifest.json"),
    ("project_run_freezes", PROJECT, "runs/**/FREEZE.json"),
)
MAX_SCANNED_BYTES_PER_FILE = 8_000_000
SEED_VALUE_KEYS = {"seed", "seeds", "sampler_seed", "optimizer_seeds", "seed_base", "base_seed",
                   "reset_seed", "split_seed"}
REQUIRED_COST_COMPONENTS = ("collection_per_accepted_attempt",
                            "training_per_update_at_admitted_recipe",
                            "closed_loop_evaluation_per_home_reset")


# --------------------------------------------------------------------------------------------
# frozen protocol binding
# --------------------------------------------------------------------------------------------
def load_protocol_module():
    path = PROJECT / "research/generalization/cubeplace_competence_v2.py"
    if not path.is_file():
        return None, f"frozen protocol module absent: {path}"
    try:
        spec = importlib.util.spec_from_file_location("cubeplace_competence_v2_frozen", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:                                    # noqa: BLE001
        return None, f"frozen protocol module unreadable: {type(exc).__name__}: {exc}"
    return module, None


PROTOCOL_MODULE, PROTOCOL_IMPORT_ERROR = load_protocol_module()

EXPECTED_PROTOCOL_CONSTANTS = {
    "PROTOCOL": PROTOCOL, "ARMS": ARM_ORDER, "SEEDS": [886101, 886102], "UPDATES": 10000,
    "FINAL_STEP_LABEL": "step_010000", "HOME_RESETS_PER_MODEL": 50, "MODELS": 4,
    "EPISODES": 200, "CAP_HOURS": 2.0, "TASK": "cube_place", "PURPOSE": "research",
}


def protocol_drift():
    """Refuse to run if the frozen protocol constants moved underneath this driver."""
    if PROTOCOL_IMPORT_ERROR:
        return [PROTOCOL_IMPORT_ERROR]
    problems = []
    for name, expected in EXPECTED_PROTOCOL_CONSTANTS.items():
        actual = getattr(PROTOCOL_MODULE, name, None)
        if isinstance(expected, tuple):
            actual = tuple(actual or ())
        if actual != expected:
            problems.append(f"protocol constant drift in {name}: frozen={actual!r}, this driver "
                            f"was written against {expected!r}")
    gate = getattr(PROTOCOL_MODULE, "GATE", {}) or {}
    for key in ("each_candidate_seed_min_successes", "each_candidate_seed_of",
                "mean_advantage_over_matched_control_min_pp"):
        if key not in gate:
            problems.append(f"frozen gate field missing: {key}")
    return problems


def protocol_numbers():
    """Campaign size and gate, taken from the frozen protocol; refuses to invent them."""
    if PROTOCOL_IMPORT_ERROR:
        raise SystemExit(f"cannot run without the frozen protocol module: {PROTOCOL_IMPORT_ERROR}")
    module = PROTOCOL_MODULE
    return {"arms": tuple(module.ARMS), "seeds": list(module.SEEDS), "updates": int(module.UPDATES),
            "models": int(module.MODELS), "resets_per_model": int(module.HOME_RESETS_PER_MODEL),
            "episodes": int(module.EPISODES), "cap_hours": float(module.CAP_HOURS),
            "overhead_fraction": float(module.COST_BASIS["overhead_fraction"]),
            "gate": dict(module.GATE), "final_step_label": module.FINAL_STEP_LABEL,
            "weight_identity": dict(module.PRETRAINED_WEIGHT),
            "source": "research/generalization/cubeplace_competence_v2.py"}


# --------------------------------------------------------------------------------------------
# stdlib IO helpers (this module must import on a bare CPU interpreter for its fixture tests)
# --------------------------------------------------------------------------------------------
def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pool_identity(dataset_value):
    """The qualified pool's identity as the bundle itself declares it, recomputed from disk.

    ``DATA_VERSION`` stores the bundle's **payload** digest while a training manifest records
    ``sha256_file(bundle.json)``, the digest of the **file bytes** - two definitions of one file that
    can never be equal.  Comparing them directly made the pool requirement unsatisfiable, so every
    trained model was declared invalid however it was trained.  Recomputing the declared digest from
    the dataset the trainer actually pointed at keeps the check strict - a different pool yields a
    different digest - and a bundle whose payload no longer matches its own declaration returns None
    instead of passing.
    """
    if not dataset_value:
        return None
    path = Path(dataset_value)
    if not path.is_absolute():
        path = LAB / path
    bundle = path / "bundle.json"
    if not bundle.is_file():
        return None
    document = safe_json(bundle)
    payload, declared = document.get("payload"), document.get("sha256")
    if not isinstance(payload, dict) or not declared or digest(payload) != declared:
        return None
    return declared


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def safe_json(path):
    try:
        path = Path(path)
        return read_json(path) if path.is_file() else None
    except (OSError, ValueError):
        return None


def write_json(path, value, *, indent=1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".pending-{path.name}"
    temporary.write_text(json.dumps(value, indent=indent, sort_keys=True, ensure_ascii=False)
                         + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, path)
    return path


def log_event(payload):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(payload, at=utc_now()), default=str, ensure_ascii=False) + "\n")


def relative(path):
    try:
        return Path(path).resolve().relative_to(PROJECT).as_posix()
    except ValueError:
        return str(path)


def lab_relative(path):
    try:
        return Path(path).resolve().relative_to(LAB).as_posix()
    except ValueError:
        return str(path)


def resolve_path(value):
    """Accept a path given relative to the cwd, the project root or the lab root."""
    candidate = Path(str(value))
    if candidate.is_absolute():
        return candidate
    for base in (Path.cwd(), PROJECT, LAB):
        probe = base / candidate
        if probe.exists():
            return probe.resolve()
    return (PROJECT / candidate).resolve()


def campaign_digest12():
    """Identity of the frozen campaign binding, so an authorization marker can bind to it.

    Excludes ``max_seconds`` on purpose: that value is admitted by measurement and recorded in the
    cost basis and the cap ledger.  Includes the driver hash, so editing this file changes it.
    """
    numbers = protocol_numbers()
    binding = {
        "protocol": PROTOCOL, "driver_schema": SCHEMA,
        "arms": list(numbers["arms"]), "arm_weights": ARM_WEIGHT, "seeds": numbers["seeds"],
        "updates": numbers["updates"], "models": numbers["models"],
        "resets_per_model": numbers["resets_per_model"], "episodes": numbers["episodes"],
        "cap_hours": numbers["cap_hours"], "gate": numbers["gate"], "recipe": RECIPE,
        "pool": {"queue_id": POOL_QUEUE_ID, "attempts": POOL_ATTEMPTS,
                 "min_accepted_families": POOL_MIN_ACCEPTED_FAMILIES, "seed_base": POOL_SEED_BASE,
                 "split_seed": POOL_SPLIT_SEED, "run": POOL_RUN_BASE, "dataset": POOL_DATASET},
        "evaluation_seed_base": EVAL_SEED_BASE,
        "probe": {"collection_seed_base": PROBE_COLLECTION_SEED_BASE,
                  "evaluation_seed_base": PROBE_EVAL_SEED_BASE, "train_seed": PROBE_TRAIN_SEED,
                  "collection_attempts": PROBE_COLLECTION_ATTEMPTS,
                  "train_updates": PROBE_TRAIN_UPDATES, "evaluation_resets": PROBE_EVAL_RESETS,
                  "train_dataset": PROBE_TRAIN_DATASET,
                  "evaluation_checkpoints": list(PROBE_EVAL_CHECKPOINTS)},
        "pretrained_weight": numbers["weight_identity"],
        "resume_allowance_seconds": RESUME_ALLOWANCE_SECONDS,
        "driver_sha256": sha256_file(Path(__file__).resolve()),
        "protocol_module_sha256": sha256_file(PROJECT / "research/generalization/"
                                              "cubeplace_competence_v2.py"),
    }
    return digest(binding)[:12], binding


# --------------------------------------------------------------------------------------------
# structured registry: every seed and every family already in use
# --------------------------------------------------------------------------------------------
def iter_seed_values(node, chain=""):
    """Yield (key, int value, json path) for seed-like keys anywhere in a JSON tree."""
    if isinstance(node, dict):
        for key, value in node.items():
            items = value if isinstance(value, list) else [value]
            if str(key) in SEED_VALUE_KEYS:
                for item in items:
                    if type(item) is int:
                        yield str(key), item, f"{chain}.{key}"
            for item in items:
                yield from iter_seed_values(item, f"{chain}.{key}")
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from iter_seed_values(item, f"{chain}[{index}]")


def harvest_registry(targets=None):
    """Read every structured registry once, reporting the denominator honestly.

    Returns seed locations, family/group locations, per-pool summaries and per-run summaries.
    ``targets`` is injectable so the fixture tests can harvest a temporary tree.
    """
    seeds, groups, pools, runs = {}, {}, [], []
    scanned = skipped = unreadable = 0
    names = []
    for name, base, pattern in (targets or REGISTRY_GLOBS):
        names.append(name)
        base = Path(base)
        if not base.is_dir():
            continue
        for path in sorted(base.glob(pattern)):
            if not path.is_file():
                continue
            try:
                if path.stat().st_size > MAX_SCANNED_BYTES_PER_FILE:
                    skipped += 1
                    continue
                document = read_json(path)
            except (OSError, ValueError):
                unreadable += 1
                continue
            scanned += 1
            try:
                location = path.resolve().relative_to(PROJECT).as_posix()
            except ValueError:
                location = path.as_posix()
            for key, value, _chain in iter_seed_values(document):
                seeds.setdefault(value, set()).add(f"{location}#{key}")
            if path.name == "bundle.json" and isinstance(document, dict):
                payload = document.get("payload") or {}
                attempts = payload.get("attempts") or []
                rows = payload.get("episodes") or []
                attempt_seeds = sorted({row["seed"] for row in attempts
                                         if isinstance(row.get("seed"), int)})
                base_seeds = sorted({row["base_seed"] for row in attempts
                                     if isinstance(row.get("base_seed"), int)})
                family_hashes = sorted({row["group"] for row in rows
                                        if isinstance(row.get("group"), str)})
                pools.append({"dataset": path.parent.name, "bundle": location,
                              "purpose": payload.get("purpose"),
                              "split_seed": payload.get("split_seed"),
                              "attempts": len(attempts), "accepted": len(rows),
                              "seeds": attempt_seeds, "base_seeds": base_seeds,
                              "families": len(family_hashes), "family_hashes": family_hashes,
                              "sha256": document.get("sha256")})
                for row in attempts:
                    for field in ("seed", "base_seed"):
                        if isinstance(row.get(field), int):
                            seeds.setdefault(row[field], set()).add(f"{location}#attempt.{field}")
                for row in rows:
                    if isinstance(row.get("group"), str):
                        groups.setdefault(row["group"], set()).add(location)
            elif path.name == "manifest.json":
                identity = document.get("identity") or {}
                run_seeds = document.get("seeds")
                if isinstance(run_seeds, list):
                    for value in run_seeds:
                        if isinstance(value, int):
                            seeds.setdefault(value, set()).add(f"{location}#seeds")
                training = identity.get("training") if isinstance(identity, dict) else None
                if isinstance(training, dict):
                    for field in ("seed", "sampler_seed"):
                        if isinstance(training.get(field), int):
                            seeds.setdefault(training[field], set()).add(
                                f"{location}#training.{field}")
                if isinstance(identity, dict) and isinstance(identity.get("spec"), dict):
                    runs.append({"manifest": location, "kind": path.parent.parent.name,
                                 "run": path.parent.name, "purpose": identity.get("purpose"),
                                 "reset_profile": identity.get("reset_profile"),
                                 "task": identity["spec"].get("task"),
                                 "seeds_first_last": (list(run_seeds)[:1] + list(run_seeds)[-1:])
                                 if isinstance(run_seeds, list) else []})
    return {"schema": "c-base-v2-registry-v1", "harvested_utc": utc_now(),
            "registry_names": names, "files_scanned": scanned,
            "files_skipped_over_size": skipped, "files_unreadable": unreadable,
            "seeds": {key: sorted(values) for key, values in sorted(seeds.items())},
            "groups": {key: sorted(values) for key, values in groups.items()},
            "pools": pools, "runs": runs}


def seed_blocks():
    """Every seed value this campaign intends to use, with the reason for each block."""
    numbers = protocol_numbers()
    blocks = [
        {"purpose": "campaign optimizer seeds (one per arm x seed)",
         "values": list(numbers["seeds"]), "owner": "training"},
        {"purpose": "new home pool base reset seeds (one physical family each)",
         "start": POOL_SEED_BASE, "count": POOL_ATTEMPTS, "owner": "pool"},
        {"purpose": "fresh home evaluation resets, one disjoint window per model",
         "start": EVAL_SEED_BASE, "count": numbers["models"] * numbers["resets_per_model"],
         "owner": "evaluation"},
        {"purpose": "cost-probe expert collection attempts (timing only)",
         "start": PROBE_COLLECTION_SEED_BASE, "count": PROBE_COLLECTION_ATTEMPTS, "owner": "probe"},
        {"purpose": "cost-probe closed-loop evaluation resets (timing only)",
         "start": PROBE_EVAL_SEED_BASE, "count": PROBE_EVAL_RESETS, "owner": "probe"},
        {"purpose": "cost-probe training seed and sampler seed (timing only)",
         "values": [PROBE_TRAIN_SEED, PROBE_TRAIN_SEED + 1], "owner": "probe"},
        {"purpose": "pool split seed", "values": [POOL_SPLIT_SEED], "owner": "pool"},
    ]
    expanded = []
    for block in blocks:
        values = block.get("values")
        if values is None:
            values = list(range(block["start"], block["start"] + block["count"]))
        expanded.append({**block, "values": values, "first": values[0], "last": values[-1],
                         "size": len(values)})
    return expanded


def authored_config_index():
    """This campaign's own configs, hash-bound, so its seeds are not their own collisions.

    The frozen protocol's ``seed_occupancy_check()`` treats any structured config mentioning a
    campaign seed as occupied, so a campaign that writes configs into ``configs/`` would otherwise
    report itself as a blocker after its first unit.  A hit is benign only when the path is
    registered here, the recorded sha256 still matches, and the file name belongs to this campaign;
    a registered path whose bytes changed is a collision, so this cannot launder a foreign config.
    """
    record = safe_json(AUTHORED_CONFIGS) or {"protocol": PROTOCOL, "files": []}
    index = {}
    for row in record.get("files", []):
        path = PROJECT / row["path"]
        entry = {"sha256": row.get("sha256"), "purpose": row.get("purpose"),
                 "absent": not path.is_file()}
        entry["matches"] = (not entry["absent"]) and sha256_file(path) == row.get("sha256")
        index[Path(row["path"]).as_posix()] = entry
    return record, index


def register_authored_config(path, purpose):
    record, _existing = authored_config_index()
    entry = {"path": relative(path), "sha256": sha256_file(path), "purpose": purpose,
             "registered_utc": utc_now()}
    files = [row for row in record.get("files", []) if row.get("path") != entry["path"]]
    files.append(entry)
    files.sort(key=lambda row: str(row["path"]))
    write_json(AUTHORED_CONFIGS, {"schema": "c-base-v2-authored-configs-v1", "protocol": PROTOCOL,
                                  "campaign_digest12": campaign_digest12()[0], "files": files})
    return entry


def is_own_output(location):
    """True for registry entries produced by this campaign itself (its runs, pool and configs).

    The match is on any path component carrying this campaign's tag, because the registry stores
    files such as ``datasets/c_base_v2_pool_20261001/bundle.json`` whose file name alone says
    nothing about who authored them.
    """
    path = Path(str(location).split("#")[0])
    if any(str(part).lower().startswith(f"{TAG}_") for part in path.parts):
        return True
    normalised = str(path).replace("\\", "/")
    return normalised.startswith(("extensions/manipulation_lab/.runtime/",
                                  "extensions/manipulation_lab/reports/"
                                  "c_base_competence_v2_20261001/"))


def authored_entry_for_reported_path(authored, location):
    """Resolve the protocol's occupancy pointer back to the config file and its registry entry.

    ``seed_occupancy_check()`` reports a hit as ``<file>.json.<key>`` - a JSON path inside the file, so
    the ``.seed`` suffix is the name of the key that held the seed, not a marker file.  The authored
    registry is keyed by the project-relative posix path of the file.  Comparing the two verbatim could
    never match, which made a campaign's own configs count as somebody else's occupancy and refused any
    dispatch after the first one wrote a config.  Truncating at ``.json`` and relativising recovers the
    file; an unregistered or foreign file still resolves to no entry and stays a collision.
    """
    cut = str(location).find(".json")
    if cut == -1:
        return None, None
    path = Path(str(location)[:cut + len(".json")])
    # The chain dispatches this driver with cwd inside the lab, so the protocol's report may arrive
    # either project-relative or absolute; resolving a relative path against the current directory
    # would put it under extensions/manipulation_lab/extensions/... and match nothing.
    if not path.is_absolute():
        path = PROJECT / path
    try:
        relative_path = path.resolve().relative_to(PROJECT.resolve()).as_posix()
    except ValueError:
        relative_path = path.as_posix()
    return authored.get(relative_path), relative_path


def seed_cleanliness(registry, *, protocol_module=None):
    """Campaign seed plan vs the structured registry, plus the frozen protocol's own rule."""
    protocol_module = protocol_module if protocol_module is not None else PROTOCOL_MODULE
    numbers = protocol_numbers()
    _record, authored = authored_config_index()
    collisions, self_authored, blockers = [], [], []
    if protocol_module is not None:
        for hit in protocol_module.seed_occupancy_check().get("collisions", []):
            location = str(hit["path"])
            entry, resolved = authored_entry_for_reported_path(authored, location)
            if entry is not None and entry.get("matches") \
                    and Path(resolved).name.startswith(f"{TAG}_"):
                self_authored.append({"seed": hit["seed"], "path": location,
                                      "resolved_config": resolved,
                                      "rule": "frozen protocol seed_occupancy_check",
                                      "reason": "authored by this campaign; hash matches"})
                continue
            collisions.append({"seed": hit["seed"], "path": location,
                               "rule": "frozen protocol seed_occupancy_check",
                               "reason": "occupied by a config this campaign did not author"})
    planned = {}
    for block in seed_blocks():
        for value in block["values"]:
            planned.setdefault(value, []).append(block["owner"])
    for value, locations in registry.get("seeds", {}).items():
        if value not in planned:
            continue
        for location in locations:
            path = Path(str(location).split("#")[0])
            entry = authored.get(path.as_posix())
            if entry is not None and entry.get("matches") and path.name.startswith(f"{TAG}_"):
                self_authored.append({"seed": value, "path": location, "rule": "driver block scan",
                                      "reason": "authored by this campaign; hash matches"})
                continue
            if entry is not None and not entry.get("matches"):
                collisions.append({"seed": value, "path": location, "rule": "driver block scan",
                                   "reason": "registered as this campaign's own config but the "
                                             "current bytes differ from the registered hash"})
                continue
            if path.name.startswith(f"{TAG}_") or is_own_output(location):
                self_authored.append({"seed": value, "path": location, "rule": "driver block scan",
                                      "reason": "this campaign's own run manifest or pool"})
                continue
            collisions.append({"seed": value, "path": location, "rule": "driver block scan",
                               "reason": "not this campaign's own output"})
    if collisions:
        blockers.append(f"seed collision against the structured registry: {collisions[:5]}")
    return {"schema": "c-base-v2-seed-cleanliness-v1", "campaign_seeds": numbers["seeds"],
            "planned_seed_values": sorted(planned), "planned_seed_count": len(planned),
            "collisions": collisions, "clean": not collisions,
            "self_authored_hits": self_authored, "blockers": blockers,
            "authored_config_count": len(authored)}


def family_disjointness(registry, *, pool_dataset=None, pool_seeds=None):
    """Prove the new pool is a NEW family, disjoint from every historical pool.

    Family = generation queue + base reset seed (frozen protocol DATA.family_rule; plan 04 section
    6).  Two independent proofs: (1) no base reset seed of the new pool appears in any structured
    registry entry that is not this campaign's own output; (2) no family/group hash of the new pool
    collides with a hash in any other bundle - inside ``dataset.build_dataset`` the group is
    ``digest({task contract, seed})``, so a reused physical reset cannot be relabelled into a new
    family by renaming the episode.
    """
    groups = registry.get("groups", {})
    excluded = []
    for pool in registry.get("pools", []):
        excluded.append({
            "dataset": pool["dataset"], "purpose": pool["purpose"], "attempts": pool["attempts"],
            "accepted": pool["accepted"],
            "seed_range": [pool["seeds"][0], pool["seeds"][-1]] if pool["seeds"] else None,
            "base_seed_range": ([pool["base_seeds"][0], pool["base_seeds"][-1]]
                                 if pool["base_seeds"] else None),
            "distinct_families": pool["families"],
            "excluded_because": ("historical pool already exposed to earlier candidates; the frozen "
                                 "protocol forbids re-splitting it into a pseudo-blind set")})
    plan_collisions = []
    registry_seeds = registry.get("seeds", {})
    for block in seed_blocks():
        if block["owner"] not in ("pool", "evaluation"):
            continue
        for value in block["values"]:
            for location in registry_seeds.get(value, ()):
                if is_own_output(location):
                    continue
                plan_collisions.append({"seed": value, "path": location, "owner": block["owner"]})
    new_pool, pool_collisions, duplicates = None, [], []
    attempt_seeds = sorted(set(pool_seeds or ()))
    if pool_dataset is not None:
        bundle = safe_json(Path(pool_dataset) / "bundle.json") or {}
        payload = bundle.get("payload") or {}
        attempts = payload.get("attempts") or []
        rows = payload.get("episodes") or []
        attempt_seeds = sorted({row["seed"] for row in attempts if isinstance(row.get("seed"), int)})
        families = sorted({row["group"] for row in rows if isinstance(row.get("group"), str)})
        new_pool = {"dataset": lab_relative(pool_dataset), "attempts": len(attempts),
                    "accepted": len(rows), "attempt_seeds": attempt_seeds, "families": len(families),
                    "bundle_sha256": bundle.get("sha256"),
                    "split_seed": payload.get("split_seed"),
                    "splits": {name: len(ids) for name, ids in (payload.get("splits") or {}).items()}}
        own_bundle = str((Path(pool_dataset) / "bundle.json").resolve())
        for group in families:
            others = [loc for loc in groups.get(group, ())
                      if str((PROJECT / str(loc).split("#")[0]).resolve()) != own_bundle]
            if others:
                pool_collisions.append({"family_hash": group[:20], "also_used_by": others[:3]})
        counts = {}
        for row in attempts:
            counts[row.get("seed")] = counts.get(row.get("seed"), 0) + 1
        duplicates = sorted([seed for seed, count in counts.items() if count > 1])
    disjoint = not (plan_collisions or pool_collisions or duplicates)
    return {"schema": "c-base-v2-family-disjointness-v1",
            "family_definition": "generation queue + base reset seed; a shifted derivative keeps "
                                 "its base family",
            "new_family": POOL_QUEUE_ID,
            "planned_base_reset_seeds": {"first": POOL_SEED_BASE,
                                         "last": POOL_SEED_BASE + POOL_ATTEMPTS - 1,
                                         "count": POOL_ATTEMPTS},
            "actual_pool_attempt_seeds": attempt_seeds,
            "minimum_base_families_required": POOL_MIN_ACCEPTED_FAMILIES,
            "excluded_existing_families": excluded, "excluded_family_count": len(excluded),
            "seed_plan_collisions": plan_collisions, "pool_collisions": pool_collisions,
            "pool_duplicate_attempt_seeds": duplicates, "new_pool": new_pool,
            "disjoint": disjoint,
            "proof": (["registry seed scan over every structured registry named in REGISTRY_GLOBS",
                       "family/group hash comparison against every dataset bundle",
                       "group is digest({task contract, seed}) inside dataset.build_dataset, so a "
                       "reused physical reset cannot be relabelled into a new family"]
                      if disjoint else
                      ["collisions present; see seed_plan_collisions / pool_collisions / "
                       "pool_duplicate_attempt_seeds"])}


# --------------------------------------------------------------------------------------------
# authorization
# --------------------------------------------------------------------------------------------
def authorization_state(value, *, required_action="dispatch"):
    """Bind an authorization marker to THIS protocol; another stage's marker is refused."""
    if not value:
        return {"granted": False,
                "reason": f"no --authorization argument (required action: {required_action})"}
    path = resolve_path(value)
    if not path.is_file():
        return {"granted": False, "reason": f"authorization file absent: {path}"}
    record = safe_json(path)
    if not isinstance(record, dict):
        return {"granted": False, "reason": f"authorization unreadable or not a JSON object: {path}"}
    protocols = {str(record.get(key) or "") for key in ("protocol", "protocol_id", "protocol_name")}
    if PROTOCOL not in protocols:
        named = sorted(p for p in protocols if p)
        label = ", ".join(named) if named else "no protocol at all"
        return {"granted": False, "path": str(path),
                "reason": f"authorization is bound to {label}, not {PROTOCOL}; a stage cannot be "
                          "dispatched on another stage's marker"}
    if record.get("execution_enabled") is not True:
        return {"granted": False, "path": str(path),
                "reason": f"authorization has execution_enabled != true: {path}"}
    if not record.get("authorized_by_user"):
        return {"granted": False, "path": str(path),
                "reason": f"authorization carries no authorized_by_user: {path}"}
    actions = {str(item) for item in (record.get("authorized_actions") or [])}
    accepted = {"dispatch", required_action, required_action.strip("-"),
                required_action.strip("-").replace("-", "_"), "full_campaign", "full_pilot", "all",
                "cost_probe_and_campaign", "s2_dispatch"}
    if not actions or not (actions & accepted):
        return {"granted": False, "path": str(path),
                "reason": f"authorized_actions {sorted(actions)} do not grant "
                          f"{sorted(accepted)}"}
    digest12, _ = campaign_digest12()
    bound = (record.get("protocol_digest12") or record.get("campaign_digest12")
             or record.get("protocol_digest"))
    if bound and digest12 not in str(bound):
        return {"granted": False, "path": str(path),
                "reason": f"authorization digest {bound} does not bind this campaign (this driver "
                          f"computes digest12={digest12}); re-issue the marker"}
    return {"granted": True, "path": str(path), "sha256": sha256_file(path),
            "actions": sorted(actions), "digest12": digest12, "digest_bound": bool(bound),
            "cap_hours_in_marker": record.get("cap_hours"), "record_fields": sorted(record)}


# --------------------------------------------------------------------------------------------
# cost: projection, certification, measurement record
# --------------------------------------------------------------------------------------------
def project_cost(components, *, models, updates, resets_per_model, planned_attempts,
                 overhead_fraction, cap_hours, preparation_seconds=0.0, probe_seconds=0.0,
                 resume_allowance=RESUME_ALLOWANCE_SECONDS):
    """Pure arithmetic from measured seconds to a certification.

    Refuses to certify when any required component is absent, not MEASURED, or carries no positive
    finite upper bound.  A missing term is reported as missing, never filled with zero.
    """
    components = components or {}
    reasons, values = [], {}
    for name in REQUIRED_COST_COMPONENTS:
        component = components.get(name)
        if not isinstance(component, dict):
            reasons.append(f"required cost component absent: {name}")
            continue
        if component.get("status") != "MEASURED":
            reasons.append(f"required cost component is not MEASURED: {name} "
                           f"(status={component.get('status')!r})")
            continue
        upper = component.get("seconds_upper_bound")
        if isinstance(upper, bool) or not isinstance(upper, (int, float)) \
                or not math.isfinite(float(upper)) or float(upper) <= 0:
            reasons.append(f"required cost component has no positive finite seconds_upper_bound: "
                           f"{name} ({upper!r})")
            continue
        values[name] = float(upper)
    projection = {"measured_units": {name: {"seconds_upper_bound": round(value, 6),
                                            "basis": (components.get(name) or {}).get("basis")}
                                     for name, value in values.items()},
                  "required_components": list(REQUIRED_COST_COMPONENTS),
                  "missing_or_unmeasured": [name for name in REQUIRED_COST_COMPONENTS
                                            if name not in values]}
    if reasons:
        return {"certified": False, "reasons": reasons, "projection": projection,
                "governing_definition": "the stricter of the two documented definitions",
                "definitions": cost_definitions()}
    per_model_train = updates * values["training_per_update_at_admitted_recipe"]
    per_model_eval = resets_per_model * values["closed_loop_evaluation_per_home_reset"]
    core = models * (per_model_train + per_model_eval)
    overhead = core * float(overhead_fraction)
    excluding_collection = core + overhead
    collection = planned_attempts * values["collection_per_accepted_attempt"]
    including_preparation = (excluding_collection + collection + float(preparation_seconds)
                             + float(probe_seconds) + float(resume_allowance))
    cap_seconds = float(cap_hours) * 3600.0
    admitted = int((cap_seconds / (1.0 + float(overhead_fraction)) - models * per_model_eval)
                   // models)
    projection.update({
        "models": models, "updates": updates, "resets_per_model": resets_per_model,
        "planned_collection_attempts": planned_attempts,
        "overhead_fraction": float(overhead_fraction), "cap_hours": float(cap_hours),
        "cap_seconds": cap_seconds,
        "per_model_training_seconds": round(per_model_train, 3),
        "per_model_evaluation_seconds": round(per_model_eval, 3),
        "campaign_core_seconds": round(core, 3), "overhead_seconds": round(overhead, 3),
        "collection_seconds": round(collection, 3),
        "preparation_seconds": round(float(preparation_seconds), 3),
        "probe_seconds": round(float(probe_seconds), 3),
        "resume_allowance_seconds": round(float(resume_allowance), 3),
        "projected_active_hours_excluding_collection": round(excluding_collection / 3600, 4),
        "projected_active_hours_including_preparation": round(including_preparation / 3600, 4),
        "time_admissible_excluding_collection": excluding_collection <= cap_seconds,
        "time_admissible_including_preparation": including_preparation <= cap_seconds,
        "admitted_per_model_max_seconds": admitted,
        "arithmetic": (f"{models} x ({updates} updates x "
                       f"{values['training_per_update_at_admitted_recipe']:.6f} s/update + "
                       f"{resets_per_model} resets x "
                       f"{values['closed_loop_evaluation_per_home_reset']:.6f} s/reset) = {core:.1f} s"
                       f"; x (1+{overhead_fraction}) = {excluding_collection:.1f} s; + collection "
                       f"{collection:.1f} s + preparation {float(preparation_seconds):.1f} s + probe "
                       f"{float(probe_seconds):.1f} s + recovery allowance "
                       f"{float(resume_allowance):.1f} s = {including_preparation:.1f} s against a "
                       f"cap of {cap_seconds:.0f} s; admitted per-model active budget = "
                       f"floor(({cap_seconds:.0f} / (1+{overhead_fraction}) - {models} x "
                       f"{per_model_eval:.1f}) / {models}) = {admitted} s")})
    if excluding_collection > cap_seconds:
        reasons.append("projection EXCLUDING collection exceeds the cap (the frozen protocol's own "
                       "admissibility test)")
    if including_preparation > cap_seconds:
        reasons.append("projection INCLUDING collection/preparation/probe/recovery exceeds the cap "
                       "(plan 04 section 11 P-C: the cap includes new preparation cost)")
    if admitted < MIN_PER_MODEL_BUDGET_FLOOR:
        reasons.append(f"admitted per-model active budget {admitted}s is below the "
                       f"{MIN_PER_MODEL_BUDGET_FLOOR}s floor needed for {updates} updates plus the "
                       "budget reserves")
    return {"certified": not reasons, "reasons": reasons, "projection": projection,
            "governing_definition": "the stricter of the two documented definitions",
            "definitions": cost_definitions()}


def cost_definitions():
    return {"excluding_collection":
            "research/generalization/cubeplace_competence_v2.estimate() projects training + "
            "evaluation and names its field projected_active_hours_excluding_collection",
            "including_preparation":
            "plans/20261001_evidence_repair_and_research/04_ACCEPTANCE_AND_PROTOCOL_SPEC.md section "
            "11 P-C: '2 active hours; includes new preparation/recovery cost'"}


def read_cost_basis(path=None):
    """Load the measured cost basis and recompute its arithmetic (evidence, not assertion).

    Resolved at call time: a default bound to the module constant keeps reading the production file
    even after a caller redirects COST_BASIS, which made the analyse path untestable.
    """
    path = Path(path or COST_BASIS)
    record = safe_json(path)
    if not isinstance(record, dict):
        return {"exists": False, "path": str(path), "certified": False,
                "reasons": [f"no measured cost basis at {relative(path)}; run --cost-probe before "
                            "any certification"],
                "recompute_matches": None, "components": {}, "projection": {},
                "admitted_per_model_max_seconds": None}
    numbers = protocol_numbers()
    components = record.get("components") or {}
    preparation = components.get("dataset_preparation_seconds")
    preparation_seconds = float(preparation.get("seconds_total") or 0.0) \
        if isinstance(preparation, dict) else 0.0
    recomputed = project_cost(components, models=numbers["models"], updates=numbers["updates"],
                              resets_per_model=numbers["resets_per_model"],
                              planned_attempts=POOL_ATTEMPTS,
                              overhead_fraction=numbers["overhead_fraction"],
                              cap_hours=numbers["cap_hours"],
                              preparation_seconds=preparation_seconds,
                              probe_seconds=float(record.get("probe_active_seconds") or 0.0))
    stored, fresh = record.get("projection") or {}, recomputed["projection"]
    checks = ("per_model_training_seconds", "per_model_evaluation_seconds", "campaign_core_seconds",
              "projected_active_hours_excluding_collection",
              "projected_active_hours_including_preparation", "admitted_per_model_max_seconds")
    mismatch = [name for name in checks
                if not isinstance(stored.get(name), (int, float))
                or not isinstance(fresh.get(name), (int, float))
                or abs(float(stored[name]) - float(fresh[name])) > 1e-3]
    reasons = list(recomputed["reasons"])
    if mismatch:
        reasons.append(f"stored projection does not recompute from the stored raw measurements: "
                       f"{mismatch}")
    digest12, _ = campaign_digest12()
    if record.get("campaign_digest12") != digest12:
        reasons.append(f"cost basis was measured for a different campaign binding "
                       f"({record.get('campaign_digest12')} != {digest12}); re-run --cost-probe")
    return {"exists": True, "path": str(path),
            "certified": bool(recomputed["certified"])
            and bool((record.get("certification") or {}).get("certified")) and not reasons,
            "reasons": reasons, "recompute_matches": not mismatch,
            "recorded_certified": bool((record.get("certification") or {}).get("certified")),
            "components": components, "projection": stored,
            "admitted_per_model_max_seconds": stored.get("admitted_per_model_max_seconds"),
            "created_utc": record.get("created_utc"),
            "campaign_digest12": record.get("campaign_digest12"), "recomputed": recomputed}


def measured_dataset_preparation(*, planned_attempts):
    """Data-preparation cost measured from the lab's own historical prepare receipts, never assumed."""
    observations = []
    for receipt in sorted(LAB.glob("datasets/*/progress.json")):
        row = safe_json(receipt)
        if not row or row.get("stage") != "prepare" or row.get("status") != "COMPLETE":
            continue
        elapsed = row.get("elapsed_seconds")
        if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool) and elapsed > 0:
            observations.append({"dataset": receipt.parent.name, "elapsed_seconds": float(elapsed),
                                 "accepted": int(row.get("accepted") or 0),
                                 "attempted": int(row.get("attempted") or 0),
                                 "receipt": relative(receipt)})
    if not observations:
        return {"status": "NOT_MEASURED",
                "reason": "no COMPLETE prepare receipt exists in the lab tree, so the data "
                          "preparation cost is unmeasured", "seconds_total": 0.0,
                "observations": []}
    largest = max(item["accepted"] for item in observations) or 1
    scale = max(1.0, float(planned_attempts) / largest)
    return {"status": "MEASURED_FROM_HISTORICAL_RECEIPTS",
            "seconds_total": round(max(item["elapsed_seconds"] for item in observations) * scale, 3),
            "scaling": f"max observed prepare seconds x ({planned_attempts} planned attempts / "
                       f"largest observed accepted pool {largest})",
            "observations": observations}


# --------------------------------------------------------------------------------------------
# arms: spec construction, unit table, receipts, the load-bearing evidence check
# --------------------------------------------------------------------------------------------
def arm_weight(arm):
    if arm not in ARM_WEIGHT:
        raise ValueError(f"unknown arm {arm!r}; the frozen arms are {list(ARM_WEIGHT)}")
    return ARM_WEIGHT[arm]


def arm_config(arm, seed, *, max_seconds, updates=None,
               pretrained_backbone_weights="__frozen__"):
    """One TrainSpec config.  The ONLY difference between arms is the weight knob."""
    if pretrained_backbone_weights == "__frozen__":
        pretrained = arm_weight(arm)
    else:
        pretrained = pretrained_backbone_weights
        if pretrained != arm_weight(arm):
            raise ValueError(
                f"arm {arm} must use pretrained_backbone_weights={arm_weight(arm)!r} but the caller "
                f"asked for {pretrained!r}: two arms resolving to the same initialisation would make "
                "the comparison meaningless, so this is refused")
    if type(seed) is not int or seed < 1:
        raise ValueError("seed must be a positive int")
    if type(max_seconds) is not int or max_seconds < 1:
        raise ValueError("max_seconds must be a positive int")
    numbers = protocol_numbers()
    spec = dict(RECIPE)
    spec["updates"] = int(updates if updates is not None else numbers["updates"])
    spec["seed"] = seed
    spec["sampler_seed"] = seed + 1
    spec["max_seconds"] = max_seconds
    spec["pretrained_backbone_weights"] = pretrained
    dropped = set(RECIPE) - set(spec)
    if dropped:
        raise ValueError(f"recipe fields dropped: {sorted(dropped)}")
    return spec


def units():
    """The four models, in a fixed order, each with its own disjoint fresh reset window."""
    numbers = protocol_numbers()
    out = []
    for seed in numbers["seeds"]:
        for arm in ARM_ORDER:
            index = len(out)
            stem = f"{TAG}_{arm.lower()}_seed{seed}_{DATE}"
            out.append({
                "id": f"{arm}_seed{seed}", "arm": arm, "seed": seed, "index": index,
                "pretrained_backbone_weights": arm_weight(arm),
                "config": f"configs/{TAG}_{arm.lower()}_seed{seed}_{DATE}.json",
                "train_run": f"runs/training/{stem}_001",
                "eval_run": f"runs/evaluation/{stem}_home_001",
                "checkpoint": f"runs/training/{stem}_001/checkpoints/{numbers['final_step_label']}",
                "reset_seeds": list(range(EVAL_SEED_BASE + index * numbers["resets_per_model"],
                                         EVAL_SEED_BASE + (index + 1) * numbers["resets_per_model"])),
                "matched_control": f"RANDOM_INIT_seed{seed}"})
    return out


def unit_by_id(model_id):
    all_units = units()
    for unit in all_units:
        if unit["id"] == str(model_id) or unit["id"].lower() == str(model_id).lower():
            return unit
    raise ValueError(f"unknown model id {model_id!r}; valid ids: {[u['id'] for u in all_units]}")


def read_progress(run_path):
    return safe_json(LAB / run_path / "progress.json") or {}


def attempt_state(run_path):
    if not (LAB / run_path / "manifest.json").is_file():
        return "absent"
    status = read_progress(run_path).get("status")
    if status == "COMPLETE":
        return "done"
    if status == "FAILED":
        return "failed"
    return "partial"


def select_attempt(base_run):
    """A completed attempt always wins; a FAILED attempt stays as evidence under a fresh suffix."""
    prefix = base_run.rsplit("_", 1)[0]
    number, existing = 1, []
    while (LAB / f"{prefix}_{number:03d}").exists():
        existing.append(f"{prefix}_{number:03d}")
        number += 1
    for candidate in reversed(existing):
        if attempt_state(candidate) == "done":
            return candidate
    return f"{prefix}_{number:03d}"


def unit_paths(unit):
    train_run = select_attempt(unit["train_run"])
    eval_run = select_attempt(unit["eval_run"])
    numbers = protocol_numbers()
    return (train_run, eval_run,
            f"{train_run}/checkpoints/{numbers['final_step_label']}")


def training_complete(unit):
    numbers = protocol_numbers()
    train_run, _eval, _checkpoint = unit_paths(unit)
    progress = read_progress(train_run)
    return (progress.get("stage") == "train" and progress.get("status") == "COMPLETE"
            and int(progress.get("done") or 0) >= numbers["updates"]
            and (LAB / train_run / "checkpoints" / numbers["final_step_label"]).is_dir())


def evaluation_receipt(run_path, *, planned=None):
    """Read the child's own structured receipt; absence is never an implicit pass.

    A budget-stopped child leaves ``budget_partial_*.npz`` artifacts (evaluation.py writes them and
    breaks the loop without counting the job as a policy failure): such a run is an incomplete job
    and can never be reported as complete, however many episodes it did commit.
    """
    planned = int(planned or protocol_numbers()["resets_per_model"])
    progress = read_progress(run_path)
    run_dir = LAB / run_path
    if not progress:
        return {"status": "NO_RECEIPT", "done": 0, "planned": planned, "complete": False,
                "budget_compliant": None, "elapsed_seconds": None, "budget_seconds": None,
                "budget_partial_artifacts": [], "episodes_committed": 0, "successes": None,
                "failures": None, "run": str(run_path)}
    done = int(progress.get("done") or 0)
    total = int(progress.get("total") or planned)
    elapsed, budget = progress.get("elapsed_seconds"), progress.get("budget_seconds")
    partial = sorted(p.name for p in run_dir.glob("budget_partial_*.npz")) if run_dir.is_dir() else []
    committed = len([p for p in run_dir.glob("episodes/*") if p.is_dir()]) if run_dir.is_dir() else 0
    complete = (progress.get("stage") == "evaluate" and progress.get("status") == "COMPLETE"
                and done >= total and committed >= total and not partial)
    return {"status": progress.get("status"), "done": done, "planned": total,
            "complete": bool(complete),
            "budget_compliant": (float(elapsed) <= float(budget))
            if isinstance(elapsed, (int, float)) and isinstance(budget, (int, float)) else None,
            "elapsed_seconds": elapsed, "budget_seconds": budget,
            "budget_partial_artifacts": partial, "episodes_committed": committed,
            "successes": progress.get("successes"), "failures": progress.get("failures"),
            "run": str(run_path)}


def evaluation_complete(unit):
    return evaluation_receipt(unit_paths(unit)[1])["complete"]


def manifest_arm_value(train_run):
    """Which initialisation did the lab ACTUALLY record for this training run?"""
    path = LAB / train_run / "manifest.json"
    manifest = safe_json(path)
    if not isinstance(manifest, dict):
        return None, {"reason": f"training manifest absent or unreadable: {train_run}"}
    identity = manifest.get("identity") or {}
    training = identity.get("training") or {}
    if "pretrained_backbone_weights" not in training:
        return None, {"reason": f"the training manifest has no pretrained_backbone_weights field, so "
                                f"this lab build predates the knob: {train_run}"}
    return training.get("pretrained_backbone_weights"), {
        "dataset": identity.get("dataset"), "dataset_sha256": identity.get("dataset_sha256"),
        "training_identity_sha256": manifest.get("identity_hash"),
        "runtime_initialization": (identity.get("runtime") or {}).get("initialization"),
        "manifest_sha256": sha256_file(path), "spec": training}


#: Runs under the production interpreter with CUDA hidden; prints one JSON fact block.  Checksums
#: are verified before loading, mirroring learning.load_checkpoint (weights_only=False is the lab's
#: own convention for its self-authored checkpoints, which store numpy rng state).
ARM_EVIDENCE_PROGRAM = r'''
import hashlib, json, sys
from pathlib import Path
weight_path, checkpoint_dir = sys.argv[1], Path(sys.argv[2])
import torch
def fact(t):
    t = t.detach().to("cpu").contiguous()
    return hashlib.sha256(t.numpy().tobytes()).hexdigest(), list(t.shape), str(t.dtype)
weights = torch.load(weight_path, map_location="cpu", weights_only=True)
reference = weights.get("conv1.weight")
if reference is None:
    print(json.dumps({"error": "conv1.weight absent from the torchvision weight file"}))
    raise SystemExit(1)
receipt = json.loads((checkpoint_dir / "checkpoint.json").read_text(encoding="utf-8-sig"))
if hashlib.sha256((checkpoint_dir / "state.pt").read_bytes()).hexdigest() != receipt.get("sha256"):
    print(json.dumps({"error": "checkpoint state.pt checksum mismatch"})); raise SystemExit(1)
state = torch.load(checkpoint_dir / "state.pt", map_location="cpu", weights_only=False)
model = state.get("model") or {}
keys = [k for k in model if k.endswith("backbone.conv1.weight")]
if len(keys) != 1:
    print(json.dumps({"error": f"expected exactly one backbone.conv1.weight key, found {keys}"}))
    raise SystemExit(1)
tensor = model[keys[0]]
conv1_digest, conv1_shape, conv1_dtype = fact(tensor)
ref_digest, ref_shape, ref_dtype = fact(reference)
print(json.dumps({
    "conv1_state_key": keys[0], "conv1_sha256": conv1_digest, "conv1_shape": conv1_shape,
    "conv1_dtype": conv1_dtype, "reference_sha256": ref_digest, "reference_shape": ref_shape,
    "reference_dtype": ref_dtype,
    "conv1_equals_reference": bool(torch.equal(tensor, reference)),
    "initial_digest": state.get("initial_digest"), "checkpoint_step": state.get("step"),
    "train_spec_pretrained_backbone_weights": (state.get("train_spec") or {}).get(
        "pretrained_backbone_weights"),
    "checkpoint_sha256": receipt.get("sha256"),
    "weight_file_sha256": hashlib.sha256(Path(weight_path).read_bytes()).hexdigest(),
    "torch_version": torch.__version__, "cuda_session_created": bool(torch.cuda.is_initialized())}))
'''


def weight_file_candidates():
    """Locate a locally verified copy of the admitted ResNet-18 file.  Never downloads."""
    identity = (getattr(PROTOCOL_MODULE, "PRETRAINED_WEIGHT", {}) or {}) if PROTOCOL_MODULE else {}
    expected, expected_bytes = identity.get("sha256"), identity.get("bytes")
    paths = []
    for entry in (identity.get("local_path"), identity.get("project_torch_home_path")):
        text = str(entry or "")
        if not text:
            continue
        if text.startswith("extensions:"):
            text = text.split(None, 1)[1]
        candidate = Path(text)
        paths.append(candidate if candidate.is_absolute() else PROJECT / text)
    for root in (PROJECT, LAB):
        for leaf in (".runtime/torch", ".runtime/cache/torch"):
            paths.append(root / leaf / "hub/checkpoints/resnet18-f37072fd.pth")
    seen, out = set(), []
    for path in paths:
        key = str(path).lower()
        if key in seen:
            continue
        seen.add(key)
        row = {"path": str(path), "present": path.is_file(), "match": False}
        if path.is_file():
            row["bytes"] = path.stat().st_size
            try:
                row["sha256"] = sha256_file(path)
            except OSError as exc:
                row["error"] = str(exc)
            else:
                row["match"] = row["sha256"] == expected and row["bytes"] == expected_bytes
        out.append(row)
    verified = [row for row in out if row["match"]]
    return {"schema": "c-base-v2-weight-file-v1", "expected_sha256": expected,
            "expected_bytes": expected_bytes, "candidates": out,
            "verified_path": verified[0]["path"] if verified else None,
            "verified_count": len(verified), "verified": bool(verified),
            "torch_home_used_by_children": str(PROJECT / ".runtime/torch"),
            "download_policy": ("never fetched implicitly: HF_HUB_OFFLINE=1 and "
                                "HF_DATASETS_OFFLINE=1 for every child, and the file is re-hashed "
                                "before use; the 2026-10-01 incident recorded in the frozen protocol "
                                "is what an unprovisioned TORCH_HOME did")}


def build_arm_row(unit, train_run, checkpoint, expected, recorded, context, evidence, *, bundle_sha):
    progress = read_progress(train_run)
    return {"model": unit["id"], "arm": unit["arm"], "seed": unit["seed"], "index": unit["index"],
            "spec_pretrained": expected, "spec_pretrained_backbone_weights": recorded,
            "train_run": train_run, "checkpoint": checkpoint,
            "training_identity_sha256": context.get("training_identity_sha256"),
            "manifest_sha256": context.get("manifest_sha256"),
            "runtime_initialization_recorded_by_the_lab": context.get("runtime_initialization"),
            "dataset_sha256": context.get("dataset_sha256") or bundle_sha,
            "conv1_state_key": (evidence or {}).get("conv1_state_key"),
            "conv1_sha256": (evidence or {}).get("conv1_sha256"),
            "conv1_shape": (evidence or {}).get("conv1_shape"),
            "conv1_dtype": (evidence or {}).get("conv1_dtype"),
            "reference_sha256": (evidence or {}).get("reference_sha256"),
            "conv1_equals_reference": (evidence or {}).get("conv1_equals_reference"),
            "weight_file_sha256": (evidence or {}).get("weight_file_sha256"),
            "initial_digest": (evidence or {}).get("initial_digest"),
            "state_pt_sha256": (evidence or {}).get("state_pt_sha256"),
            "cuda_session_created_during_extraction": (evidence or {}).get("cuda_session_created"),
            "training_active_seconds": progress.get("elapsed_seconds"),
            "training_budget_seconds": progress.get("budget_seconds"), "recorded_utc": utc_now()}


def upsert_arm_receipt(row):
    record = safe_json(ARM_RECEIPTS) or {"schema": "c-base-v2-arms-receipt-v1",
                                         "protocol": PROTOCOL, "models": []}
    models = [item for item in record.get("models", []) if item.get("model") != row["model"]]
    models.append(row)
    models.sort(key=lambda item: str(item.get("model")))
    digest12, _ = campaign_digest12()
    write_json(ARM_RECEIPTS, {**record, "campaign_digest12": digest12,
                              "single_factor_knob": "TrainSpec.pretrained_backbone_weights",
                              "arm_weights": ARM_WEIGHT, "models": models,
                              "note": ("learning.runtime_identity() still records the constant "
                                       "'random_resnet18_random_act_no_download' in this build, so "
                                       "this receipt - not the lab identity - is the proof of which "
                                       "initialisation each arm actually used"),
                              "updated_utc": utc_now()})
    return models


def extract_initialisation_evidence(checkpoint):
    """CPU-only extraction of the committed initialisation; CUDA is hidden from the child."""
    weight = weight_file_candidates()
    if not weight["verified"]:
        return {"error": "no locally verified pretrained weight file to compare against"}
    env = lab_env(extra={"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"})
    result = subprocess.run([str(PROD_PY), "-B", "-c", ARM_EVIDENCE_PROGRAM, weight["verified_path"],
                             str(LAB / checkpoint)], cwd=str(LAB), env=env,
                            capture_output=True, text=True)
    payload = parse_child_json(result)
    if result.returncode != 0 or not isinstance(payload, dict):
        return {"error": f"evidence child exited {result.returncode}: {(result.stderr or '')[-600:]}",
                "stdout_tail": (result.stdout or "")[-400:]}
    payload["checkpoint_dir"] = lab_relative(LAB / checkpoint)
    payload["cuda_hidden_for_extraction"] = True
    return payload


def arm_evidence_check(rows, *, weight=None, expected_models=None):
    """The load-bearing check: catch a silent fallback where both arms got the same initialisation.

    ``rows`` carries one record per trained model: what the lab recorded in its training manifest
    plus the backbone facts extracted from the committed checkpoint.
    """
    problems = []
    rows = [row for row in (rows or []) if isinstance(row, dict)]
    if PROTOCOL_IMPORT_ERROR:
        models = int(expected_models or 4)
    else:
        models = int(expected_models or protocol_numbers()["models"])
    required = ("model", "arm", "seed", "conv1_sha256", "conv1_equals_reference", "initial_digest",
                "dataset_sha256")
    if len(rows) != models:
        problems.append(f"arm evidence covers {len(rows)} of {models} models")
    for row in rows:
        missing = [key for key in required if row.get(key) is None]
        if "spec_pretrained_backbone_weights" not in row:
            missing.append("spec_pretrained_backbone_weights")
        if missing:
            problems.append(f"arm evidence incomplete for {row.get('model')}: missing {missing}")
            continue
        arm = row.get("arm")
        if arm not in ARM_WEIGHT:
            problems.append(f"{row.get('model')}: unknown arm {arm!r}")
            continue
        expected = ARM_WEIGHT[arm]
        if row.get("spec_pretrained") is not None and row.get("spec_pretrained") != expected:
            problems.append(f"{row.get('model')}: the value this driver asked for "
                            f"({row.get('spec_pretrained')!r}) differs from the frozen arm table "
                            f"({expected!r})")
        if row.get("spec_pretrained_backbone_weights") != expected:
            problems.append(f"{row.get('model')}: arm {arm} must record "
                            f"pretrained_backbone_weights={expected!r} but the lab training manifest "
                            f"records {row.get('spec_pretrained_backbone_weights')!r}")
        equals = row.get("conv1_equals_reference")
        if arm == "PRETRAINED_INIT" and equals is not True:
            problems.append(f"{row.get('model')}: PRETRAINED_INIT backbone conv1 does not match the "
                            "locally verified torchvision weights - the arm silently fell back to a "
                            "random initialisation")
        if arm == "RANDOM_INIT" and equals is True:
            problems.append(f"{row.get('model')}: RANDOM_INIT backbone conv1 equals the torchvision "
                            "weights - the matched control is not a random initialisation")
    by_seed = {}
    for row in rows:
        by_seed.setdefault(row.get("seed"), {})[row.get("arm")] = row
    for seed, arms in sorted(by_seed.items(), key=lambda item: str(item[0])):
        random_row, pretrained_row = arms.get("RANDOM_INIT"), arms.get("PRETRAINED_INIT")
        if not random_row or not pretrained_row:
            problems.append(f"seed {seed}: the matched arm pair is incomplete")
            continue
        if random_row.get("conv1_sha256") == pretrained_row.get("conv1_sha256"):
            problems.append(f"seed {seed}: both arms carry an identical visual backbone "
                            "initialisation, so the single-factor comparison is meaningless")
        if random_row.get("initial_digest") == pretrained_row.get("initial_digest"):
            problems.append(f"seed {seed}: both arms produced an identical initial model digest, so "
                            "no initialisation difference ever reached the model")
    hashes = {row.get("dataset_sha256") for row in rows if row.get("dataset_sha256")}
    if len(hashes) > 1:
        problems.append(f"the arms were not trained on one byte-identical pool: {sorted(hashes)}")
    reference = (weight or {}).get("reference_sha256")
    if reference:
        for row in rows:
            if row.get("arm") == "PRETRAINED_INIT" and row.get("conv1_sha256") \
                    and row.get("conv1_sha256") != reference:
                problems.append(f"{row.get('model')}: conv1 digest does not equal the reference "
                                "digest computed from the verified weight file")
    return problems


# --------------------------------------------------------------------------------------------
# gate / analysis: episode accounting and the frozen verdict
# --------------------------------------------------------------------------------------------
def episode_partition(planned, eligible, budget_partial, *, technical):
    """Plan 04 section 3: one mutually exclusive category per planned job, denominator preserved.

    Missing, technical-failure and budget-partial jobs each stay in their own category; none of them
    may be converted into a policy failure, and no denominator may shrink silently.
    """
    planned = int(planned)
    eligible = max(0, min(int(eligible), planned))
    budget_partial = max(0, min(int(budget_partial), planned - eligible))
    remainder = planned - eligible - budget_partial
    technical_count = remainder if technical else 0
    not_started = remainder - technical_count
    return {"planned": planned, "completed_eligible": eligible,
            "technical_failure_without_valid_outcome": technical_count,
            "incomplete_budget_or_pause": budget_partial, "not_started": not_started,
            "sums_to_planned": eligible + budget_partial + technical_count + not_started == planned}


def analysis_gate(records, *, gate=None, arm_problems=None, expected_models=None):
    """Apply the frozen gate, keeping technical incompleteness out of the scientific verdict."""
    numbers = {} if PROTOCOL_IMPORT_ERROR else protocol_numbers()
    gate = dict(gate or numbers.get("gate") or {})
    models = int(expected_models or numbers.get("models") or 4)
    of = int(gate.get("each_candidate_seed_of") or numbers.get("resets_per_model") or 50)
    minimum = int(gate["each_candidate_seed_min_successes"])
    minimum_pp = float(gate["mean_advantage_over_matched_control_min_pp"])
    rows = [row for row in (records or []) if isinstance(row, dict)]
    problems, categories = [], {}
    for row in rows:
        partition = row.get("partition") or {}
        if not partition.get("sums_to_planned", True):
            problems.append(f"{row.get('model')}: episode categories {partition} do not sum to the "
                            "planned count; no denominator may shrink silently")
        if not row.get("verified_complete"):
            problems.append(f"{row.get('model')}: no complete verified evaluation receipt "
                            f"(receipt_status={row.get('receipt_status')}, "
                            f"eligible={partition.get('completed_eligible')}/"
                            f"{partition.get('planned')}, budget_partial="
                            f"{partition.get('incomplete_budget_or_pause')}, not_started="
                            f"{partition.get('not_started')})")
        categories[row.get("model")] = partition
    if len(rows) != models:
        problems.append(f"{len(rows)} of {models} models carry an evaluation record")
    if arm_problems:
        problems.extend(f"single-factor integrity: {item}" for item in arm_problems)
    out = {"schema": "c-base-v2-analysis-v1", "protocol": PROTOCOL,
           "gate_frozen_before_results": True,
           "gate": {"each_candidate_seed_min_successes": minimum, "each_candidate_seed_of": of,
                    "mean_advantage_over_matched_control_min_pp": minimum_pp},
           "episode_categories": categories, "completeness_problems": problems,
           "technically_incomplete": bool(problems),
           "planned_episodes": sum(int((row.get("partition") or {}).get("planned") or 0)
                                   for row in rows),
           "observed_eligible_episodes": sum(int((row.get("partition") or {}).get(
               "completed_eligible") or 0) for row in rows),
           "per_model": {row.get("model"): {
               "arm": row.get("arm"), "seed": row.get("seed"),
               "successes": int(row.get("successes") or 0), "of": of,
               "rate_pp": round(100.0 * int(row.get("successes") or 0) / of, 3) if of else None,
               "receipt_status": row.get("receipt_status"),
               "verified_complete": bool(row.get("verified_complete"))} for row in rows}}
    if problems:
        out.update({"verdict": "TECHNICALLY_INCOMPLETE", "scientific_verdict": None,
                    "must_not_be_read_as_a_scientific_negative": True,
                    "reporting": ("TECHNICALLY_INCOMPLETE is a state of this protocol. It is not a "
                                  "negative result and must never be reported as "
                                  "BASELINE_NOT_QUALIFIED_CLOSE_VERSION.")})
        return out
    candidates = [row for row in rows if row.get("arm") == "PRETRAINED_INIT"]
    controls = {row.get("seed"): row for row in rows if row.get("arm") == "RANDOM_INIT"}
    unmatched = []
    if len(candidates) * 2 != models or len(controls) * 2 != models:
        unmatched.append(f"arm population is {len(candidates)} candidates / {len(controls)} "
                         f"controls for {models} models")
    if {row.get("seed") for row in candidates} != set(controls):
        unmatched.append("the candidate and control seeds are not matched pairs: candidates "
                         f"{sorted(str(row.get('seed')) for row in candidates)} vs controls "
                         f"{sorted(str(seed) for seed in controls)}; the frozen gate compares each "
                         "candidate against the control of the same optimizer seed")
    if unmatched:
        out["completeness_problems"] = problems + unmatched
        out.update({"verdict": "TECHNICALLY_INCOMPLETE", "scientific_verdict": None,
                    "technically_incomplete": True,
                    "must_not_be_read_as_a_scientific_negative": True})
        return out
    checks = []
    for row in candidates:
        control = controls.get(row.get("seed"))
        candidate_rate = 100.0 * int(row.get("successes") or 0) / of
        control_rate = 100.0 * int((control or {}).get("successes") or 0) / of
        checks.append({"model": row.get("model"), "seed": row.get("seed"),
                       "successes": int(row.get("successes") or 0), "of": of,
                       "min_successes_passed": int(row.get("successes") or 0) >= minimum,
                       "candidate_rate_pp": round(candidate_rate, 3),
                       "control_rate_pp": round(control_rate, 3),
                       "matched_advantage_pp": round(candidate_rate - control_rate, 3)})
    candidate_mean = sum(100.0 * int(row.get("successes") or 0) / of for row in candidates) \
        / len(candidates)
    control_mean = sum(100.0 * int(row.get("successes") or 0) / of for row in controls.values()) \
        / len(controls)
    advantage = candidate_mean - control_mean
    all_minimum = all(item["min_successes_passed"] for item in checks)
    mean_passed = advantage >= minimum_pp
    qualified = all_minimum and mean_passed
    out.update({"candidate_mean_pp": round(candidate_mean, 3),
                "control_mean_pp": round(control_mean, 3),
                "mean_advantage_pp": round(advantage, 3),
                "mean_advantage_required_pp": minimum_pp, "mean_advantage_passed": mean_passed,
                "every_candidate_seed_meets_min_successes": all_minimum,
                "per_candidate_checks": checks,
                "verdict": "BASELINE_QUALIFIED" if qualified
                           else "BASELINE_NOT_QUALIFIED_CLOSE_VERSION",
                "scientific_verdict": "POSITIVE_DEV" if qualified else "NEGATIVE_VALID",
                "must_not_be_read_as_a_scientific_negative": False,
                "pairing": ("matched control = the RANDOM_INIT model with the same optimizer seed, "
                            "trained on the same pool bytes; each model gets its own disjoint fresh "
                            "50-reset window (the C01 driver's window convention), so 200 distinct "
                            "fresh resets are consumed and the gate compares cell rates as plan 04 "
                            "section 4 defines them"),
                "meaning": (numbers.get("gate", {}).get("meaning") or "engineering admission only")})
    return out


# --------------------------------------------------------------------------------------------
# children: only the frozen lab CLI touches the GPU
# --------------------------------------------------------------------------------------------
def runtime_dirs():
    for path in (PROJECT / ".runtime/torch/hub/checkpoints", PROJECT / ".runtime/cache/hf/hub",
                 PROJECT / ".runtime/cache/datasets", PROJECT / ".runtime/tmp",
                 PROJECT / ".runtime/matplotlib", PROJECT / ".runtime/cuda",
                 PROJECT / ".runtime/numba", PROJECT / ".runtime/torch_extensions", LAB / ".runtime"):
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass


def lab_env(extra=None):
    """Project-local cache environment, copied from scripts/run.ps1's block.

    The earlier lab drivers only set PYTHONPATH/PYTHONUTF8 and inherited the rest from run.ps1.  The
    chain supervisor may start this driver from a bare interpreter, so the determinism-relevant
    variable (CUBLAS_WORKSPACE_CONFIG, required because the lab calls
    torch.use_deterministic_algorithms(True)) and the offline flags are set explicitly here: no arm
    can be able to fetch weights over the network.
    """
    runtime_dirs()
    cache = PROJECT / ".runtime"
    env = {**os.environ}
    env.update({
        "PYTHONPATH": str(LAB / "src"), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "TORCH_HOME": str(cache / "torch"),
        "TORCH_EXTENSIONS_DIR": str(cache / "torch_extensions"),
        "HF_HOME": str(cache / "cache/hf"), "HF_HUB_CACHE": str(cache / "cache/hf/hub"),
        "HF_DATASETS_CACHE": str(cache / "cache/datasets"),
        "XDG_CACHE_HOME": str(cache / "cache"), "MPLCONFIGDIR": str(cache / "matplotlib"),
        "TEMP": str(cache / "tmp"), "TMP": str(cache / "tmp"), "TMPDIR": str(cache / "tmp"),
        "CUDA_CACHE_PATH": str(cache / "cuda"), "NUMBA_CACHE_DIR": str(cache / "numba"),
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"})
    env.update(extra or {})
    return env


def same_interpreter():
    try:
        return Path(sys.executable).resolve() == PROD_PY.resolve()
    except OSError:
        return False


def reexec_under_production(argv):
    """Heavy actions must run under the production interpreter; a CPU parent only relays.

    ``C_BASE_V2_CHILD`` marks the relayed child, so the guard cannot recurse even if the two
    interpreter paths resolve differently, and a fixture suite may opt out by setting it.
    """
    if same_interpreter() or os.environ.get("C_BASE_V2_CHILD") == "1":
        return None
    if not PROD_PY.is_file():
        print(f"[s2] BLOCKED: production interpreter absent: {PROD_PY}", flush=True)
        return EXIT_BLOCKED
    command = [str(PROD_PY), "-B", str(Path(__file__).resolve()), *[str(item) for item in argv]]
    print(f"[s2] re-dispatching under the production interpreter: {' '.join(command)}", flush=True)
    return subprocess.run(command, cwd=str(LAB), env=lab_env(extra={"C_BASE_V2_CHILD": "1"})).returncode


def run_cli(args, *, module="manipulation_lab", attempts=60, wait=30, allow=(0, 3)):
    """Lab CLI through the production interpreter with bounded retries over transient races.

    0 is success and 3 is the lab's own "not complete" code (pause / budget): 3 is resolved from the
    child's recorded progress receipt by the caller and is never treated as completion.
    """
    if not PROD_PY.is_file():
        raise RuntimeError(f"production interpreter absent: {PROD_PY}")
    print("[s2]", " ".join(str(item) for item in args), flush=True)
    env, result = lab_env(), None
    for attempt in range(attempts):
        result = subprocess.run([str(PROD_PY), "-B", "-m", module, *[str(item) for item in args]],
                                cwd=str(LAB), env=env, capture_output=True, text=True)
        for line in (result.stdout or "").strip().splitlines()[-3:]:
            print("   ", line, flush=True)
        if result.returncode in allow:
            return result
        if any(marker in (result.stderr or "") for marker in TRANSIENT) and attempt < attempts - 1:
            print(f"[s2] transient resource conflict; retry {attempt + 1} of {attempts} in {wait}s",
                  flush=True)
            time.sleep(wait)
            continue
        raise RuntimeError(f"lab CLI exited {result.returncode}: {args} :: "
                           f"{(result.stderr or '')[-1500:]}")
    raise RuntimeError(f"lab CLI still transient after {attempts} attempts: {args}")


def parse_child_json(result):
    """The lab CLI prints one pretty JSON document; the first decodable object wins."""
    text = (result.stdout or "").strip() if result else ""
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        try:
            return json.loads(text[start:])
        except ValueError:
            start = text.find("{", start + 1)
    return None


def gpu_window():
    """Ask the lab's own preflight whether an exclusive GPU window exists (read-only)."""
    if PROTOCOL_IMPORT_ERROR or protocol_drift():
        return {"idle": None, "reason": "frozen protocol unusable; the GPU was not queried"}
    try:
        result = run_cli(["preflight", "--render"], attempts=1, allow=(0,))
    except (RuntimeError, OSError) as exc:
        # the lab raises Blocked("...") and the CLI dies with a traceback; keep the decisive line
        lines = [row.strip() for row in str(exc).splitlines() if row.strip()]
        reason = next((row for row in reversed(lines) if ".Blocked:" in row or "Error:" in row),
                      lines[-1] if lines else str(exc))
        return {"idle": False, "reason": reason[:400]}
    return {"idle": True, "state": parse_child_json(result)}


def stop_present():
    return STOP.exists()


def halt_on_stop():
    """Checked immediately before every child launch, per the chain contract."""
    if stop_present():
        print(f"[s2] PAUSED: STOP present at {STOP}; nothing more is launched", flush=True)
        return True
    return False


def write_unit_config(unit, *, max_seconds):
    spec = arm_config(unit["arm"], unit["seed"], max_seconds=max_seconds)
    path = LAB / unit["config"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or safe_json(path) != spec:
        path.write_text(json.dumps(spec, indent=1) + "\n", encoding="utf8", newline="\n")
    register_authored_config(path, f"campaign training config for {unit['id']}")
    return path


def collection_config_document(run_path, seeds, max_seconds):
    """The frozen lab collector's own config schema (keys are validated by __main__.collect)."""
    return {"run": run_path, "task": "cube_place", "seeds": list(seeds),
            "max_seconds": int(max_seconds), "reset_profile": "default"}


def pool_seeds():
    return list(range(POOL_SEED_BASE, POOL_SEED_BASE + POOL_ATTEMPTS))


def probe_collection_seeds():
    return list(range(PROBE_COLLECTION_SEED_BASE,
                      PROBE_COLLECTION_SEED_BASE + PROBE_COLLECTION_ATTEMPTS))


def probe_evaluation_seeds():
    return list(range(PROBE_EVAL_SEED_BASE, PROBE_EVAL_SEED_BASE + PROBE_EVAL_RESETS))


def ceil_int(value):
    return int(math.ceil(float(value)))


# --------------------------------------------------------------------------------------------
# admission
# --------------------------------------------------------------------------------------------
def build_admission(registry=None):
    if PROTOCOL_IMPORT_ERROR:
        return {"schema": "c-baseline-competence-admission-v2", "protocol": PROTOCOL,
                "verdict": "TECHNICALLY_INADMISSIBLE",
                "blockers": [f"frozen protocol module unusable: {PROTOCOL_IMPORT_ERROR}"],
                "created_utc": utc_now()}
    drift = protocol_drift()
    if drift:
        return {"schema": "c-baseline-competence-admission-v2", "protocol": PROTOCOL,
                "verdict": "TECHNICALLY_INADMISSIBLE",
                "blockers": [f"frozen protocol constant drift: {item}" for item in drift],
                "created_utc": utc_now()}
    numbers = protocol_numbers()
    registry = registry or harvest_registry()
    clean = seed_cleanliness(registry)
    pool_present = (LAB / POOL_DATASET / "bundle.json").is_file()
    disjoint = family_disjointness(registry, pool_dataset=(LAB / POOL_DATASET) if pool_present
                                   else None)
    weight = weight_file_candidates()
    cost = read_cost_basis()
    data = safe_json(DATA_VERSION) or {}
    patch = PROTOCOL_MODULE.code_change_state()
    blockers = []
    if not weight["verified"]:
        blockers.append("pretrained_backbone_weights availability FAILED: no locally verified copy of "
                        "the admitted ResNet-18 file (it is never downloaded implicitly)")
    if not clean["clean"]:
        blockers.extend(clean["blockers"])
    if not disjoint["disjoint"]:
        blockers.append("family disjointness FAILED for the target pool: plan collisions "
                        f"{disjoint['seed_plan_collisions'][:3]}, pool collisions "
                        f"{disjoint['pool_collisions'][:3]}, duplicates "
                        f"{disjoint['pool_duplicate_attempt_seeds'][:5]}")
    if not (patch["spec_field_present"] and patch["validation_present"]
            and patch["passed_into_config"]):
        blockers.append(f"the single-factor knob is not present in the installed lab build: {patch}")
    if not cost["exists"]:
        blockers.append("new-cohort collection cost is unmeasured: COST_BASIS_MEASURED.json absent, "
                        "so the 2 h cap is provisional (run --cost-probe)")
    elif not cost["certified"]:
        blockers.extend(f"cap certification refused: {reason}" for reason in cost["reasons"])
    if data.get("status") == "FINISHED_FAILED":
        blockers.append(f"the collected data version is finished-failed: {data.get('reason')}")
    if not data:
        blockers.append("no qualified family-disjoint new CubePlace pool exists yet (run --collect)")
    if CAMPAIGN_LOCK.is_file():
        blockers.append(f"the project campaign lock is held: {relative(CAMPAIGN_LOCK)}")
    if stop_present():
        blockers.append(f"a STOP file is present at the project root: {STOP}")
    window = gpu_window()
    gpu_occupancy = window.get("idle") is not True
    if gpu_occupancy:
        blockers.append("S1 holds the single GPU; this stage must run serially after it (live check: "
                        f"{str(window.get('reason') or 'gpu busy')[:220]})")
    removable = [item for item in blockers if not item.startswith("S1 holds the single GPU")]
    verdict = ("READY_FOR_AUTHORIZATION" if not blockers
               else "BLOCKED_GPU_OCCUPIED" if not removable else "BLOCKED_DEPENDENCY")
    digest12, binding = campaign_digest12()
    return {"schema": "c-baseline-competence-admission-v2", "driver_schema": SCHEMA,
            "protocol": PROTOCOL, "campaign_digest12": digest12, "verdict": verdict,
            "blockers": blockers, "blockers_excluding_gpu_occupancy": removable,
            "created_utc": utc_now(), "decided_before_any_result": True,
            "size": {"arms": list(numbers["arms"]), "seeds": numbers["seeds"],
                     "models": numbers["models"], "updates": numbers["updates"],
                     "resets_per_model": numbers["resets_per_model"],
                     "episodes": numbers["episodes"], "cap_hours": numbers["cap_hours"],
                     "gate": numbers["gate"], "recipe": RECIPE,
                     "single_factor": {"knob": "TrainSpec.pretrained_backbone_weights",
                                       "arms": ARM_WEIGHT}},
            "weights": weight, "code_change_state": patch, "seed_audit": clean,
            "family_disjointness": disjoint,
            "registry": {"files_scanned": registry["files_scanned"],
                         "files_skipped_over_size": registry["files_skipped_over_size"],
                         "files_unreadable": registry["files_unreadable"],
                         "distinct_seeds_seen": len(registry["seeds"]),
                         "pools_seen": len(registry["pools"]),
                         "registry_names": registry["registry_names"]},
            "cost": cost["projection"] or PROTOCOL_MODULE.estimate(),
            "cost_certification": {"exists": cost["exists"], "certified": cost["certified"],
                                    "reasons": cost["reasons"],
                                    "recompute_matches": cost["recompute_matches"]},
            "data_version": data or {"status": "ABSENT"}, "gpu_window": window,
            "historical_results_not_reusable": [
                "extensions/manipulation_lab/reports/c01_support_freeze_20260930/"
                "C01_DECISION.json: 0/200 at this recipe; that version is closed and its pools are "
                "exposed",
                "extensions/manipulation_lab/reports/rc1_pilot_decision_20260930/"
                "RC1_PILOT_DECISION.json: candidate closed negative; its queues are exposed"],
            "authorization_marker_expected": {"protocol": PROTOCOL, "protocol_digest12": digest12,
                                              "execution_enabled": True,
                                              "authorized_actions": ["dispatch"],
                                              "authorized_by_user": "<the user instruction>"},
            "binding_fields": {key: binding[key] for key in
                               ("arms", "arm_weights", "seeds", "updates", "models",
                                "resets_per_model", "episodes", "cap_hours", "gate", "recipe",
                                "pool", "evaluation_seed_base")}}


def action_admission(_argv):
    report = build_admission()
    write_json(ADMISSION_JSON, report)
    if PROTOCOL_ADMISSION.is_file():
        print(f"[s2] note: the frozen protocol's own CPU admission stays indexed at "
              f"{relative(PROTOCOL_ADMISSION)}; this file is the driver's recomputation and does not "
              "overwrite it", flush=True)
    print(json.dumps({"verdict": report["verdict"],
                      "campaign_digest12": report.get("campaign_digest12"),
                      "blockers": report["blockers"],
                      "weights_verified": (report.get("weights") or {}).get("verified"),
                      "seeds_clean": (report.get("seed_audit") or {}).get("clean"),
                      "families_disjoint": (report.get("family_disjointness") or {}).get("disjoint"),
                      "cost_certified": (report.get("cost_certification") or {}).get("certified"),
                      "data_version": (report.get("data_version") or {}).get("status"),
                      "registry_files_scanned": (report.get("registry") or {}).get("files_scanned"),
                      "written": relative(ADMISSION_JSON)}, indent=1, ensure_ascii=False), flush=True)
    return EXIT_OK if report["verdict"] == "READY_FOR_AUTHORIZATION" else EXIT_BLOCKED


# --------------------------------------------------------------------------------------------
# cost probe: three real measurements, tiny samples
# --------------------------------------------------------------------------------------------
def measure_collection(*, label, run_base, seeds, max_seconds, config_name,
                       purpose_note, planned_pool_seeds=None):
    """Run the lab's own expert collector and return the measured component."""
    config_path = LAB / f"configs/{config_name}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(collection_config_document(run_base, seeds, max_seconds),
                                      indent=1) + "\n", encoding="utf8", newline="\n")
    register_authored_config(config_path, purpose_note)
    run_path = select_attempt(run_base)
    if attempt_state(run_path) != "done":
        if halt_on_stop():
            return None, run_path, 0.0
        run_cli(["collect", "--config", str(config_path), "--execute"])
    progress = read_progress(run_path)
    episode_root = LAB / run_path / "episodes"
    rows = [safe_json(path / "episode.json") or {} for path in sorted(episode_root.iterdir())
            if path.is_dir()] if episode_root.is_dir() else []
    elapsed = float(progress.get("elapsed_seconds") or 0.0)
    attempted, accepted = len(rows), sum(1 for row in rows if row.get("success"))
    per_attempt = round(elapsed / attempted, 6) if attempted and elapsed > 0 else None
    per_accepted = round(elapsed / accepted, 6) if accepted and elapsed > 0 else None
    component = {
        "status": "MEASURED" if per_attempt else "NOT_MEASURED",
        "basis": ("lab expert collector on the new base reset seeds; the upper bound is run "
                  "elapsed_seconds / attempts, so the one-off env/asset start-up cost stays inside "
                  "the estimate and is never subtracted"),
        "run": run_path, "attempts_planned": len(seeds), "attempts_recorded": attempted,
        "accepted": accepted,
        "accepted_fraction": round(accepted / attempted, 4) if attempted else None,
        "elapsed_seconds": round(elapsed, 3), "seconds_per_attempt": per_attempt,
        "seconds_per_accepted_attempt": per_accepted,
        "max_single_episode_seconds": round(max((float(row.get("seconds") or 0.0) for row in rows),
                                                default=0.0), 3),
        "seconds_upper_bound": (max(v for v in (per_attempt, per_accepted) if v is not None)
                                if per_attempt else None),
        "seeds": [seeds[0], seeds[-1]] if seeds else None,
        "receipt_sha256": sha256_file(LAB / run_path / "progress.json")
        if (LAB / run_path / "progress.json").is_file() else None,
        "scientific_use": purpose_note, "label": label}
    if planned_pool_seeds:
        component["planned_pool_seeds"] = planned_pool_seeds
    if not per_attempt:
        component["reason"] = f"attempts={attempted} elapsed_seconds={elapsed}: no usable timing"
    return component, run_path, elapsed


def measure_training_probe():
    """300 updates at the admitted recipe through the lab trainer; returns (component, seconds)."""
    train_run = select_attempt(PROBE_RUN_TRAINING)
    if not (LAB / PROBE_TRAIN_DATASET / "bundle.json").is_file():
        return ({"status": "NOT_MEASURED",
                 "reason": f"timing reference dataset absent: {PROBE_TRAIN_DATASET}"}, 0.0)
    spec = arm_config("RANDOM_INIT", PROBE_TRAIN_SEED, max_seconds=PROBE_TRAIN_MAX_SECONDS,
                      updates=PROBE_TRAIN_UPDATES)
    config_path = LAB / f"configs/{TAG}_costprobe_train_{DATE}.json"
    config_path.write_text(json.dumps(spec, indent=1) + "\n", encoding="utf8", newline="\n")
    register_authored_config(config_path, "cost-probe training at the admitted recipe (300 updates, "
                                          "timing only)")
    state = attempt_state(train_run)
    if state != "done":
        if halt_on_stop():
            return None, 0.0
        if state == "partial":
            run_cli(["train-resume", "--run", train_run, "--execute"])
        else:
            run_cli(["train", "--run", train_run, "--config", str(config_path),
                     "--dataset", PROBE_TRAIN_DATASET, "--execute"])
    ledger = safe_json(LAB / train_run / "BUDGET_LEDGER.json") or {}
    stages = ledger.get("stage_seconds") or {}
    progress = read_progress(train_run)
    active = float(progress.get("elapsed_seconds") or ledger.get("active_total_seconds") or 0.0)
    update_stages = ("sample_selection", "batch_materialization",
                     "forward_backward_optimizer_host_observed")
    stage_total = sum(float(stages.get(name, 0.0)) for name in update_stages)
    if progress.get("status") != "COMPLETE" or active <= 0 or not PROBE_TRAIN_UPDATES:
        return ({"status": "NOT_MEASURED", "run": train_run,
                 "status_seen": progress.get("status"), "active_seconds": active,
                 "reason": "training probe did not reach COMPLETE with positive active seconds"},
                active)
    from_active = active / PROBE_TRAIN_UPDATES
    from_stages = stage_total / PROBE_TRAIN_UPDATES
    manifest = safe_json(LAB / train_run / "manifest.json") or {}
    return ({"status": "MEASURED",
             "basis": (f"{PROBE_TRAIN_UPDATES} updates at the admitted recipe (batch_size="
                       f"{RECIPE['batch_size']}, dim_model={RECIPE['dim_model']}, chunk_size="
                       f"{RECIPE['chunk_size']}, encoder_layers={RECIPE['encoder_layers']}, "
                       f"task_reference={RECIPE['task_reference']}); per-update = "
                       f"max(active_seconds/updates, update-stage seconds/updates)"),
             "run": train_run, "updates_probed": PROBE_TRAIN_UPDATES,
             "recipe_at_probe": {**RECIPE, "updates": PROBE_TRAIN_UPDATES,
                                 "max_seconds": PROBE_TRAIN_MAX_SECONDS},
             "projected_recipe": dict(RECIPE), "dataset": PROBE_TRAIN_DATASET,
             "dataset_sha256": (manifest.get("identity") or {}).get("dataset_sha256"),
             "training_identity_sha256": manifest.get("identity_hash"),
             "active_seconds": round(active, 3), "update_stage_seconds": round(stage_total, 3),
             "stage_names_used": list(update_stages),
             "seconds_per_update_from_active": round(from_active, 6),
             "seconds_per_update_from_stages": round(from_stages, 6),
             "seconds_upper_bound": round(max(from_active, from_stages), 6),
             "budget_contract_version": ledger.get("budget_contract_version"),
             "receipt_sha256": sha256_file(LAB / train_run / "progress.json"),
             "scientific_use": "timing only; this 300-update model is never evaluated or used"},
            active)


def measure_evaluation_probe():
    """Six home resets through the lab closed-loop evaluator; returns (component, seconds)."""
    reference = next((path for path in PROBE_EVAL_CHECKPOINTS if (LAB / path).is_dir()), None)
    eval_run = select_attempt(PROBE_RUN_EVALUATION)
    if reference is None:
        return ({"status": "NOT_MEASURED",
                 "reason": "no 10,000-update reference checkpoint exists for timing",
                 "candidates": list(PROBE_EVAL_CHECKPOINTS)}, 0.0)
    state = attempt_state(eval_run)
    if state != "done":
        if halt_on_stop():
            return None, 0.0
        if state == "partial":
            run_cli(["evaluate-resume", "--run", eval_run, "--execute"])
        else:
            run_cli(["evaluate", "--run", eval_run, "--checkpoint", reference,
                     "--seeds", *probe_evaluation_seeds(), "--purpose", "research", "--execute",
                     "--max-seconds", "900"])
    receipt = evaluation_receipt(eval_run, planned=PROBE_EVAL_RESETS)
    elapsed = float(receipt.get("elapsed_seconds") or 0.0)
    committed = int(receipt.get("episodes_committed") or 0)
    if receipt["complete"] and committed and elapsed > 0:
        return ({"status": "MEASURED",
                 "basis": ("lab closed-loop evaluator, home condition only; the upper bound is run "
                           "elapsed_seconds / committed episodes, so model load and one-off setup "
                           "stay inside the estimate"),
                 "run": eval_run, "reference_checkpoint": reference,
                 "resets_measured": committed, "elapsed_seconds": round(elapsed, 3),
                 "seconds_per_reset": round(elapsed / committed, 6),
                 "seconds_upper_bound": round(elapsed / committed, 6),
                 "budget_seconds": receipt.get("budget_seconds"),
                 "budget_compliant": receipt.get("budget_compliant"),
                 "receipt_sha256": sha256_file(LAB / eval_run / "progress.json"),
                 "scientific_use": ("timing only; the reference model belongs to the closed C01 "
                                    "version and is not an S2 unit")}, elapsed)
    return ({"status": "NOT_MEASURED", "run": eval_run, "status_seen": receipt["status"],
             "done": receipt["done"], "committed": committed,
             "reason": "evaluation probe produced no complete verified receipt"}, elapsed)


def action_cost_probe(_argv, *, authorization):
    if not authorization["granted"]:
        print(f"[s2] blocked: {authorization['reason']}", flush=True)
        return EXIT_BLOCKED
    if PROTOCOL_IMPORT_ERROR or protocol_drift():
        print(json.dumps({"status": "BLOCKED_PROTOCOL_DRIFT",
                          "drift": [PROTOCOL_IMPORT_ERROR] + (protocol_drift()
                                                              if not PROTOCOL_IMPORT_ERROR else [])},
                         indent=1), flush=True)
        return EXIT_BLOCKED
    if stop_present():
        print(f"[s2] PAUSED: STOP present at {STOP}; nothing dispatched", flush=True)
        return EXIT_PAUSED
    numbers = protocol_numbers()
    weight = weight_file_candidates()
    if not weight["verified"]:
        print(json.dumps({"status": "BLOCKED_WEIGHT_ABSENT", "candidates": weight["candidates"]},
                         indent=1), flush=True)
        return EXIT_BLOCKED
    window = gpu_window()
    if not window.get("idle"):
        print(json.dumps({"status": "BLOCKED_GPU_WINDOW", "reason": window.get("reason")}, indent=1),
              flush=True)
        return EXIT_BLOCKED
    components, probe_seconds, failures = {}, 0.0, []
    collection, run_path, elapsed = measure_collection(
        label="new base reset seeds", run_base=PROBE_RUN_COLLECTION,
        seeds=probe_collection_seeds(), max_seconds=1800,
        config_name=f"{TAG}_costprobe_collect_{DATE}",
        purpose_note=("timing only; these probe episodes are not part of the S2 training pool and "
                      "their seeds are reserved away from the pool block"),
        planned_pool_seeds={"first": POOL_SEED_BASE, "count": POOL_ATTEMPTS})
    probe_seconds += elapsed
    if collection is None:
        return EXIT_PAUSED
    components["collection_per_accepted_attempt"] = collection
    if collection["status"] != "MEASURED":
        failures.append("collection probe produced no usable timing")
    training, elapsed = measure_training_probe()
    if training is None:
        return EXIT_PAUSED
    probe_seconds += elapsed
    components["training_per_update_at_admitted_recipe"] = training
    if training["status"] != "MEASURED":
        failures.append("training probe incomplete")
    evaluation, elapsed = measure_evaluation_probe()
    if evaluation is None:
        return EXIT_PAUSED
    probe_seconds += elapsed
    components["closed_loop_evaluation_per_home_reset"] = evaluation
    if evaluation["status"] != "MEASURED":
        failures.append("evaluation probe incomplete")
    preparation = measured_dataset_preparation(planned_attempts=POOL_ATTEMPTS)
    components["dataset_preparation_seconds"] = preparation
    certification = project_cost(components, models=numbers["models"], updates=numbers["updates"],
                                 resets_per_model=numbers["resets_per_model"],
                                 planned_attempts=POOL_ATTEMPTS,
                                 overhead_fraction=numbers["overhead_fraction"],
                                 cap_hours=numbers["cap_hours"],
                                 preparation_seconds=float(preparation.get("seconds_total") or 0.0),
                                 probe_seconds=probe_seconds)
    digest12, binding = campaign_digest12()
    record = {"schema": "c-base-v2-cost-basis-measured-v1", "protocol": PROTOCOL,
              "campaign_digest12": digest12, "created_utc": utc_now(),
              "authorization": {"path": authorization.get("path"),
                                "sha256": authorization.get("sha256"),
                                "digest_bound": authorization.get("digest_bound")},
              "driver": {"path": relative(Path(__file__).resolve()),
                         "sha256": sha256_file(Path(__file__).resolve())},
              "input_receipt_hashes": {
                  "protocol_module": sha256_file(PROJECT / "research/generalization/"
                                                 "cubeplace_competence_v2.py"),
                  "protocol_binding_sha256": digest(binding),
                  "lab_sources": {name: sha256_file(LAB / "src/manipulation_lab" / name)
                                  for name in ("learning.py", "evaluation.py", "runner.py",
                                               "dataset.py", "budget.py", "env.py", "specs.py",
                                               "storage.py", "runtime.py", "telemetry.py",
                                               "expert.py")
                                  if (LAB / "src/manipulation_lab" / name).is_file()}},
              "recipe": {**RECIPE, "updates": numbers["updates"]},
              "size": {"models": numbers["models"], "resets_per_model": numbers["resets_per_model"],
                       "episodes": numbers["episodes"], "updates": numbers["updates"],
                       "planned_collection_attempts": POOL_ATTEMPTS,
                       "cap_hours": numbers["cap_hours"]},
              "components": components, "probe_active_seconds": round(probe_seconds, 3),
              "probe_runs_are_not_s2_units": True,
              "projection": certification["projection"],
              "certification": {"certified": certification["certified"],
                                "reasons": certification["reasons"],
                                "governing_definition": certification["governing_definition"],
                                "definitions": certification["definitions"]},
              "failures": failures}
    write_json(COST_BASIS, record)
    log_event({"event": "cost_probe", "certified": certification["certified"],
               "reasons": certification["reasons"], "path": relative(COST_BASIS),
               "probe_active_seconds": round(probe_seconds, 3)})
    print(json.dumps({"certified": certification["certified"], "reasons": certification["reasons"],
                      "projected_active_hours_excluding_collection":
                          certification["projection"].get(
                              "projected_active_hours_excluding_collection"),
                      "projected_active_hours_including_preparation":
                          certification["projection"].get(
                              "projected_active_hours_including_preparation"),
                      "cap_hours": numbers["cap_hours"],
                      "admitted_per_model_max_seconds":
                          certification["projection"].get("admitted_per_model_max_seconds"),
                      "component_status": {name: (component or {}).get("status")
                                           for name, component in components.items()},
                      "written": relative(COST_BASIS)}, indent=1, ensure_ascii=False), flush=True)
    return EXIT_OK if certification["certified"] else EXIT_BLOCKED


# --------------------------------------------------------------------------------------------
# collection of the new pool
# --------------------------------------------------------------------------------------------
def action_collect(_argv, *, authorization):
    if not authorization["granted"]:
        print(f"[s2] blocked: {authorization['reason']}", flush=True)
        return EXIT_BLOCKED
    if stop_present():
        print(f"[s2] PAUSED: STOP present at {STOP}", flush=True)
        return EXIT_PAUSED
    cost = read_cost_basis()
    if not cost["certified"]:
        print(json.dumps({"status": "BLOCKED_UNCERTIFIED_COST", "reasons": cost["reasons"]},
                         indent=1), flush=True)
        return EXIT_BLOCKED
    if (LAB / POOL_DATASET / "bundle.json").is_file():
        print(f"[s2] pool bundle already exists; re-auditing instead of recollecting: "
              f"{POOL_DATASET}", flush=True)
        return finish_pool(authorization, reverification=True)
    registry = harvest_registry()
    disjoint = family_disjointness(registry)
    if disjoint["seed_plan_collisions"]:
        print(json.dumps({"status": "BLOCKED_FAMILY_COLLISION",
                          "collisions": disjoint["seed_plan_collisions"][:10]}, indent=1), flush=True)
        log_event({"event": "collect_refused_family_collision",
                   "collisions": disjoint["seed_plan_collisions"][:10]})
        return EXIT_BLOCKED
    per_attempt = float(cost["components"]["collection_per_accepted_attempt"]["seconds_upper_bound"])
    max_seconds = min(86400, max(600, ceil_int(per_attempt * POOL_ATTEMPTS * 4) + 300))
    config_path = LAB / f"configs/{TAG}_collect_{DATE}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(collection_config_document(POOL_RUN_BASE, pool_seeds(),
                                                                 max_seconds), indent=1)
                           + "\n", encoding="utf8", newline="\n")
    register_authored_config(config_path, "new home cohort collection schedule")
    run_path = select_attempt(POOL_RUN_BASE)
    state = attempt_state(run_path)
    if state == "done":
        print(f"[s2] collection already complete: {run_path}", flush=True)
    else:
        if halt_on_stop():
            return EXIT_PAUSED
        if state == "partial":
            run_cli(["resume", "--run", run_path])
        else:
            run_cli(["collect", "--config", str(config_path), "--execute"])
    progress = read_progress(run_path)
    status = safe_json(LAB / run_path / "STATUS.json") or {}
    planned = int(progress.get("total") or status.get("expected") or POOL_ATTEMPTS)
    committed = int(status.get("complete") or 0)
    if committed < planned:
        record = {"schema": "c-base-v2-data-version-v1", "protocol": PROTOCOL,
                  "status": "FINISHED_FAILED",
                  "reason": f"collection committed {committed} of {planned} planned attempts; the "
                            "pool is write-once and is never padded, relabelled or replaced with "
                            "new seeds",
                  "queue_id": POOL_QUEUE_ID, "run": run_path, "attempted": planned,
                  "committed": committed, "created_utc": utc_now(),
                  "authorization": {"path": authorization.get("path"),
                                    "sha256": authorization.get("sha256")}}
        write_json(DATA_VERSION, record)
        log_event({"event": "collect_finished_failed", "reason": record["reason"]})
        print(json.dumps(record, indent=1), flush=True)
        return EXIT_FAILED
    if (LAB / POOL_DATASET).exists() and not (LAB / POOL_DATASET / "bundle.json").is_file():
        print(json.dumps({"status": "BLOCKED_PARTIAL_DATASET", "path": POOL_DATASET,
                          "action": "inspect manually; this driver never deletes an incomplete "
                                    "dataset"}, indent=1), flush=True)
        return EXIT_BLOCKED
    if halt_on_stop():
        return EXIT_PAUSED
    run_cli(["prepare-data", "--runs", run_path, "--out", POOL_DATASET, "--split-seed",
             POOL_SPLIT_SEED, "--resource-scope", "shared_project"])
    return finish_pool(authorization, reverification=False)


def finish_pool(authorization, *, reverification):
    run_path = select_attempt(POOL_RUN_BASE)
    try:
        audit = parse_child_json(run_cli(["audit-data", "--dataset", POOL_DATASET]))
    except (RuntimeError, OSError) as exc:
        audit, audit_error = None, str(exc)[:400]
    else:
        audit_error = None
    if not isinstance(audit, dict):
        record = {"schema": "c-base-v2-data-version-v1", "protocol": PROTOCOL,
                  "status": "FINISHED_FAILED", "queue_id": POOL_QUEUE_ID, "run": run_path,
                  "reason": f"audit-data produced no structured receipt: {audit_error}",
                  "created_utc": utc_now()}
        write_json(DATA_VERSION, record)
        print(json.dumps(record, indent=1), flush=True)
        return EXIT_FAILED
    registry = harvest_registry()
    disjoint = family_disjointness(registry, pool_dataset=LAB / POOL_DATASET)
    bundle = safe_json(LAB / POOL_DATASET / "bundle.json") or {}
    payload = bundle.get("payload") or {}
    attempts, rows = payload.get("attempts") or [], payload.get("episodes") or []
    families = sorted({row["group"] for row in rows if isinstance(row.get("group"), str)})
    accepted = len(rows)
    problems = []
    if not disjoint["disjoint"]:
        problems.append("family collision against the structured registry: pool "
                        f"{disjoint['pool_collisions'][:3]}, plan "
                        f"{disjoint['seed_plan_collisions'][:3]}, duplicates "
                        f"{disjoint['pool_duplicate_attempt_seeds'][:5]}")
    if len(families) != accepted:
        problems.append(f"accepted episodes {accepted} but distinct families {len(families)}: one "
                        "family may not appear twice inside one pool")
    if accepted < POOL_MIN_ACCEPTED_FAMILIES:
        problems.append(f"accepted attempts {accepted} < required base families "
                        f"{POOL_MIN_ACCEPTED_FAMILIES}")
    if {row.get("seed") for row in attempts} != set(pool_seeds()):
        problems.append("the pool attempt seeds are not exactly the planned fresh block")
    if audit.get("purpose") != "research":
        problems.append(f"the pool purpose is {audit.get('purpose')!r}, not research")
    record = {"schema": "c-base-v2-data-version-v1", "protocol": PROTOCOL,
              "status": "FINISHED_FAILED" if problems else "QUALIFIED",
              "reason": "; ".join(problems) or None,
              "queue_id": POOL_QUEUE_ID, "run": run_path, "dataset": POOL_DATASET,
              "attempted": len(attempts), "accepted": accepted,
              "accepted_fraction": round(accepted / len(attempts), 4) if attempts else None,
              "distinct_base_families": len(families),
              "minimum_base_families_required": POOL_MIN_ACCEPTED_FAMILIES,
              "split_counts": audit.get("splits"), "purpose": audit.get("purpose"),
              "coverage": payload.get("coverage"), "bundle_sha256": bundle.get("sha256"),
              "split_seed": POOL_SPLIT_SEED,
              "pool_seeds": {"first": POOL_SEED_BASE, "count": POOL_ATTEMPTS},
              "family_disjointness": {key: disjoint[key] for key in
                                      ("disjoint", "seed_plan_collisions", "pool_collisions",
                                       "pool_duplicate_attempt_seeds", "excluded_family_count",
                                       "excluded_existing_families", "new_family",
                                       "family_definition", "proof")},
              "audit_receipt": audit, "reverification_only": bool(reverification),
              "rebuild_forbidden": True, "created_utc": utc_now(),
              "authorization": {"path": authorization.get("path"),
                                "sha256": authorization.get("sha256")}}
    write_json(DATA_VERSION, record)
    log_event({"event": "pool_qualified" if record["status"] == "QUALIFIED"
               else "pool_finished_failed", "status": record["status"],
               "attempted": record["attempted"], "accepted": record["accepted"]})
    print(json.dumps({key: record[key] for key in
                      ("status", "reason", "attempted", "accepted", "distinct_base_families",
                       "bundle_sha256", "split_counts")}, indent=1), flush=True)
    return EXIT_OK if record["status"] == "QUALIFIED" else EXIT_BLOCKED


# --------------------------------------------------------------------------------------------
# one training / one evaluation
# --------------------------------------------------------------------------------------------
def action_train(_argv, *, authorization, arm, seed):
    if not authorization["granted"]:
        print(f"[s2] blocked: {authorization['reason']}", flush=True)
        return EXIT_BLOCKED
    if stop_present():
        print(f"[s2] PAUSED: STOP present at {STOP}", flush=True)
        return EXIT_PAUSED
    try:
        unit = unit_by_id(f"{arm}_seed{seed}")
    except ValueError as exc:
        print(f"[s2] usage error: {exc}", flush=True)
        return EXIT_USAGE
    cost = read_cost_basis()
    if not cost["certified"]:
        print(json.dumps({"status": "BLOCKED_UNCERTIFIED_COST", "reasons": cost["reasons"]},
                         indent=1), flush=True)
        return EXIT_BLOCKED
    data = safe_json(DATA_VERSION) or {}
    if data.get("status") != "QUALIFIED":
        print(json.dumps({"status": "BLOCKED_POOL_NOT_QUALIFIED",
                          "data_version_status": data.get("status"),
                          "reason": data.get("reason")}, indent=1), flush=True)
        return EXIT_BLOCKED
    max_seconds = int(cost["projection"]["admitted_per_model_max_seconds"])
    train_run, _eval_run, checkpoint = unit_paths(unit)
    if training_complete(unit):
        print(f"[s2] training already complete: {unit['id']} ({train_run})", flush=True)
    else:
        state = attempt_state(train_run)
        config = write_unit_config(unit, max_seconds=max_seconds)
        if state == "partial":
            if halt_on_stop():
                return EXIT_PAUSED
            run_cli(["train-resume", "--run", train_run, "--execute"])
        elif state == "absent":
            remaining = remaining_cap_seconds(cost)
            if remaining is not None and remaining < max_seconds:
                print(json.dumps({"status": "BLOCKED_CAP_REMAINING", "model": unit["id"],
                                  "needed_seconds": max_seconds, "remaining_seconds": remaining,
                                  "note": "this driver never enlarges the campaign cap"},
                                 indent=1), flush=True)
                return EXIT_BUDGET
            if halt_on_stop():
                return EXIT_PAUSED
            run_cli(["train", "--run", train_run, "--config", str(config), "--dataset",
                     POOL_DATASET, "--execute"])
        else:
            print(f"[s2] training attempt {train_run} is {state}; the FAILED attempt stays on disk "
                  "as evidence and a fresh unit path is required", flush=True)
            return EXIT_FAILED
    progress = read_progress(train_run)
    recorded, context = manifest_arm_value(train_run)
    expected = arm_weight(unit["arm"])
    problems = []
    if progress.get("status") != "COMPLETE" \
            or int(progress.get("done") or 0) < RECIPE["updates"]:
        problems.append(f"training receipt is {progress.get('status')} at "
                        f"{progress.get('done')}/{progress.get('total')} updates")
    if recorded != expected:
        problems.append(f"the training manifest records pretrained_backbone_weights={recorded!r} but "
                        f"arm {unit['arm']} requires {expected!r}")
    trained_pool = pool_identity(context.get("dataset"))
    if data.get("bundle_sha256"):
        if not trained_pool:
            problems.append(f"the trained dataset {context.get('dataset')!r} has no bundle whose "
                            "payload matches its own declared digest, so the pool binding cannot be "
                            "verified")
        elif trained_pool != data["bundle_sha256"]:
            problems.append("this model was not trained on the qualified pool byte-for-byte: the "
                            "training run's bundle declares "
                            f"{str(trained_pool)[:16]} but the qualified record is "
                            f"{str(data['bundle_sha256'])[:16]}")
    # The single-factor claim is about how a model STARTED, so the evidence has to come from the
    # committed initialisation.  `unit_paths` hands back the FINAL checkpoint, whose conv1 has been
    # trained for 10,000 updates and can therefore never equal the pretrained reference: that made this
    # guard unsatisfiable and invalidated a campaign whose arms were in fact correctly initialised
    # (step_000000 conv1 for both PRETRAINED models is the reference digest 3b3965901bdef7..., while
    # the two RANDOM models differ from it and from each other).
    init_checkpoint = f"{train_run}/checkpoints/step_000000"
    evidence = extract_initialisation_evidence(init_checkpoint) \
        if (LAB / init_checkpoint).is_dir() \
        else {"error": f"initial checkpoint absent: {init_checkpoint}"}
    if evidence.get("error"):
        problems.append(f"initialisation evidence failed: {evidence['error']}")
    if evidence.get("cuda_session_created"):
        problems.append("the evidence child created a CUDA session; extraction must be CPU-only")
    row = build_arm_row(unit, train_run, checkpoint, expected, recorded, context, evidence,
                        bundle_sha=data.get("bundle_sha256"))
    rows = upsert_arm_receipt(row)
    cross = arm_evidence_check(rows, weight={"reference_sha256": evidence.get("reference_sha256")})
    write_cap_ledger_entry({"event": "trained", "model": unit["id"], "run": train_run,
                            "active_seconds": progress.get("elapsed_seconds"),
                            "budget_seconds": progress.get("budget_seconds")})
    log_event({"event": "trained" if not problems else "train_incomplete",
               "model": unit["id"], "run": train_run, "arm": unit["arm"], "seed": seed,
               "recorded_pretrained": recorded, "problems": problems, "cross_arm": cross})
    print(json.dumps({"model": unit["id"], "run": train_run, "status": progress.get("status"),
                      "expected_pretrained_backbone_weights": expected,
                      "recorded_pretrained_backbone_weights": recorded,
                      "conv1_equals_reference": evidence.get("conv1_equals_reference"),
                      "initial_digest": evidence.get("initial_digest"),
                      "admitted_max_seconds": max_seconds, "problems": problems,
                      "cross_arm_problems": cross}, indent=1, ensure_ascii=False), flush=True)
    # A unit is judged on its own evidence.  ``cross`` compares the arm set, so after the first of four
    # units it can only ever report "1 of 4 models"; treating that as a unit failure halted the whole
    # campaign mid-flight, on a clean unit, and refused to train the remaining three.  The same arm
    # check runs again over the full receipt set in the analysis, so completeness is still required -
    # just at the level where all four units exist.
    return EXIT_OK if not problems else EXIT_FAILED


def action_evaluate(_argv, *, authorization, model_id):
    if not authorization["granted"]:
        print(f"[s2] blocked: {authorization['reason']}", flush=True)
        return EXIT_BLOCKED
    if stop_present():
        print(f"[s2] PAUSED: STOP present at {STOP}", flush=True)
        return EXIT_PAUSED
    try:
        unit = unit_by_id(model_id)
    except ValueError as exc:
        print(f"[s2] usage error: {exc}", flush=True)
        return EXIT_USAGE
    cost = read_cost_basis()
    if not cost["certified"]:
        print(json.dumps({"status": "BLOCKED_UNCERTIFIED_COST", "reasons": cost["reasons"]},
                         indent=1), flush=True)
        return EXIT_BLOCKED
    if not training_complete(unit):
        print(json.dumps({"status": "BLOCKED_MODEL_NOT_TRAINED", "model": unit["id"]}, indent=1),
              flush=True)
        return EXIT_BLOCKED
    _train_run, eval_run, checkpoint = unit_paths(unit)
    if evaluation_receipt(eval_run)["complete"]:
        print(f"[s2] evaluation already complete: {unit['id']} ({eval_run})", flush=True)
        return EXIT_OK
    if not (LAB / checkpoint).is_dir():
        print(json.dumps({"status": "BLOCKED_CHECKPOINT_ABSENT", "checkpoint": checkpoint},
                         indent=1), flush=True)
        return EXIT_BLOCKED
    per_reset = float(cost["components"]["closed_loop_evaluation_per_home_reset"]
                      ["seconds_upper_bound"])
    budget = min(86400, max(600, ceil_int(per_reset * len(unit["reset_seeds"]) * 4) + 180))
    remaining = remaining_cap_seconds(cost)
    if remaining is not None and budget > remaining:
        print(json.dumps({"status": "BLOCKED_CAP_REMAINING", "budget": budget,
                          "remaining_cap_seconds": remaining,
                          "note": "no budget is enlarged to make a job fit"}, indent=1), flush=True)
        return EXIT_BUDGET
    if halt_on_stop():
        return EXIT_PAUSED
    if (LAB / eval_run / "manifest.json").is_file():
        run_cli(["evaluate-resume", "--run", eval_run, "--execute"])
    else:
        run_cli(["evaluate", "--run", eval_run, "--checkpoint", checkpoint, "--seeds",
                 *unit["reset_seeds"], "--purpose", "research", "--execute", "--max-seconds",
                 budget])
    receipt = evaluation_receipt(eval_run)
    write_cap_ledger_entry({"event": "evaluated", "model": unit["id"], "run": eval_run,
                            "active_seconds": receipt["elapsed_seconds"],
                            "budget_seconds": receipt["budget_seconds"], "done": receipt["done"],
                            "planned": receipt["planned"]})
    log_event({"event": "home_eval_complete" if receipt["complete"] else "home_eval_incomplete",
               "model": unit["id"], "run": eval_run, "status": receipt["status"],
               "done": receipt["done"], "planned": receipt["planned"],
               "budget_compliant": receipt["budget_compliant"],
               "budget_partial_artifacts": receipt["budget_partial_artifacts"]})
    print(json.dumps({"model": unit["id"], "run": eval_run, "receipt": receipt}, indent=1,
                     ensure_ascii=False), flush=True)
    if receipt["complete"]:
        return EXIT_OK
    if receipt["status"] == "BUDGET_EXHAUSTED":
        return EXIT_BUDGET
    if receipt["status"] == "PAUSED":
        return EXIT_PAUSED
    return EXIT_FAILED


# --------------------------------------------------------------------------------------------
# campaign cap ledger
# --------------------------------------------------------------------------------------------
def write_cap_ledger_entry(entry):
    numbers = protocol_numbers()
    ledger = safe_json(CAP_LEDGER) or {"schema": "c-base-v2-cap-ledger-v1", "protocol": PROTOCOL,
                                       "entries": [], "cap_hours": numbers["cap_hours"]}
    entries = [row for row in ledger.get("entries", [])
               if not (row.get("event") == entry.get("event")
                       and row.get("model") == entry.get("model"))]
    entries.append(dict(entry, recorded_utc=utc_now()))
    entries.sort(key=lambda row: str(row.get("model")))
    active = sum(float(row.get("active_seconds") or 0.0) for row in entries)
    cap = float(numbers["cap_hours"]) * 3600.0
    digest12, _ = campaign_digest12()
    row = {**ledger, "campaign_digest12": digest12, "cap_hours": numbers["cap_hours"],
           "cap_seconds": cap, "entries": entries, "active_seconds_recorded": round(active, 3),
           "cap_definition": ("the 2 h cap counts this campaign's four trainings and 200 home resets; "
                              "the cost probe and the new-cohort collection are reported separately "
                              "and are also carried in the including-preparation projection of "
                              "COST_BASIS_MEASURED.json"),
           "overrun_seconds": round(max(0.0, active - cap), 3), "exceeded": active > cap,
           "updated_utc": utc_now()}
    write_json(CAP_LEDGER, row)
    return row


def remaining_cap_seconds(cost):
    """Conservative projection of what is left under the cap, or None when it cannot be computed."""
    numbers = protocol_numbers()
    ledger = safe_json(CAP_LEDGER) or {}
    projection = cost.get("projection") or {}
    per_train, per_eval = projection.get("per_model_training_seconds"), \
        projection.get("per_model_evaluation_seconds")
    if per_train is None or per_eval is None:
        return None
    spent = float(ledger.get("active_seconds_recorded") or 0.0)
    cap = float(numbers["cap_hours"]) * 3600.0
    all_units = units()
    trained = sum(1 for unit in all_units if training_complete(unit))
    evaluated = sum(1 for unit in all_units if evaluation_complete(unit))
    outstanding = (len(all_units) - trained) * (float(per_train) + float(per_eval)) \
        + (trained - evaluated) * float(per_eval)
    return round(cap - spent - outstanding, 3)


# --------------------------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------------------------
def verified_eval_outcome(eval_run):
    """Let the lab's own evaluator re-verify every committed episode, then read its counts."""
    if not (LAB / eval_run / "manifest.json").is_file():
        return {"error": f"no evaluation manifest at {eval_run}"}
    try:
        report = parse_child_json(run_cli(["evaluation-report", "--run", eval_run]))
    except (RuntimeError, OSError) as exc:
        return {"error": str(exc)[:400]}
    if not isinstance(report, dict):
        return {"error": "evaluation-report returned no structured result"}
    return report


def action_analyse(_argv, *, authorization):
    if not authorization["granted"]:
        print(f"[s2] blocked: {authorization['reason']}", flush=True)
        return EXIT_BLOCKED
    numbers = protocol_numbers()
    of = numbers["resets_per_model"]
    evidence_rows = list((safe_json(ARM_RECEIPTS) or {}).get("models", []))
    rows = []
    for unit in units():
        train_run, eval_run, checkpoint = unit_paths(unit)
        report = verified_eval_outcome(eval_run)
        receipt = evaluation_receipt(eval_run)
        home = (report.get("conditions") or {}).get("home") or {}
        eligible = int(home.get("count") or 0)
        successes = int(home.get("successes") or 0)
        partition = episode_partition(of, eligible, len(receipt["budget_partial_artifacts"]),
                                      technical=bool(report.get("error"))
                                      or receipt["status"] in ("FAILED", "BUDGET_OVERRUN"))
        verified = bool(receipt["complete"]) and not report.get("error") \
            and int(report.get("completed") or 0) == of and eligible == of
        rows.append({"model": unit["id"], "arm": unit["arm"], "seed": unit["seed"],
                     "successes": successes, "partition": partition,
                     "verified_complete": verified, "receipt_status": receipt["status"],
                     "policy_failures": int(home.get("policy_failures") or 0),
                     "eval_run": eval_run, "train_run": train_run, "checkpoint": checkpoint,
                     "reset_window": [unit["reset_seeds"][0], unit["reset_seeds"][-1]],
                     "elapsed_seconds": receipt["elapsed_seconds"],
                     "budget_compliant": receipt["budget_compliant"],
                     "budget_partial_artifacts": receipt["budget_partial_artifacts"],
                     "report_error": report.get("error"),
                     "report_planned": report.get("planned"),
                     "report_completed": report.get("completed")})
    reference = evidence_rows[0].get("reference_sha256") if evidence_rows else None
    weight_file = weight_file_candidates()
    problems = arm_evidence_check(evidence_rows, weight={"reference_sha256": reference})
    if not weight_file["verified"]:
        problems.append("the admitted pretrained weight file is not locally verified; the arm "
                        "evidence has no reference")
    data = safe_json(DATA_VERSION) or {}
    if data.get("status") != "QUALIFIED":
        problems.append(f"data version is {data.get('status') or 'ABSENT'}: "
                        f"{data.get('reason') or 'run --collect'}")
    cost = read_cost_basis()
    if not cost["certified"]:
        problems.append("cost basis is not certified: " + "; ".join(cost["reasons"]))
    ledger = safe_json(CAP_LEDGER) or {}
    gate = analysis_gate(rows, gate=numbers["gate"], arm_problems=problems)
    if ledger.get("exceeded"):
        gate["cap_exceeded_during_campaign"] = True
    decision = {
        "schema": "l1-c-base-competence-v2-decision-v1", "protocol": PROTOCOL,
        "parent_protocol": getattr(PROTOCOL_MODULE, "PARENT_PROTOCOL", None),
        "campaign_digest12": campaign_digest12()[0], "decided_at_utc": utc_now(),
        "verdict": gate["verdict"], "scientific_status": gate.get("scientific_verdict"),
        "technically_incomplete": gate["technically_incomplete"],
        "must_not_be_read_as_a_scientific_negative": gate.get(
            "must_not_be_read_as_a_scientific_negative", False),
        "frozen_rule": {
            "single_factor": ("TrainSpec.pretrained_backbone_weights: None (RANDOM_INIT) versus "
                              "ResNet18_Weights.IMAGENET1K_V1 (PRETRAINED_INIT); nothing else may "
                              "differ"),
            "gate": gate["gate"], "unit": "full-task success rate on fresh home resets",
            "meaning": numbers["gate"].get("meaning"), "decided_before_any_result": True},
        "design": {"arms": list(numbers["arms"]), "seeds": numbers["seeds"],
                   "models": numbers["models"], "updates": numbers["updates"],
                   "resets_per_model": of, "episodes": numbers["episodes"], "recipe": RECIPE,
                   "pairing": gate.get("pairing"),
                   "input_contract": getattr(PROTOCOL_MODULE, "INPUT_CONTRACT", None),
                   "success_contract": getattr(PROTOCOL_MODULE, "SUCCESS_CONTRACT", None)},
        "episode_categories": gate["episode_categories"],
        "planned_episodes": gate["planned_episodes"],
        "observed_eligible_episodes": gate["observed_eligible_episodes"],
        "data_version": {key: data.get(key) for key in
                         ("status", "queue_id", "attempted", "accepted", "accepted_fraction",
                          "distinct_base_families", "bundle_sha256", "reason", "split_counts")},
        "family_disjointness": data.get("family_disjointness"),
        "cost_basis": {"path": relative(COST_BASIS), "certified": cost["certified"],
                       "projection": cost["projection"], "reasons": cost["reasons"]},
        "cap_ledger": ledger,
        "arm_receipts": {row.get("model"): {key: row.get(key) for key in
                                            ("arm", "seed", "spec_pretrained_backbone_weights",
                                             "conv1_equals_reference", "conv1_sha256",
                                             "initial_digest", "dataset_sha256",
                                             "training_identity_sha256",
                                             "runtime_initialization_recorded_by_the_lab")}
                         for row in evidence_rows},
        "integrity_problems": problems, "completeness_problems": gate["completeness_problems"],
        "per_model": gate["per_model"],
        "candidate_mean_pp": gate.get("candidate_mean_pp"),
        "control_mean_pp": gate.get("control_mean_pp"),
        "mean_advantage_pp": gate.get("mean_advantage_pp"),
        "mean_advantage_required_pp": gate.get("mean_advantage_required_pp"),
        "per_candidate_checks": gate.get("per_candidate_checks"),
        "evaluation_detail": rows,
        "historical_results_not_reused_or_repeated": [
            "extensions/manipulation_lab/reports/c01_support_freeze_20260930/C01_DECISION.json "
            "(0/200 at this recipe; that version is closed and its pools stay exposed and unused)",
            "extensions/manipulation_lab/reports/rc1_pilot_decision_20260930/"
            "RC1_PILOT_DECISION.json (candidate closed negative; its queues stay unused)"],
        "not_claimed": ["spatial generalisation", "statistical significance",
                        "that a negative here proves pretraining never matters",
                        "that a qualified baseline is a method result"],
        "plan_vs_code_disagreements_carried_forward": [
            "batch size (inherited 4 vs the instruction's 8): RECIPE keeps 4 and the certification is "
            "measured, so a deliberate change to 8 re-measures and may refuse the cap",
            "cap definition (the frozen protocol projects excluding collection; plan 04 P-C includes "
            "preparation cost): both projections are computed and both must pass",
            "runtime_identity() still records the constant 'random_resnet18_random_act_no_download' "
            "even when the knob is set, so ARMS_RECEIPT.json is the proof; src/** is not owned by "
            "this task"]}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(DECISION_JSON, decision)
    DECISION_MD.write_text(render_markdown(decision, gate), encoding="utf-8", newline="\n")
    # the decision record is the only source of the verdict here; an earlier refactor dropped the
    # local binding and every analyse call died with NameError after writing the file
    verdict = decision["verdict"]
    log_event({"event": "analysed", "verdict": verdict, "decision": relative(DECISION_JSON)})
    print(json.dumps({"verdict": verdict, "scientific_status": decision["scientific_status"],
                      "candidate_mean_pp": decision.get("candidate_mean_pp"),
                      "control_mean_pp": decision.get("control_mean_pp"),
                      "mean_advantage_pp": decision.get("mean_advantage_pp"),
                      "completeness_problems": gate["completeness_problems"],
                      "integrity_problems": problems, "decision": relative(DECISION_JSON),
                      "analysis": relative(DECISION_MD)}, indent=1, ensure_ascii=False), flush=True)
    return EXIT_FAILED if verdict == "TECHNICALLY_INCOMPLETE" else EXIT_OK


def render_markdown(decision, gate):
    numbers = protocol_numbers()
    lines = ["# S2 / C_BASELINE_COMPETENCE_V2 decision", "",
             f"Protocol `{decision['protocol']}`, campaign digest `{decision['campaign_digest12']}`, "
             f"decided {decision['decided_at_utc']}.", "", "## Verdict", "",
             f"* **`{decision['verdict']}`**",
             f"* scientific status: `{decision['scientific_status']}`",
             f"* technically incomplete: `{decision['technically_incomplete']}`"]
    if decision["verdict"] == "TECHNICALLY_INCOMPLETE":
        lines += ["", "This is a state of the protocol, not a scientific negative: no "
                  "`BASELINE_NOT_QUALIFIED_CLOSE_VERSION` claim is written while any planned job "
                  "lacks a complete verified receipt.", "", "### Completeness problems", ""]
        lines += [f"* {item}" for item in gate["completeness_problems"]] or ["* none"]
    lines += ["", "## Frozen single factor", "", decision["frozen_rule"]["single_factor"], "",
              f"Gate (frozen before results): `{json.dumps(decision['frozen_rule']['gate'])}`", "",
              "## Data version", "",
              f"* pool `{decision['data_version'].get('queue_id')}`: status "
              f"`{decision['data_version'].get('status')}`, attempted "
              f"`{decision['data_version'].get('attempted')}`, accepted "
              f"`{decision['data_version'].get('accepted')}`, base families "
              f"`{decision['data_version'].get('distinct_base_families')}`",
              f"* bundle sha256 `{decision['data_version'].get('bundle_sha256')}`",
              f"* existing families excluded from reuse: "
              f"{(decision.get('family_disjointness') or {}).get('excluded_family_count')}", "",
              "## Episode accounting (plan 04 section 3)", "",
              "| model | arm | seed | planned | eligible | budget-partial | technical | not started "
              "| successes | rate pp | receipt |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"
              "---|"]
    for model_id, partition in sorted((decision["episode_categories"] or {}).items()):
        row = decision["per_model"].get(model_id, {})
        lines.append(f"| {model_id} | {row.get('arm')} | {row.get('seed')} | "
                     f"{partition.get('planned')} | {partition.get('completed_eligible')} | "
                     f"{partition.get('incomplete_budget_or_pause')} | "
                     f"{partition.get('technical_failure_without_valid_outcome')} | "
                     f"{partition.get('not_started')} | {row.get('successes')} | "
                     f"{row.get('rate_pp')} | {row.get('receipt_status')} |")
    lines += ["", "## Gate arithmetic", "",
              f"* candidate mean `{decision.get('candidate_mean_pp')}` pp",
              f"* matched control mean `{decision.get('control_mean_pp')}` pp",
              f"* mean advantage `{decision.get('mean_advantage_pp')}` pp against the frozen "
              f"{numbers['gate']['mean_advantage_over_matched_control_min_pp']} pp",
              f"* every candidate seed >= "
              f"{numbers['gate']['each_candidate_seed_min_successes']}/"
              f"{numbers['gate']['each_candidate_seed_of']}: "
              f"`{gate.get('every_candidate_seed_meets_min_successes')}`",
              f"* pairing: {gate.get('pairing') or decision['design'].get('pairing')}", "",
              "## Cost basis", "",
              f"* certified from measurement: `{decision['cost_basis'].get('certified')}`",
              f"* projection: `{json.dumps(decision['cost_basis'].get('projection'))}`",
              f"* cap ledger: active `{(decision.get('cap_ledger') or {}).get('active_seconds_recorded')}` s "
              f"of `{(decision.get('cap_ledger') or {}).get('cap_seconds')}` s", "",
              "## Integrity", ""]
    lines += [f"* {item}" for item in decision["integrity_problems"]] or ["* no integrity problems"]
    lines += ["", "## Arm receipts", ""]
    for model_id, row in sorted((decision["arm_receipts"] or {}).items()):
        lines.append(f"* `{model_id}`: manifest value `{row.get('spec_pretrained_backbone_weights')}`, "
                     f"conv1 matches torchvision `{row.get('conv1_equals_reference')}`, conv1 sha256 "
                     f"`{str(row.get('conv1_sha256'))[:16]}...`, initial digest "
                     f"`{str(row.get('initial_digest'))[:16]}...`, pool sha256 "
                     f"`{str(row.get('dataset_sha256'))[:16]}...`, lab identity string "
                     f"`{row.get('runtime_initialization_recorded_by_the_lab')}`")
    lines += ["", "## What this does not claim", ""]
    lines += [f"* {item}" for item in decision["not_claimed"]]
    lines += ["", "## Plan/code disagreements carried into this version", ""]
    lines += [f"* {item}" for item in decision["plan_vs_code_disagreements_carried_forward"]]
    lines += ["", "## Historical results this stage must not repeat or reuse", ""]
    lines += [f"* {item}" for item in decision["historical_results_not_reused_or_repeated"]]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------
# status / single-flight lock / dispatch
# --------------------------------------------------------------------------------------------
def action_status(_argv):
    digest12, _ = campaign_digest12()
    numbers = protocol_numbers()
    cost = read_cost_basis()
    registry = harvest_registry()
    rows = []
    for unit in units():
        train_run, eval_run, checkpoint = unit_paths(unit)
        rows.append({"model": unit["id"], "arm": unit["arm"], "seed": unit["seed"],
                     "pretrained_backbone_weights": unit["pretrained_backbone_weights"],
                     "train_run": train_run, "eval_run": eval_run, "checkpoint": checkpoint,
                     "reset_window": [unit["reset_seeds"][0], unit["reset_seeds"][-1]],
                     "trained": training_complete(unit), "evaluated": evaluation_complete(unit),
                     "evaluation_status": evaluation_receipt(eval_run)["status"]})
    print(json.dumps({
        "schema": SCHEMA, "protocol": PROTOCOL, "campaign_digest12": digest12,
        "project_root": str(PROJECT), "lab_root": str(LAB),
        "production_interpreter": str(PROD_PY), "interpreter_matches": same_interpreter(),
        "stop_file": str(STOP), "stop_present": stop_present(),
        "campaign_lock_present": CAMPAIGN_LOCK.is_file(),
        "authorization_marker_expected":
            "reports/l1_model_master_20261001/LAUNCH_AUTHORIZATION_C_BASE_COMPETENCE_V2.json",
        "protocol_drift": protocol_drift(),
        "data_version": (safe_json(DATA_VERSION) or {}).get("status"),
        "cost_basis": {"exists": cost["exists"], "certified": cost["certified"],
                       "reasons": cost["reasons"],
                       "admitted_per_model_max_seconds": cost.get(
                           "admitted_per_model_max_seconds")},
        "cap_ledger": safe_json(CAP_LEDGER),
        "arm_receipts": [{key: row.get(key) for key in
                          ("model", "arm", "seed", "spec_pretrained_backbone_weights",
                           "conv1_equals_reference", "initial_digest", "dataset_sha256")}
                         for row in (safe_json(ARM_RECEIPTS) or {}).get("models", [])],
        "units": rows, "decision_present": DECISION_JSON.is_file(),
        "decision_verdict": (safe_json(DECISION_JSON) or {}).get("verdict"),
        "registry_files_scanned": registry["files_scanned"],
        "size": {"models": numbers["models"], "episodes": numbers["episodes"],
                 "cap_hours": numbers["cap_hours"]}}, indent=1, ensure_ascii=False), flush=True)
    return EXIT_OK


def acquire_campaign_lock():
    """Single-flight pid lock; a live driver is verified by command line and never stolen."""
    try:
        import psutil
    except ImportError:
        raise SystemExit(f"the single-flight lock needs psutil; run this driver with {PROD_PY}")
    PID_LOCK.parent.mkdir(parents=True, exist_ok=True)
    if PID_LOCK.exists():
        token = safe_json(PID_LOCK)
        if not isinstance(token, dict):
            raise SystemExit(f"unreadable campaign pid lock {PID_LOCK}; inspect and remove it "
                             "manually")
        pid = token.get("pid")
        alive, cmdline = False, ""
        try:
            process = psutil.Process(pid)
            alive = process.is_running() and process.status() != psutil.ZombieProcess
            cmdline = " ".join(process.cmdline())
        except psutil.NoSuchProcess:
            alive = False
        except (psutil.AccessDenied, TypeError):
            raise SystemExit(f"cannot verify the campaign pid lock owner (pid {pid}); inspect "
                             f"{PID_LOCK}")
        if alive and Path(__file__).name in cmdline:
            raise SystemExit(f"another C_BASELINE_COMPETENCE_V2 driver is live (pid {pid}); "
                             "single-flight refused")
        print(f"[s2] stale campaign lock for pid {pid} ({'live foreign process' if alive else 'dead'}"
              "); taking over", flush=True)
    token = {"pid": os.getpid(), "created": time.time(), "script": Path(__file__).name,
             "protocol": PROTOCOL, "campaign_digest12": campaign_digest12()[0]}
    write_json(PID_LOCK, token)
    return token


def release_campaign_lock(token):
    try:
        if safe_json(PID_LOCK) == token:
            PID_LOCK.unlink()
    except (OSError, ValueError):
        pass


def dispatch_prerequisites():
    """Everything the campaign needs except the live GPU window, which each launch re-checks."""
    admission = build_admission()
    blockers = [item for item in admission["blockers"]
                if not item.startswith("S1 holds the single GPU")]
    return blockers, admission


def action_dispatch(argv, *, authorization):
    if not authorization["granted"]:
        print(json.dumps({"status": "BLOCKED_AUTHORIZATION",
                          "reason": authorization["reason"]}, indent=1), flush=True)
        return EXIT_BLOCKED
    if stop_present():
        print(f"[s2] PAUSED: STOP present at {STOP}; the chain will not launch anything", flush=True)
        return EXIT_PAUSED
    token = acquire_campaign_lock()
    try:
        numbers = protocol_numbers()
        print(f"[s2] dispatching {PROTOCOL} campaign digest {authorization['digest12']}: "
              f"{numbers['models']} models x {numbers['resets_per_model']} fresh home resets = "
              f"{numbers['episodes']} attempts, cap {numbers['cap_hours']} h", flush=True)
        blockers, admission = dispatch_prerequisites()
        if blockers:
            print(json.dumps({"status": "HALTED_PREREQUISITES", "blockers": blockers,
                              "verdict": admission["verdict"]}, indent=1), flush=True)
            log_event({"event": "dispatch_halted_prerequisites", "blockers": blockers})
            return EXIT_BLOCKED
        # 1. measured cost basis
        cost = read_cost_basis()
        if not cost["certified"]:
            print("[s2] step 1/5 cost probe", flush=True)
            code = action_cost_probe(argv, authorization=authorization)
            if code != EXIT_OK:
                print(json.dumps({"status": "HALTED_COST_PROBE", "exit": code,
                                  "reasons": read_cost_basis()["reasons"]}, indent=1), flush=True)
                return code
            cost = read_cost_basis()
            if not cost["certified"]:
                print(json.dumps({"status": "HALTED_CAP_NOT_CERTIFIED",
                                  "reasons": cost["reasons"]}, indent=1), flush=True)
                return EXIT_BLOCKED
        else:
            print("[s2] step 1/5 cost basis already certified (measured)", flush=True)
        # 2. new family-disjoint pool
        data = safe_json(DATA_VERSION) or {}
        if data.get("status") != "QUALIFIED":
            print("[s2] step 2/5 collect the new family-disjoint pool", flush=True)
            code = action_collect(argv, authorization=authorization)
            data = safe_json(DATA_VERSION) or {}
            if code != EXIT_OK or data.get("status") != "QUALIFIED":
                print(json.dumps({"status": "HALTED_AT_COLLECT", "exit": code,
                                  "data_version": {key: data.get(key) for key in
                                                   ("status", "reason", "attempted", "accepted")}},
                                 indent=1), flush=True)
                return code if code != EXIT_OK else EXIT_BLOCKED
        else:
            print("[s2] step 2/5 pool already qualified (idempotent re-entry)", flush=True)
        # 3. the four trainings
        for index, unit in enumerate(units(), start=1):
            if stop_present():
                print(f"[s2] PAUSED at a unit boundary before {unit['id']}", flush=True)
                return EXIT_PAUSED
            remaining = remaining_cap_seconds(cost)
            if remaining is not None and remaining <= 0:
                print(json.dumps({"status": "HALTED_CAP_SPENT", "model": unit["id"],
                                  "remaining_cap_seconds": remaining,
                                  "note": "the cap is not enlarged to finish the campaign"},
                                 indent=1), flush=True)
                return EXIT_BUDGET
            print(f"[s2] step 3/5 training {index}/4 {unit['id']}", flush=True)
            code = action_train(argv, authorization=authorization, arm=unit["arm"],
                                seed=unit["seed"])
            if code != EXIT_OK:
                print(json.dumps({"status": "HALTED_AT_TRAINING", "model": unit["id"],
                                  "exit": code}, indent=1), flush=True)
                return code
        # 4. the four evaluation units (50 fresh home resets each)
        for index, unit in enumerate(units(), start=1):
            if stop_present():
                print(f"[s2] PAUSED at a unit boundary before evaluating {unit['id']}", flush=True)
                return EXIT_PAUSED
            print(f"[s2] step 4/5 evaluating {index}/4 {unit['id']}", flush=True)
            code = action_evaluate(argv, authorization=authorization, model_id=unit["id"])
            if code != EXIT_OK:
                print(json.dumps({"status": "HALTED_AT_EVALUATION", "model": unit["id"],
                                  "exit": code,
                                  "meaning": "a budget-partial or paused evaluation stays in its own "
                                             "category; it is not a scientific failure"},
                                 indent=1), flush=True)
                return code
        # 5. the frozen gate
        print("[s2] step 5/5 analyse", flush=True)
        code = action_analyse(argv, authorization=authorization)
        ledger = safe_json(CAP_LEDGER) or {}
        log_event({"event": "dispatch_finished", "exit": code,
                   "verdict": (safe_json(DECISION_JSON) or {}).get("verdict"),
                   "active_seconds_recorded": ledger.get("active_seconds_recorded")})
        return code
    finally:
        release_campaign_lock(token)


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------
HEAVY_ACTIONS = ("--cost-probe", "--collect", "--train", "--evaluate", "--dispatch")


def build_parser():
    parser = argparse.ArgumentParser(
        prog=Path(__file__).name, description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Read-only actions: --status, --admission.  Dispatch actions all require "
                "--authorization <marker> bound to protocol C_BASELINE_COMPETENCE_V2.  "
                "Exit codes: 0 ok, 2 usage, 3 paused, 4 budget, 5 execution failure, 6 blocked by a "
                "gate."))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--admission", action="store_true",
                        help="recompute every entry condition on CPU and print the remaining "
                             "blockers (launches nothing)")
    action.add_argument("--cost-probe", action="store_true",
                        help="measure collection / per-update training / per-reset evaluation seconds "
                             "and write COST_BASIS_MEASURED.json")
    action.add_argument("--collect", action="store_true",
                        help="collect the new family-disjoint home pool and build the dataset")
    action.add_argument("--train", action="store_true",
                        help="train one model (requires --arm and --seed)")
    action.add_argument("--evaluate", action="store_true",
                        help="evaluate one model (requires --model)")
    action.add_argument("--dispatch", action="store_true",
                        help="serial unattended loop: cost-probe, certify cap, collect, 4 trainings, "
                             "4x50 fresh home resets, analyse")
    action.add_argument("--status", action="store_true", help="read receipts only")
    action.add_argument("--analyse", action="store_true",
                        help="apply the frozen gate and write S2_DECISION.json / S2_ANALYSIS.md")
    parser.add_argument("--arm", choices=list(ARM_WEIGHT), default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--model", default=None, help="unit id, e.g. PRETRAINED_INIT_seed886101")
    parser.add_argument("--authorization", default=None,
                        help="path to the structured authorization marker granting this protocol")
    return parser


def chosen_action(args, parser):
    """Return (name, requires_authorization, heavy) or None when no action was given."""
    table = [("--admission", args.admission, False, False),
             ("--cost-probe", args.cost_probe, True, True),
             ("--collect", args.collect, True, True),
             ("--train", args.train, True, True),
             ("--evaluate", args.evaluate, True, True),
             ("--dispatch", args.dispatch, True, True),
             ("--analyse", args.analyse, True, False),
             ("--status", args.status, False, False)]
    for row in table:
        if row[1]:
            return row
    parser.print_help()
    print("[s2] no action given; nothing dispatched", flush=True)
    return None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    selection = chosen_action(args, parser)
    if selection is None:
        return EXIT_USAGE
    name, _flag, _requires_auth, heavy = selection
    if name in HEAVY_ACTIONS:
        relayed = reexec_under_production(argv)
        if relayed is not None:
            return relayed
    state = authorization_state(args.authorization,
                                required_action="dispatch" if name == "--dispatch"
                                else name.strip("-"))
    try:
        if name == "--status":
            return action_status(argv)
        if name == "--admission":
            return action_admission(argv)
        if name == "--cost-probe":
            return action_cost_probe(argv, authorization=state)
        if name == "--collect":
            return action_collect(argv, authorization=state)
        if name == "--train":
            if not state["granted"]:
                print(f"[s2] blocked: {state['reason']}", flush=True)
                return EXIT_BLOCKED
            if not args.arm or args.seed is None:
                print("[s2] usage error: --train requires --arm and --seed", flush=True)
                return EXIT_USAGE
            return action_train(argv, authorization=state, arm=args.arm, seed=args.seed)
        if name == "--evaluate":
            if not state["granted"]:
                print(f"[s2] blocked: {state['reason']}", flush=True)
                return EXIT_BLOCKED
            if not args.model:
                print("[s2] usage error: --evaluate requires --model <id>", flush=True)
                return EXIT_USAGE
            return action_evaluate(argv, authorization=state, model_id=args.model)
        if name == "--analyse":
            return action_analyse(argv, authorization=state)
        if name == "--dispatch":
            return action_dispatch(argv, authorization=state)
    except KeyboardInterrupt:
        print("[s2] interrupted; no receipts were rewritten", flush=True)
        return EXIT_PAUSED
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"[s2] FAILED: {type(exc).__name__}: {exc}", flush=True)
        log_event({"event": "driver_error", "action": name,
                   "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
        return EXIT_FAILED
    return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())

