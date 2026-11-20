"""Measurement protocol schema, digest and source closure for the deployment-
efficiency package (G02).

A protocol document is validated field by field; unknown fields reject. The
digest is the canonical-JSON SHA256 of the validated document, and the source
closure pins the bytes of every module the run depends on so that a drifted
tool cannot execute under an old protocol identity.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Files whose exact bytes a run needs; the freeze records their hashes and the
#: runner re-hashes before every dispatch.
SOURCE_CLOSURE_FILES = (
    "research/deployment_efficiency/__init__.py",
    "research/deployment_efficiency/protocol.py",
    "research/deployment_efficiency/execution.py",
    "research/deployment_efficiency/latency_benchmark.py",
    "research/deployment_efficiency/fixed_policy_eval.py",
    "research/deployment_efficiency/analysis.py",
    "scripts/deployment_efficiency.py",
)

REQUIRED_TOP_LEVEL = frozenset({
    "schema", "protocol_id", "protocol_version", "created_utc",
    "task", "conditions", "models", "resets", "latency_plan",
    "quality_plan", "budget", "screens", "round_order", "seed_policy",
    "source_closure", "notes",
})
CONDITION_IDS = frozenset({"home", "joint_x_m020", "joint_x_p020",
                           "joint_y_m020", "joint_y_p020"})


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_closure():
    return {name: sha256_file(ROOT / name) for name in SOURCE_CLOSURE_FILES
            if (ROOT / name).is_file()}


def check_source_closure(closure, root=None):
    """Re-hash the closure against disk. Returns the list of drifted/missing files."""
    root = Path(root) if root else ROOT
    drifted = []
    for name, expected in closure.items():
        path = root / name
        if not path.is_file() or sha256_file(path) != expected:
            drifted.append(name)
    return drifted


def validate_protocol(doc):
    """Field-complete validation; unknown fields and missing fields both reject."""
    if not isinstance(doc, dict):
        raise ValueError("protocol must be a JSON object")
    unknown = sorted(set(doc) - REQUIRED_TOP_LEVEL)
    if unknown:
        raise ValueError(f"unknown protocol fields: {unknown}")
    missing = sorted(REQUIRED_TOP_LEVEL - set(doc))
    if missing:
        raise ValueError(f"missing protocol fields: {missing}")
    if doc["schema"] != "deployment-measurement-protocol-v1":
        raise ValueError(f"unexpected schema {doc['schema']!r}")
    if not doc["protocol_id"] or not doc["protocol_version"]:
        raise ValueError("protocol_id and protocol_version are required")
    conditions = doc["conditions"]
    if set(conditions["ids"]) != CONDITION_IDS or conditions["shared_base_resets"] <= 0:
        raise ValueError("conditions must be the five registered cells with a positive "
                         "shared_base_resets count")
    if doc["task"].get("name") != "pusht_so100_mujoco" or \
            doc["task"].get("success_predicate", {}).get("max_dxy_m") != 0.015:
        raise ValueError("task must be the registered MuJoCo PushT predicate, unchanged")
    models = doc["models"]
    if len(models) < 1:
        raise ValueError("at least one model is required")
    for model in models:
        for field in ("model_id", "weights_path", "policy_type", "serving_variant",
                      "weights_sha256", "obs_history", "horizon", "executed_chunk_length",
                      "normalization_space"):
            if field not in model:
                raise ValueError(f"model {model.get('model_id')!r} lacks {field!r}")
        if model["policy_type"] == "diffusion" and \
                model.get("training_noise_timesteps") is None:
            raise ValueError("diffusion models must record training_noise_timesteps")
    latency = doc["latency_plan"]
    for field in ("warmups_per_round", "measurements_per_round", "rounds",
                  "timing_fields", "batch_size"):
        if field not in latency:
            raise ValueError(f"latency_plan lacks {field!r}")
    if latency["batch_size"] != 1:
        raise ValueError("the primary latency measurement is batch=1")
    if latency["measurements_per_round"] <= 0 or latency["warmups_per_round"] < 0 \
            or latency["rounds"] <= 0:
        raise ValueError("latency_plan counts must be positive")
    if set(latency["timing_fields"]) != {"chunk_decision_ms", "queue_pop_ms",
                                         "cold_start_ms", "cuda_event_chunk_ms"}:
        raise ValueError("timing_fields must name the four registered measurements")
    if doc["quality_plan"]["episodes_total"] != \
            len(models) * len(conditions["ids"]) * conditions["shared_base_resets"]:
        raise ValueError("quality_plan.episodes_total must equal models x conditions x resets")
    budget = doc["budget"]
    if budget.get("cap_hours") is None or budget["cap_hours"] <= 0:
        raise ValueError("budget.cap_hours must be positive")
    if budget.get("prefix_licensed") is not False:
        raise ValueError("budget.prefix_licensed must be false until the user licenses the "
                         "charged prefix; this document never self-authorizes")
    if doc["seed_policy"].get("env_reset_base") is None or \
            doc["seed_policy"].get("inference_seed_rule") is None:
        raise ValueError("seed_policy must bind the env reset window and the inference "
                         "seed rule in separate fields")
    if sorted(doc["round_order"]) != sorted(f"round_{i + 1}"
                                            for i in range(latency["rounds"])):
        raise ValueError("round_order must enumerate every latency round before the prefix")
    return doc


def protocol_digest(doc):
    return digest(doc)


def load_protocol(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return validate_protocol(doc)


CONDITION_ORDER = ("home", "joint_x_m020", "joint_x_p020",
                   "joint_y_m020", "joint_y_p020")


def build_peval_v2(catalog, *, created_utc, env_reset_base=20261002,
                   shared_base_resets=25, cap_hours=3.0):
    """Deterministically construct the P-EVAL-V2 protocol document from a
    re-verified model catalog. Raises if the catalog is drifted or a
    first-round candidate is not comparable, so a frozen protocol can never
    rest on unverified asset identity. The returned document is validated
    before it is returned; the digest over it is the freeze identity."""
    status = catalog.get("status")
    if status not in (None, "REVERIFIED_OK"):
        raise ValueError(f"catalog status {status!r}: a frozen protocol cannot "
                         "rest on drifted or unverified assets")
    entries = {e["model_id"]: e for e in catalog["entries"]}
    models = []
    for model_id in catalog["first_round_candidates"]:
        entry = entries.get(model_id)
        if entry is None:
            raise ValueError(f"first-round candidate {model_id!r} missing from catalog")
        if not entry.get("comparable"):
            raise ValueError(f"{model_id} is not comparable; cannot freeze a protocol")
        contract = entry.get("contract") or {}
        model = {
            "model_id": model_id,
            "weights_path": entry["weights_path"],
            "policy_type": entry["policy_type"],
            "serving_variant": entry["serving_variant"],
            "weights_sha256": entry["weights_sha256"],
            "obs_history": contract.get("n_obs_steps"),
            "horizon": contract.get("chunk_size") or contract.get("horizon"),
            "executed_chunk_length": contract.get("n_action_steps"),
            "normalization_space": contract.get("normalization_mapping"),
            "training_noise_timesteps": contract.get("num_train_timesteps"),
            "sampler_note": (
                "ACT: one network forward per full chunk. Diffusion: DDPM with "
                "config num_inference_steps unset, i.e. defaulting to the "
                "training timestep count; the true NFE is measured only inside "
                "the licensed measurement prefix."),
        }
        if model["policy_type"] == "diffusion" and model["training_noise_timesteps"] is None:
            raise ValueError(f"{model_id}: diffusion without training_noise_timesteps")
        models.append(model)
    doc = {
        "schema": "deployment-measurement-protocol-v1",
        "protocol_id": "P-EVAL-V2",
        "protocol_version": 2,
        "created_utc": created_utc,
        "task": {
            "name": "pusht_so100_mujoco",
            "success_predicate": {"max_dxy_m": 0.015},
            "executor": "existing MuJoCo PushT stack, unchanged local success "
                        "definition; this protocol registers no new benchmark",
        },
        "conditions": {
            "ids": list(CONDITION_ORDER),
            "shared_base_resets": shared_base_resets,
            "reset_registration": "25 new registered collision-free base resets "
                                  "shared by every model and condition; "
                                  "materialized and frozen at launch, never "
                                  "reused from a selection round",
        },
        "models": models,
        "resets": {
            "count": shared_base_resets,
            "seed_window": f"env_reset_base {env_reset_base} .. {env_reset_base + shared_base_resets - 1}",
        },
        "latency_plan": {
            "batch_size": 1,
            "warmups_per_round": 20,
            "measurements_per_round": 100,
            "rounds": 3,
            "timing_fields": ["chunk_decision_ms", "queue_pop_ms",
                              "cold_start_ms", "cuda_event_chunk_ms"],
            "input_source": "fixed exposed development observation set pinned by "
                            "(episode, frame id); confirmation frames are never used",
            "honesty_rules": "every measurement triggers one real full-chunk "
                             "forward; queue pops are recorded separately and "
                             "never substitute for the chunk window; CUDA work "
                             "is synchronized on both sides of each timed window",
            "environment_probe": "temperature, power/clock state and competing "
                                 "load recorded per round; round order frozen "
                                 "before the prefix",
        },
        "quality_plan": {
            "episodes_total": len(models) * len(CONDITION_ORDER) * shared_base_resets,
            "attempts": "one attempt per reset per model; no retry-until-success",
            "metrics": ["per-condition success rate", "home and shifted macro "
                        "average with equal condition weights",
                        "paired win/loss on shared resets", "failure types"],
            "forbidden": "wall-clock episode time is never presented as "
                         "neural acceleration evidence",
        },
        "budget": {
            "cap_hours": cap_hours,
            "prefix_licensed": False,
            "note": "proposed expenditure cap for the first measurement round, "
                    "including the charged timing prefix; not a duration "
                    "prediction and not a license",
        },
        "screens": {
            "teacher_screen": {"home_min": 0.60, "shifted_macro_min": 0.40,
                               "min_condition_min": 0.20},
            "role": "research screening against compressing an incapable model; "
                    "not a product SLA and not a statistical certificate",
        },
        "round_order": [f"round_{i + 1}" for i in range(3)],
        "seed_policy": {
            "env_reset_base": env_reset_base,
            "inference_seed_rule": "inference_seed = 1000000 + reset_seed",
            "note": "environment reset seed and neural inference seed are "
                    "separate registered fields",
        },
        "source_closure": source_closure(),
        "notes": [
            "disclosed contract difference: observation history (ACT 1 frame vs "
            "Diffusion 2 frames) and normalization spaces (MEAN_STD vs MIN_MAX) "
            "differ between the candidates; this is off-the-shelf system "
            "selection, not an architecture ablation",
            "the true diffusion NFE is unmeasured until the licensed prefix",
            "closed-loop success in the simulator does not certify real-time "
            "operation at a 10 Hz control rate; the two are reported separately",
            "results from this round are development data for selection; any "
            "confirmation claim needs new material (plan G06)",
        ],
    }
    return validate_protocol(doc)
