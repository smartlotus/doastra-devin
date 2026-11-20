"""Freeze the two-head history equivalence and timing qualification on opened cuts."""
from hashlib import sha256
import json

import operate_native_prefix as operator


RUN_ID = "near_goal_colab_causal_prefix_001"
PACKET_STATUS = "COLAB_CAUSAL_PREFIX_PACKET"
ACTIVE_SECONDS = 480
LEASE_SECONDS = 1800
CLOSEOUT_SECONDS = 240


def build():
    prior = operator.RUNTIME / "near_goal_colab_reflected_formal_001"
    packet = operator.read(prior / "FORMAL_PACKET_001.json")
    audit = operator.read(prior / "INDEPENDENT_AUDIT.json")
    roots = operator.read(operator.RUNTIME / "near_goal_prospective_root_seal_001/INDEPENDENT_AUDIT.json")
    assert audit["status"] == "ALL_THREE_REFLECTED_CASES_AUDITED" and audit["opposite_successes"] == 1
    assert audit["release"]["status"] == "RELEASE_CONFIRMED"
    assert roots["status"] == "PROSPECTIVE_RESET_SEAL_VERIFIED_ADMISSION_PENDING"
    spec = packet["runtime"]
    assert audit["contract_id"] == spec["contract_id"] and len(spec["cases"]) == 3
    worker = operator.HERE.parent / "prospective/causal_prefix_worker.py"
    programs = dict(packet["programs"])
    programs["near_goal_intervention.py"] = worker.read_text(encoding="utf-8")
    for name, value in programs.items():
        compile(value, name, "exec")
    endpoints = sorted({case["failing_endpoint"] for case in spec["cases"]} |
                       {case["sibling_endpoint"] for case in spec["cases"]})
    assert [spec["endpoints"][index] for index in endpoints] == roots["model_checkpoints"]
    controls = sum(case["cut_control"] for case in spec["cases"])
    limits = dict(controls=controls, physics_steps=50*controls, teacher_queries=0, teacher_nfe=0,
                  fte_queries=14, resets=3, optimizer_updates=0, restores=3, native_policy_queries=12)
    assert controls == 414
    ref = f"colab:{RUN_ID}"
    shard = dict(spec["shards"][0], cloud_ref=ref, limits=limits, endpoint_indexes=endpoints,
                 active_seconds=ACTIVE_SECONDS, lease_seconds=LEASE_SECONDS)
    runtime = dict(spec, schema="ab-b-colab-opened-causal-prefix-v1", cloud_ref=ref,
                   limits=limits, shards=[shard], original_cuts=packet["original_cuts"],
                   question="Independently reconstructed raw histories produce identical registered recovery actions",
                   decision_rule=dict(max_proposal_and_delivery_error_m=1e-7, outcomes_opened=0),
                   programs_sha256={name: sha256(value.encode()).hexdigest() for name, value in programs.items()})
    runtime.pop("contract_id")
    result = dict(status=PACKET_STATUS, runtime=runtime, setup=packet["setup"], programs=programs,
                  formal_audit=operator.relay.proof((prior / "INDEPENDENT_AUDIT.json").read_bytes()),
                  prospective_inputs_opened=False)
    runtime["contract_id"] = sha256(json.dumps(result, sort_keys=True, separators=(",", ":"),
                                               allow_nan=False).encode()).hexdigest()
    return result
