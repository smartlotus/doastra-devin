"""Bind the full three-root Colab packet after exact native prefix admission."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import build_native_prefix as prefix


RUN_ID = "near_goal_colab_reflected_formal_001"
ACTIVE_SECONDS = 1200
LEASE_SECONDS = 2400
CLOSEOUT_SECONDS = 240


def formal_packet(audit, prefix_packet, original_specs, programs):
    spec = prefix_packet["runtime"]
    if (audit["status"] != "COLAB_PREFIX_EVIDENCE_AUDITED"
            or audit["terminal"]["contract_id"] != spec["contract_id"]
            or audit["terminal"]["counts"] != spec["limits"]
            or audit["release"]["status"] != "RELEASE_CONFIRMED"):
        raise ValueError("Exact Colab qualification and release are required")
    first, second = original_specs
    originals = [first["contract_id"], second["contract_id"]]
    cases = first["cases"] + second["cases"]
    if prefix_packet["originals"] != originals or spec["cases"] != cases:
        raise ValueError("Original ordered scientific roster differs")
    for case, row in zip(cases, audit["cases"], strict=True):
        cut = case["cut_control"]
        if (row["case"] != case["id"] or not row["shape_matches"] or not row["reflected_query_matches"]
                or row["exact_control_steps"] != list(range(cut+1, cut+7))):
            raise ValueError("At least one exact six-control prefix is missing")
    limits = Counter(first["limits"])
    limits.update(second["limits"])
    if dict(limits) != prefix.split.split_limits(cases):
        raise ValueError("Original scientific operation caps differ")
    sources = prefix_packet["programs"] | {prefix.split.WORKER: programs[prefix.split.WORKER]}
    for name, value in sources.items():
        if programs[name] != value:
            raise ValueError("Unexpected formal worker source change")
        compile(value, name, "exec")
    endpoint_indexes = sorted(set(first["shards"][0]["endpoint_indexes"] + second["shards"][0]["endpoint_indexes"]))
    timing = first["timing_projection"]
    inference_seconds = limits["controls"] * timing["seconds_per_control"] * timing["multiplier"]
    verified_prefix_seconds = audit["terminal"]["elapsed_seconds"]
    if inference_seconds >= ACTIVE_SECONDS or verified_prefix_seconds + ACTIVE_SECONDS >= LEASE_SECONDS - CLOSEOUT_SECONDS:
        raise ValueError("The measured work and closeout no longer fit in one Colab lease")
    runtime = dict(spec, schema="ab-b-colab-reflected-formal-v1", cases=cases, limits=dict(limits),
                   cloud_ref=f"colab:{RUN_ID}",
                   shards=[dict(first["shards"][0], cloud_ref=f"colab:{RUN_ID}", limits=dict(limits),
                                endpoint_indexes=endpoint_indexes, active_seconds=ACTIVE_SECONDS,
                                lease_seconds=LEASE_SECONDS)],
                   decision_rule=dict(first["decision_rule"], current_batch_required_cases=len(cases),
                                      interpretation="All three Colab traces and exact prefixes must be audited"),
                   timing_projection=dict(max_controls=limits["controls"], seconds_per_control=timing["seconds_per_control"],
                                          multiplier=timing["multiplier"], projected_continuation_seconds=inference_seconds,
                                          observed_prefix_worker_seconds=verified_prefix_seconds),
                   programs_sha256={name: sha256(value.encode()).hexdigest() for name, value in sources.items()})
    for key in ("contract_id", "latest_compute_start_utc", "split_batch"):
        runtime.pop(key, None)
    packet = dict(prefix_packet, status="FORMAL_THREE_CASE_COLAB_PACKET",
                  runtime=runtime, programs=sources, native_prefix_archive=audit["archive"])
    runtime["contract_id"] = sha256(json.dumps(packet, sort_keys=True, separators=(",", ":"),
                                               allow_nan=False).encode()).hexdigest()
    return packet


def build(attempt):
    run = prefix.split.WORK.with_name(f"near_goal_colab_native_prefix_{attempt:03d}")
    audit = prefix.split.base.read(run / "INDEPENDENT_AUDIT.json")
    packet = prefix.split.base.read(run / "NATIVE_PREFIX_PACKET_002.json")
    result = formal_packet(audit, packet, [prefix.split.load(i) for i in (1, 2)], prefix.split.programs())
    print(json.dumps(dict(status=result["status"], contract=result["runtime"]["contract_id"],
                          limits=result["runtime"]["limits"], provider_calls=0)))
    return result
