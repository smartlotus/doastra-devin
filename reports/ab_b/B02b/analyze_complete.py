"""Audit the fixed 120-cell matrix while retaining each actual source contract.

The last visual endpoint has a shorter lease in a separate frozen successor.
Its shard01/02 compatibility copies are deliberately never opened here.
"""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess

import analyze_formal as audit


def read(path):
    return json.loads(path.read_bytes())


def verify_successor(previous, successor, previous_body):
    identity = {key: value for key, value in successor.items() if key != "contract_id"}
    audit.require(sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                  == successor["contract_id"], "successor contract digest differs")
    audit.require(successor["successor_of"] == dict(contract_id=previous["contract_id"],
                                                    contract=audit.proof(previous_body)),
                  "successor does not bind the original frozen contract")
    metadata_changes = {"contract_id", "cloud_ref", "purpose", "source_commit", "compiled_utc",
                        "shards", "remaining_timing", "successor_of"}
    audit.require({k: v for k, v in previous.items() if k not in metadata_changes}
                  == {k: v for k, v in successor.items() if k not in metadata_changes},
                  "scientific source, input, matrix, authorization or budget changed")
    audit.require(successor["shards"][:2] == previous["shards"][:2]
                  and len(successor["shards"]) == len(previous["shards"]) == 3,
                  "successor predecessor slots changed")
    old, new = previous["shards"][2], successor["shards"][2]
    permitted = {"active_seconds", "lease_seconds", "cloud_ref"}
    audit.require({k: v for k, v in old.items() if k not in permitted}
                  == {k: v for k, v in new.items() if k not in permitted}
                  and new["id"] == 3 and new["endpoint_ids"] == ["fte256_v-s2"]
                  and new["cloud_ref"] == successor["cloud_ref"]
                  and 0 < new["active_seconds"] < new["lease_seconds"] <= old["lease_seconds"]
                  and new["active_seconds"] <= old["active_seconds"],
                  "final endpoint changed beyond a reduced runtime lease")


def verify_embedded_sources(folder, spec):
    notebook = read(folder / "notebook.ipynb")
    tree = ast.parse("\n".join("".join(cell["source"]) for cell in notebook["cells"]
                               if cell["cell_type"] == "code"))
    matches = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        try:
            value = ast.literal_eval(node)
        except (ValueError, TypeError):
            continue
        if (isinstance(value, dict) and set(value) == set(spec["sources_sha256"])
                and all(isinstance(source, str) for source in value.values())
                and {name: sha256(source.encode()).hexdigest() for name, source in value.items()}
                == spec["sources_sha256"]):
            matches.append(value)
    audit.require(len(matches) == 1 and all(isinstance(value, str) for value in matches[0].values()),
                  "embedded scientific source inventory is ambiguous")
    pins = {name: sha256(value.encode()).hexdigest() for name, value in matches[0].items()}
    audit.require(pins == spec["sources_sha256"], "embedded scientific source bytes differ")
    return pins


def final_stage(runtime, spec, manifest, qualified, remote_dir):
    stage = spec["shards"][2]
    folder = runtime / "shard_03"
    acceptance = read(folder / "ARCHIVE_ACCEPTANCE.json")
    receipt_body = (folder / "drive_relay/TRANSFER_RECEIPT.json").read_bytes()
    receipt = json.loads(receipt_body)
    body = (folder / "drive_relay/AB_B_B02A_RESULT.json").read_bytes()
    compact = json.loads(body)
    upload, compute, archive = acceptance["uploaded"], acceptance["compute"], compact["archive"]
    audit.require(acceptance["status"] == "B02A_SHARD_ARCHIVED"
                  and acceptance["contract_id"] == compact["contract_id"] == spec["contract_id"]
                  and acceptance["shard"] == compact["shard"] == 3
                  and acceptance["provider_readback"] == "FULL_BYTE_SHA256_PASS"
                  and audit.pinned(receipt_body, acceptance["publication"])
                  and receipt["compute"] == compute and receipt["uploaded"] == upload
                  and receipt["status"] == upload["provider_readback"] == "FULL_BYTE_SHA256_PASS"
                  and audit.pinned(body, acceptance["compact_result"])
                  and all(upload[key] == archive[key] for key in ("bytes", "sha256"))
                  and PurePosixPath(upload["name"]).name == upload["name"] and "\\" not in upload["name"],
                  "final accepted archive identity differs")
    audit.require(compute["ref"] == stage["cloud_ref"] and compute["kernel_id"] == 144586947
                  and compute["version"] == 1 and compute["provider_status"] == "COMPLETE"
                  and compute["run_id"] == f"ab-b-b02a-{spec['contract_id'][:12]}-s03"
                  and compute["automatic_replay"] is False, "final exact Save identity differs")
    audit.verify_notebook_binding(folder, compute, spec, stage, None)
    pins = verify_embedded_sources(folder, spec)
    with subprocess.Popen(["rclone", "cat", "--contimeout", "15s", "--timeout", "60s", "--retries", "1",
                           f"{remote_dir.rstrip('/')}/{upload['name']}"],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        try:
            members = audit.archive_members(process.stdout, archive, stage["archive_cap_bytes"])
            audit.require(process.wait() == 0, "final Drive byte stream failed")
        finally:
            if process.poll() is None:
                process.kill()
    result = audit.audit_shard(spec, stage, compact, members, audit.manifest_indices(manifest))
    result["feature_extraction"] = audit.check_extraction(json.loads(members["FEATURE_EXTRACTION.json"]),
                                                           qualified["feature_extraction"])
    result.update(source_contract_id=spec["contract_id"], drive_file_id=upload["file_id"],
                  compute=compute, embedded_sources_sha256=pins)
    return result


def run(previous_runtime, visual_runtime, manifest_path, remote_dir):
    previous_body = (previous_runtime / "CONTRACT_FROZEN.json").read_bytes()
    previous = json.loads(previous_body)
    successor = read(visual_runtime / "CONTRACT_FROZEN.json")
    verify_successor(previous, successor, previous_body)
    for stage in previous["shards"][:2]:
        verify_embedded_sources(previous_runtime / f"shard_{stage['id']:02d}", previous)
    verify_embedded_sources(visual_runtime / "shard_03", successor)
    prefix = audit.run(previous_runtime, manifest_path, remote_dir)
    audit.require(prefix["missing_unaccepted_shards"] == [3]
                  and sum(len(row["evaluations"]) for row in prefix["matrix_shards"]) == 100,
                  "original contract must supply exactly the preceding 100 cells")
    qualification = read(previous_runtime.parent / "bottleneck_qualification_003/shard_01"
                         / "drive_relay/AB_B_B02A_RESULT.json")
    last = final_stage(visual_runtime, successor, read(manifest_path), qualification, remote_dir)
    matrix = prefix["matrix_shards"] + [last]
    counts = dict(sum((Counter(row["counts"]) for row in matrix), Counter()))
    first_spec = read(previous_runtime.parent / "bottleneck_formal_002/CONTRACT_FROZEN.json")
    stages = [first_spec["shards"][0], *previous["shards"][:2], successor["shards"][2]]
    audit.require(all(0 < row["elapsed_seconds"] <= stage["active_seconds"]
                      for row, stage in zip(matrix, stages)), "a compute stage exceeded its active cap")
    analysis = audit.analyze_pairs(previous, matrix)
    audit.require(len(matrix) == 4 and analysis["complete_outcomes"]
                  and sum(len(row["evaluations"]) for row in matrix) == 120
                  and sum(len(row["endpoints"]) for row in matrix) == 6
                  and counts["optimizer_updates"] == 6000 and counts["resets"] == 120,
                  "fixed six-endpoint, 120-cell matrix is incomplete")
    timing = dict(prefix["timing"])
    timing.pop("current_contract_formal_active_seconds")
    for key in ("formal_observed_active_seconds", "observed_stage_actual_seconds",
                "observed_stage_conservative_upper_seconds"):
        timing[key] += last["elapsed_seconds"]
    timing["observed_stage_remaining_under_upper_seconds"] -= last["elapsed_seconds"]
    timing.update(all_formal_shards_accounted=True, final_visual_active_seconds=last["elapsed_seconds"])
    audit.require(timing["observed_stage_conservative_upper_seconds"] <= timing["stage_cap_seconds"],
                  "independent eight-hour stage exceeded")
    return dict(schema="ab-b-complete-cross-contract-audit-v1", observed_utc=datetime.now(timezone.utc).isoformat(),
                original_remaining_contract_id=previous["contract_id"], final_visual_contract_id=successor["contract_id"],
                contract_proofs=dict(previous=audit.proof(previous_body),
                                     visual=audit.proof((visual_runtime / "CONTRACT_FROZEN.json").read_bytes())),
                excluded_local_compatibility_copies=[str(visual_runtime / f"shard_{i:02d}") for i in (1, 2)],
                matrix_shards=matrix, cumulative_attempts=counts, timing=timing, analysis=analysis,
                presentations_total=sum(e["training"]["presentations"] for row in matrix for e in row["endpoints"]),
                provenance_note="Every row retains its actual source contract. The successor supplies only shard03.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_runtime", type=Path)
    parser.add_argument("visual_runtime", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--remote-dir", default="gdrive:doastra-ab-b-20261110")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = run(args.previous_runtime, args.visual_runtime, args.manifest, args.remote_dir)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
