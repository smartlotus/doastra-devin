"""Publish the original CPU Save with its verified compact terminal encoding."""
import argparse
import json
from pathlib import Path

import entry


CONTRACT = "079ec3cf973a3c8ff439dbd2177e699decfd2e4e706a95ce5d379bf74e69dacb"
REF = "lotus30/doastra-ab-b-native-behavior-cpu-20261114-001"
KERNEL = 144913628


def compact_archive(relay, result, original, stage):
    """Validate the original manifest and bytes using its actual encoding."""
    require = relay.require
    run_id = f"ab-b-b02a-{CONTRACT[:12]}-s01"
    relay.terminal_status(result, run_id, CONTRACT, 1)
    require(result == original and result["status"] == "COMPLETE"
            and result["pending"] is result["failure"] is None
            and result["episodes"] == result["samples"] == []
            and result["original_cells"] == len(result["rows"]) == 24
            and result["gpu_enabled"] is False and result["model_forward_calls"] == 0
            and all(value == 0 for value in result["counts"].values()),
            "Original CPU compact scope or bytes differ")
    source = result["archive"]
    require(set(source) == {"name", "bytes", "sha256", "members"}
            and source["name"] == relay.worker.output_profile(run_id)[2]
            and 0 < source["bytes"] <= stage["archive_cap_bytes"], "Unexpected original CPU tar")
    manifest = []
    for item in source["members"]:
        require(set(item) == {"path", "bytes", "sha256"} and "/" not in item["path"],
                "Expected original flat CPU manifest")
        manifest.append(dict(name=item["path"], bytes=item["bytes"], sha256=item["sha256"]))
    archive = dict(name=f"doastra_ab_b_{run_id}_{source['sha256'][:16]}.tar",
                   bytes=source["bytes"], sha256=source["sha256"], files=manifest)
    relay.worker.validate_archive(archive, run_id)
    by_name = {item["name"]:item for item in manifest}
    terminal = {key:value for key,value in result.items() if key != "archive"}
    encoded = (json.dumps(terminal, separators=(",", ":"), allow_nan=False) + "\n").encode()
    require(by_name.get("TERMINAL.json") == dict(name="TERMINAL.json", **relay.proof(encoded)),
            "Original compact terminal digest differs")
    require(set(by_name) == {"TERMINAL.json", "SOURCE_MODEL_MAPS.json"} | {row["file"] for row in result["rows"]}
            and len(by_name) == 26, "Original 24 episode members must be present")
    return archive


def recover(operation):
    entry.launcher.HERE, entry.launcher.RUNTIME = entry.HERE, entry.RUNTIME
    entry.launcher.configure()
    spec = entry.launcher.load()
    folder = entry.RUNTIME / "shard_01"
    relay = entry.base.transport.relay_module(entry.ROOT)
    refusal_path = entry.RUNTIME / "PUBLICATION_REFUSAL_001.json"
    original_path = entry.RUNTIME / "ORIGINAL_COMPACT_READBACK.json"
    refusal = entry.base.read(refusal_path)
    original_body = original_path.read_bytes()
    original = json.loads(original_body)
    saved_ref, saved_id, notebook = entry.base.transport.saved_shard(spec, 1, folder)
    require = relay.require
    require(spec["contract_id"] == refusal["contract_id"] == CONTRACT
            and spec["cloud_ref"] == saved_ref == REF and saved_id == KERNEL
            and refusal["provider"]["kernel_id"] == KERNEL and refusal["provider"]["version"] == 1
            and refusal["provider_status"] == "COMPLETE" and refusal["provider"]["private"] is True
            and refusal["notebook"]["sha256"] == notebook
            and refusal["compact"] == relay.proof(original_body)
            and refusal["reported_provider_archive"] == original["archive"]
            and refusal["external_transfer_started"] is False,
            "Original CPU provider readback/refusal differs")
    compact_archive(relay, original, original, spec["shards"][0])
    binding = entry.base.transport.checked_relay(entry.ROOT, spec, entry.RUNTIME, allow_delivery_revision=True)
    revision_path = entry.RUNTIME / "COMPACT_TERMINAL_DELIVERY_REVISION_001.json"
    revision = dict(contract_id=CONTRACT, ref=REF, kernel_id=KERNEL, version=1,
        original_notebook_sha256=notebook, compact=entry.base.proof(original_path),
        refusal=entry.base.proof(refusal_path), binding=entry.base.proof(entry.RUNTIME/"PRIVATE_RELAY_BINDING.json"),
        validator=entry.base.proof(Path(__file__)), shared_sources=binding["shared_sources"],
        terminal_serialization="utf8 compact JSON with trailing LF", automatic_replay=False)
    intent_path = folder/"drive_relay/TRANSFER_ATTEMPT.json"
    with relay.writer(entry.RUNTIME/"control_shard_01"):
        if operation == "publish":
            require(not intent_path.exists(), "Reconcile the original upload intent")
            if revision_path.exists():
                require(entry.base.read(revision_path) == revision, "Original delivery revision differs")
            else:
                relay.write_json(revision_path, revision)
        else:
            require(entry.base.read(revision_path) == revision and intent_path.is_file(), "Missing exact revised delivery intent")
        baseline_validator = relay.result_archive
        def validate(result, run_id, contract_id=None, shard=None):
            if (run_id, contract_id, shard) != (f"ab-b-b02a-{CONTRACT[:12]}-s01", CONTRACT, 1):
                return baseline_validator(result, run_id, contract_id, shard)
            return compact_archive(relay, result, original, spec["shards"][0])
        baseline_bind = relay.bind_compute
        def bind(project, target, args):
            value = baseline_bind(project, target, args)
            compute, _, _, body, _ = value
            require(body == original_body and compute["source_sha256"] == refusal["provider"]["source_sha256"],
                    "Provider compact bytes or source changed since the refusal")
            return value
        relay.result_archive, relay.bind_compute = validate, bind
        try:
            if operation == "publish":
                return entry.base.transport.publish_shard(entry.ROOT, spec, 1, folder, True)
            return entry.base.transport.observe_shard(entry.ROOT, spec, 1, folder)
        finally:
            relay.result_archive, relay.bind_compute = baseline_validator, baseline_bind


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("publish", "observe"))
    try:
        print(json.dumps(recover(parser.parse_args().operation), indent=2))
    except Exception as error:
        # The underlying provider may include a signed URL in its exception.
        raise SystemExit(f"Exact CPU delivery stopped ({type(error).__name__}). Reconcile its original intent.") from None
