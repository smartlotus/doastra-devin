"""Additional native truncation check; preserve the original frozen analyzer."""
import json
import os
from pathlib import Path
from hashlib import sha256

import analyze


def audit():
    entry = analyze.entry
    spec, _ = entry.loaded()
    runtime = entry.RUNTIME
    original = entry.base.read(runtime / "CORRECTION_AUDIT.json")
    accepted = entry.base.read(runtime / "shard_01/ARCHIVE_ACCEPTANCE.json")
    compact = entry.base.read(runtime / "shard_01/drive_relay/AB_B_B02A_RESULT.json")
    require = analyze.require
    require(original["status"] == "CORRECTION_ARCHIVE_AUDITED"
            and original["contract_id"] == accepted["contract_id"] == compact["contract_id"] == spec["contract_id"]
            and original["rows"] == compact["correction_rows"]
            and accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS", "Original completed archive audit required")
    members = analyze.archives.stream_archive(compact["archive"], accepted["uploaded"],
                                               "gdrive:doastra-ab-b-20261110", 16 * 1024**2)
    controls = queries = 0
    rows = []
    for row in original["rows"]:
        events = [json.loads(line) for line in members[row["trace_path"]].splitlines()]
        stopped = False
        suffix_last = None
        for event in events:
            if event["kind"] == "control":
                analyze.valid_control(event)
                require(type(event["step"]) is int and 1 <= event["step"] <= 1000
                        and type(event["truncated"]) is bool
                        and (not event["truncated"] or event["step"] == 1000), "Invalid truncation clock or type")
                controls += 1
            if event["kind"] == "query":
                queries += 1
            if event.get("phase") == "fte_suffix" and event["kind"] in ("query", "control", "envelope_refusal"):
                require(not stopped, "Suffix continued after native terminal or refusal")
                if event["kind"] == "control":
                    suffix_last = event
                    stopped = event["success"] or event["truncated"]
                elif event["kind"] == "envelope_refusal":
                    stopped = True
        last = suffix_last or row["terminal"]["last_control"]
        require(row["status"] != "TIMEOUT" or (last["step"] == 1000 and last["truncated"]),
                "Timeout lacks its original native truncation")
        rows.append(dict(root_id=row["root_id"], status=row["status"], last_control=last["step"],
                         truncated=last["truncated"], trace_sha256=row["trace_sha256"]))
    require(controls == compact["counts"]["controls"] and queries == compact["counts"]["fte_queries"],
            "Actual trace counts differ from committed ledger")
    return dict(status="STRICT_TERMINAL_SEMANTICS_PASS", contract_id=spec["contract_id"],
                original_audit=entry.base.proof(runtime / "CORRECTION_AUDIT.json"),
                archive_sha256=accepted["uploaded"]["sha256"], controls=controls, fte_queries=queries,
                rows=rows, checker_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == "__main__":
    for name in ("HTTPS_PROXY", "HTTP_PROXY"):
        os.environ.setdefault(name, "http://127.0.0.1:1089")
    result = audit()
    output = analyze.entry.RUNTIME / "TERMINAL_SEMANTICS_AUDIT_001.json"
    with output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k:result[k] for k in ("status", "controls", "fte_queries")}))
