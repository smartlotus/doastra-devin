"""Independently audit the bounded original Colab qualification archive."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import PurePosixPath
import struct
import tarfile

import operate_native_prefix as operator


def members(drive, expected, cap):
    url = f"{operator.relay.DRIVE}/{expected['file_id']}"
    with drive.request("GET", url, params={"alt": "media"}, stream=True) as response:
        body = response.raw.read(cap + 1, decode_content=True)
    assert 0 < len(body) == expected["bytes"] <= cap and sha256(body).hexdigest() == expected["sha256"]
    files = {}
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:") as tar:
        for item in tar:
            name = PurePosixPath(item.name)
            assert item.isfile() and not name.is_absolute() and ".." not in name.parts
            assert item.name not in files and item.size <= cap
            with tar.extractfile(item) as member:
                files[item.name] = member.read(item.size + 1)
            assert len(files[item.name]) == item.size
    return files


def main():
    scope = operator.read(operator.SCOPE)
    config = scope["worker_config"]
    accepted = operator.read(operator.RUN / "ARCHIVE_ACCEPTANCE.json")
    after = operator.read(operator.RUN / "CONTROLLER_FINAL.json")
    assert after["release"]["status"] == "RELEASE_CONFIRMED"
    archive = accepted["archive"]
    assert archive["file_id"] == config["storage"]["id"] and accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS"
    packet_body = operator.PACKET.read_bytes()
    assert sha256(packet_body).hexdigest() == config["packet_sha256"]
    packet = json.loads(packet_body)
    spec = packet["runtime"]
    drive = operator.relay.drive_session(operator.ROOT)
    raw = members(drive, archive, config["output_cap_bytes"])
    terminal = json.loads(raw["TERMINAL.json"])
    assert terminal == accepted["terminal"] and terminal["contract_id"] == config["contract_id"]
    assert not terminal["optimizer_updates"] and not terminal["teacher_queries"]
    audits = []
    for case in spec["cases"]:
        identity = case["id"]
        target = f"output/{identity}_OPPOSITE_DELTA_TRACE.jsonl"
        if target not in raw:
            audits.append(dict(case=identity, status="TRACE_NOT_PRESENT"))
            continue
        rows = [json.loads(line) for line in raw[target].splitlines()]
        if not rows:
            audits.append(dict(case=identity, status="TRACE_EMPTY"))
            continue
        steps = [row for row in rows if row["kind"] == "control"]
        assert 0 <= len(steps) <= 6
        cut = rows[0]
        original = packet["original_cuts"][identity]
        prefix = packet["cpu_prefixes"][identity]
        match = bool(rows and cut["kind"] == "cut" and cut["step"] == case["cut_control"]
                     and all(cut[key] == value for key, value in original.items()))
        query = False
        if len(rows) > 1 and rows[1]["kind"] == "query":
            action_block = rows[1]["raw"]
            if len(action_block) == 6 and all(len(lane) == 2 for lane in action_block):
                packed = b"".join(struct.pack("<ff", *lane) for lane in action_block)
                query = sha256(packed).hexdigest() == rows[1]["raw_sha256"] == case["opposite_delta_sha256"]
        exact = [step["step"] for step, expected in zip(steps, prefix[:len(steps)], strict=True)
                 if step["step"] == expected["step"] and step["action"] == expected["action"]
                 and step["observation_sha256"] == expected["observation_sha256"]
                 and step["integration_sha256"] == expected["integration_sha256"]
                 and step["success"] == expected["success"] and step["truncated"] == expected["truncated"]
                 and abs(step["dxy_m"] - expected["dxy_m"]) <= 1e-12
                 and abs(step["yaw_deg"] - expected["yaw_deg"]) <= 1e-10]
        audits.append(dict(case=identity, shape_matches=match, reflected_query_matches=query,
                           recorded_controls=len(steps), exact_control_steps=exact))
    complete = terminal["status"] == "COLAB_NATIVE_PREFIXES_EXACT"
    if complete:
        ledger = json.loads(raw["output/LEDGER.json"])
        assert ledger["contract_id"] == spec["contract_id"] and ledger["pending"] is None
        assert terminal["counts"] == ledger["counts"] == spec["limits"]
        assert all(row["shape_matches"] and row["reflected_query_matches"]
                   and len(row["exact_control_steps"]) == row["recorded_controls"] == 6 for row in audits)
    result = dict(status="COLAB_PREFIX_EVIDENCE_AUDITED" if complete else "COLAB_PREFIX_FAILURE_ARCHIVE_AUDITED",
                  archive=archive, terminal=terminal, release=after["release"], cases=audits)
    operator.record(operator.RUN / "INDEPENDENT_AUDIT.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, choices=(1, 2, 3, 4, 5), default=1)
    operator.select_attempt(parser.parse_args().attempt)
    main()
