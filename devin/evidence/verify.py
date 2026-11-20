"""Verify portable evidence, without a provider connection or scientific execution."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GROUPS = ("a", "b", "act", "papers", "recovery", "s1", "shared")


def read_json(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def path_in_checkout(relative):
    path = Path(relative)
    require(not path.is_absolute() and ".." not in path.parts, "Invalid relative evidence path")
    resolved = (ROOT / path).resolve()
    require(resolved.is_relative_to(ROOT), "Evidence path escapes the checkout")
    return resolved


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_hashes(inventory, group):
    checked = Counter()
    byte_counts = Counter()
    seen = set()
    for entry in inventory["files"]:
        name = entry["path"]
        require(name not in seen, f"Repeated evidence path: {name}")
        seen.add(name)
        if group and entry["group"] != group:
            continue
        path = path_in_checkout(name)
        require(not path.is_symlink() and path.is_file(), f"Missing evidence: {name}")
        require(path.stat().st_size == entry["bytes"] and file_hash(path) == entry["sha256"],
                f"Byte identity mismatch: {name}")
        checked[entry["group"]] += 1
        byte_counts[entry["group"]] += entry["bytes"]
    expected = inventory["group_bytes"] if group is None else {group: inventory["group_bytes"][group]}
    require(byte_counts == expected, "Evidence byte counts differ from inventory")
    return dict(checked_files=dict(checked), checked_bytes=dict(byte_counts))


def act():
    folder = ROOT / "reports/three_lines_completion_20261104/act/final_results"
    summary = read_json(folder / "ACT_SUMMARY.json")
    with (folder / "ACT_RESULTS.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len({row["id"] for row in rows}) == summary["original_denominator"] == 384,
            "ACT denominator or original IDs changed")
    unknown = [row["id"] for row in rows if row["outcome"] == "UNKNOWN_OPEN_NO_REPLAY"]
    require(unknown == summary["unknown_no_replay"], "ACT UNKNOWN identity or order changed")
    require(Counter(row["outcome"] for row in rows) ==
            {"UNKNOWN_OPEN_NO_REPLAY": 2, "SUCCESS": 151, "FAILURE": 231}, "ACT outcomes differ")
    require(sum(row["trajectory_available"] == "True" for row in rows) == 375, "ACT trace coverage differs")
    require(summary["partition"] == {"accepted": 382, "known_unexecuted": 0, "unknown_no_replay": 2}
            and summary["confirmatory_statistics_allowed"] is False, "ACT closure scope differs")
    totals = {field: sum(int(row[field]) for row in rows if row[field])
              for field in ("controls", "neural_queries", "physics_steps")}
    require(totals == {k: v["recorded_total"] for k, v in summary["exact_recorded_costs"].items()},
            "ACT costs differ from final ledger")
    return {"accepted": 382, "successes": 151, "original_unknowns": unknown, "recorded_costs": totals}


def a_line():
    base = ROOT / "reports/ab_a_next"
    close = read_json(base / "negative_result/CLOSURE.json")
    for name in ("original_final_receipt", "diagnostic_result", "diagnostic_verification", "manuscript", "reproduction"):
        entry = close[name]
        p = path_in_checkout(entry["path"])
        require(p.stat().st_size == entry["bytes"] and file_hash(p) == entry["sha256"],
                f"A closeout points to changed evidence: {name}")
    original = read_json(base / "scoped_analysis_cpu_001/EVIDENCE_INDEX.json")
    diagnostic = read_json(base / "commitment_diagnostic_cpu_001/ACCEPTANCE.json")["receipt"]
    archive_bytes = sum(item["drive"]["bytes"] for item in original["originals"] + [original["aggregate"]])
    archive_bytes += diagnostic["uploaded"]["bytes"]
    require(archive_bytes == close["cumulative_verified_archive_bytes"], "A accepted storage total differs")
    require(close["pending_provider_work"] is False and close["automatic_replay"] is False,
            "A closeout state differs")
    return {"original_shards": len(original["originals"]), "archive_bytes_recorded": archive_bytes,
            "pending_provider_work_at_close": False}


def b_line():
    base = HERE / "b_runtime"
    capture = read_json(base / "CAPTURE.json")
    require(capture["automatic_replay"] is False, "B capture changed replay restriction")
    audited = 0
    for attempt in capture["attempts"]:
        audit_path = attempt.get("independent_audit")
        if audit_path is None:
            continue
        audit = read_json(path_in_checkout(audit_path))
        archive = read_json(path_in_checkout(attempt["archive_acceptance"]))
        readback = archive.get("provider_readback") or archive.get("archive_acceptance_readback")
        require(audit["archive"] == archive["archive"] and audit["release"]["status"] == "RELEASE_CONFIRMED"
                and readback == "FULL_BYTE_SHA256_PASS", "B acceptance does not match audit")
        require(audit["unknown_original_g03_g04"] == 50 and audit["counts"]["resets"] == 8,
                "B scope or technical completeness differs")
        audited += 1
    return {"recorded_owner": capture["owner"], "observed_utc": capture["observed_utc"],
            "audited_roots_at_capture": audited, "status_scope": "historical snapshot"}


def s1():
    folder = ROOT / "papers/20260922_nature_structure"
    audit = read_json(folder / "evidence/source_audit.json")
    for raw, expected in audit["input_hashes"].items():
        path = path_in_checkout(PureWindowsPath(raw).as_posix())
        require(file_hash(path) == expected, f"S1 source-audit input differs: {raw}")
    manuscript = (folder / "manuscript_en.md").read_text(encoding="utf-8")
    template = (folder / "manuscript.template.md").read_text(encoding="utf-8")
    for key, value in read_json(folder / "evidence/quoted_values.json").items():
        template = template.replace("{{" + key + "}}", value)
    require(manuscript == template, "S1 quoted evidence does not reconstruct manuscript")
    return {"hashed_manuscript_inputs": len(audit["input_hashes"]), "historical_episode_records": 25500,
            "raw_episode_verification_executed": False}


def recovery():
    folder = ROOT / "papers/20261031_component_attainment_rss2027"
    summary = read_json(folder / "revision_20261118/raw_audit.json")
    originals = [entry for entry in read_json(HERE / "EXTERNAL_INPUTS.json")["files"]
                 if entry["group"] == "recovery"]
    by_path = {entry["path"]: entry for entry in originals}
    with (folder / "numerical/temporal_events.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["study"] in ("F3", "Step4")]
    require(len(rows) == summary["trajectories"] == summary["receipts"] == 480,
            "Component-attainment paired input count differs")
    require(len(originals) == len(by_path) == len(rows)
            and set(by_path) == {row["trajectory"] for row in rows},
            "Component-attainment original input paths differ")
    require(len({(row["study"], row["root"]) for row in rows}) == summary["physical_roots"] == 80,
            "Component-attainment root count differs")
    source_digest = hashlib.sha256()
    for row in rows:
        name = row["receipt"]
        data = path_in_checkout(name).read_bytes()
        digest = json.loads(data)["arrays_sha256"]
        require(by_path[row["trajectory"]]["sha256"] == digest, f"Original NPZ digest differs: {name}")
        source_digest.update((name + hashlib.sha256(data).hexdigest() + digest).encode())
    require(source_digest.hexdigest() == summary["source_digest"] and not summary["discrepancies"],
            "Original paired receipt and declared trajectory digest chain differs")
    with (ROOT / "plans/20261118_recovery_execution/OPENED_CASES_002.csv").open(encoding="utf-8", newline="") as stream:
        opened = list(csv.DictReader(stream))
    require(len(opened) == 9, "Nine same-state suffix records required")
    drive_receipt = "devin/evidence/RECOVERY_OVERLAY_DRIVE_ACCEPTANCE.json"
    acceptance = read_json(path_in_checkout(drive_receipt))
    overlay = read_json(HERE / "RECOVERY_OVERLAY_RECEIPT.json")
    uploaded = acceptance["uploaded"]
    indexed = [item for item in read_json(HERE / "DRIVE_INDEX.json")["files"] if item["group"] == "recovery"]
    require(acceptance["status"] == uploaded["provider_readback"] == "FULL_BYTE_SHA256_PASS"
            and acceptance["source_overlay"] == overlay
            and uploaded["shared"] is False and acceptance["automatic_replay"] is False
            and uploaded["bytes"] == acceptance["provider_full_readback_bytes"] == overlay["bytes"]
            and uploaded["sha256"] == overlay["sha256"], "Private recovery archive acceptance differs")
    require(overlay["members"] == len(originals)
            and overlay["original_bytes"] == sum(entry["bytes"] for entry in originals),
            "Recovery archive input totals differ")
    require(len(indexed) == 1 and indexed[0]["receipt"] == drive_receipt
            and all(indexed[0][field] == uploaded[field]
                    for field in ("file_id", "parent_id", "name", "bytes", "sha256", "provider_readback", "shared")),
            "Private recovery archive index differs")
    return {"paired_receipts_verified": len(rows), "opened_suffix_records": len(opened),
            "private_archive_file_id": uploaded["file_id"],
            "archived_original_npz_count": overlay["members"],
            "raw_npz_decoding_executed": False}


CONTENT_CHECKS = {"act": act, "a": a_line, "b": b_line, "s1": s1, "recovery": recovery}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS)
    args = parser.parse_args()
    inventory = read_json(HERE / "INVENTORY.json")
    require(inventory["schema"] == "doastra-devin-evidence-v1", "Evidence inventory schema differs")
    result = verify_hashes(inventory, args.group)
    result["content_checks"] = {name: verify() for name, verify in CONTENT_CHECKS.items()
                                if args.group is None or args.group == name}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

