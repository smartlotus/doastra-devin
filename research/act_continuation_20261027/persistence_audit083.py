"""GET-only local reconciliation for ACT004 raw persistence evidence.

This audit never calls a provider, never writes to an existing evidence root,
and never infers execution from names. It reconciles the immutable local
listing/readback artifacts and reports the exact fields still required for a
fresh ``recovery_readonly.py list/fetch`` pass.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LISTING = ROOT / "reports/act_continuation_20261027/provider_listing001"
READBACK = ROOT / "reports/act_continuation_20261027/provider_readback003"
PARENT = "1Ss9vx_ny_PLJc7ZaIiZV7fQJS0HwMaTr"
EXPECTED_CONTEXT = {
    "provider": {"kernel_id": 140980593, "version": 1,
                 "ref": "lotus30/act-mainline-prospective004-native"},
    "original_notebook_sha256": "6a331857196637c28a7872b89680d22378b9ec12a6e15aa1fd351b42e01490c4",
    "source_packet_sha256": "accdd7c11a31c60d8deb9faba18e3be002da1599cd7547e88f7ab5912fc2cb6f",
    "continuation_sha256": "f6b4f429baca308aabffc956ba3a62d6c618a76e342c6215c80ec3ce5ed82fa4",
    "potential_units_canonical_sha256": "b5098b38d6fe4c45078b3b0a8d612d2dcd7729fdcf1a581ff61ca973ad74581a",
    "parent": PARENT,
    "transport_sha256": "77961ab7581281f27f08dd2dbf61a9e7525c808a9e5dde5867a7f20b60eb59aa",
}

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def reconcile(output: Path) -> dict:
    listing_private = LISTING / "LISTING.private.json"
    listing = load(listing_private) if listing_private.is_file() else None
    readback_root = load(READBACK / "ROOT_INTENT.json") if (READBACK / "ROOT_INTENT.json").is_file() else None
    rows = listing.get("files", []) if isinstance(listing, dict) else []
    ids, metadata_errors, candidate_rows = set(), [], []
    for row in rows:
        if not isinstance(row, dict):
            metadata_errors.append("non_object_row"); continue
        fid = row.get("id")
        if fid in ids: metadata_errors.append("duplicate_stable_id:" + str(fid))
        if fid: ids.add(fid)
        name = row.get("name", "")
        generation, sep, checksum = name.rpartition("-") if isinstance(name, str) else ("", "", "")
        props = row.get("appProperties") or {}
        valid = (isinstance(fid, str) and sep and len(checksum) == 64
                 and props.get("sha256") == checksum
                 and props.get("doastra_line") == "mainline"
                 and PARENT in (row.get("parents") or []))
        if valid: candidate_rows.append(row)
        else: metadata_errors.append("metadata_mismatch:" + str(fid))
    local = []
    local_dirs = [p for p in READBACK.iterdir() if p.is_dir() and p.name.isdigit()] if READBACK.is_dir() else []
    for d in sorted(local_dirs, key=lambda p: int(p.name)):
        rb = d / "READBACK.json"; raw = d / "ORIGINAL.bin"
        item = {"slot": d.name, "readback_json": rb.is_file(), "original_bin": raw.is_file()}
        if rb.is_file():
            try:
                value = load(rb); obj = value.get("object", {})
                item.update({"file_id": obj.get("file_id"), "generation": obj.get("generation"),
                             "bytes_declared": obj.get("bytes"), "sha256_declared": obj.get("sha256"),
                             "context_match": value.get("context") == EXPECTED_CONTEXT})
            except (OSError, ValueError, TypeError):
                item["parse_error"] = True
        if raw.is_file(): item.update({"bytes_actual": raw.stat().st_size, "sha256_actual": sha(raw)})
        local.append(item)
    local_ids = {x.get("file_id") for x in local if x.get("file_id")}
    missing_local = sorted(ids - local_ids)
    orphan_local = sorted(local_ids - ids)
    intent_paths = list(ROOT.glob("reports/act_continuation_20261027/**/*INTENT*.json"))
    journal_paths = list(ROOT.glob("reports/act_continuation_20261027/**/*[Jj]ournal*"))
    archive_paths = list(ROOT.glob("reports/act_continuation_20261027/**/*[Aa]rchive*"))
    result = {
        "schema": "act-persistence-audit083.v1",
        "mode": "LOCAL_RAW_READBACK_RECONCILIATION_GET_ONLY",
        "provider_calls": 0, "scientific_acceptance": False,
        "listing": {"path": str(listing_private.relative_to(ROOT)),
                     "present": listing_private.is_file(), "rows": len(rows),
                     "sha256": sha(listing_private) if listing_private.is_file() else None,
                     "stable_ids_unique": len(ids) == len(rows), "candidate_rows": len(candidate_rows),
                     "metadata_errors": metadata_errors[:32]},
        "readback": {"root_intent_present": readback_root is not None,
                      "root_intent_context_match": (readback_root or {}).get("context") == EXPECTED_CONTEXT,
                      "slots": len(local), "local_ids": len(local_ids),
                      "missing_local_stable_ids": missing_local,
                      "orphan_local_stable_ids": orphan_local, "rows": local},
        "visible_local_artifacts": {"intent_files": len(intent_paths), "journal_named_paths": len(journal_paths),
                                    "archive_named_paths": len(archive_paths)},
        "missing_fields": [
            "fresh_short_access_file_for_a_new_recovery_readonly.py GET listing/metadata pass",
            "provider-side original journal/intent records tying stable IDs to ACT004 writes",
            "complete return archive/ledger for the unresolved ACT004 worker exposure",
            "deployment-bound attribution separating ACT004 objects from shared mainline generations",
        ],
        "interpretation": "Existing local bytes verify provider object identity only; absence is not zero execution and does not resolve ACT004 exposure.",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "PERSISTENCE_AUDIT.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--output", type=Path, required=True)
    result = reconcile(ap.parse_args().output.resolve()); print(json.dumps({"status": "WRITTEN", "slots": result["readback"]["slots"]}))

if __name__ == "__main__": main()