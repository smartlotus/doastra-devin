"""Materialize immutable per-unit preparation records from the 44-unit manifest."""
from pathlib import Path

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, digest, read, sha

SCHEMA = "b1.prospective44-unit-record.v1"


def _record(value):
    result = dict(value)
    result["record_sha256"] = digest(result)
    return result


def generate_records(manifest_path, destination):
    """Write one immutable JSON record per manifest unit; never overwrite."""
    manifest_path, destination = Path(manifest_path), Path(destination)
    manifest = read(manifest_path)
    if destination.exists():
        raise FileExistsError("Existing unit records require reconciliation")
    destination.mkdir(parents=True)
    manifest_hash = sha(manifest_path)
    for descriptor in manifest["units"]:
        index = descriptor["index"]
        record = _record(dict(
            schema=SCHEMA,
            status="PROSPECTIVE_UNIT_DESCRIPTOR_NOT_PROVIDER_ADMITTED",
            manifest_sha256=manifest_hash,
            index=index,
            descriptor=descriptor,
            provider_submission_allowed=False,
            formal_result=False,
        ))
        atomic(destination / f"UNIT_{index:03d}.json", record)
    return destination


def validate_records(manifest_path, records_path):
    """Validate record count, hashes, and exact descriptor linkage."""
    manifest_path, records_path = Path(manifest_path), Path(records_path)
    manifest = read(manifest_path)
    expected_manifest_hash = sha(manifest_path)
    files = sorted(records_path.glob("UNIT_*.json"))
    if len(files) != len(manifest["units"]):
        raise ValueError("Exactly one record per manifest unit required")
    for path in files:
        value = read(path)
        saved = value.get("record_sha256")
        if saved != digest({k: v for k, v in value.items() if k != "record_sha256"}):
            raise ValueError("Unit record digest differs")
        index = value.get("index")
        if value.get("schema") != SCHEMA or value.get("manifest_sha256") != expected_manifest_hash:
            raise ValueError("Unit record source binding differs")
        if type(index) is not int or index < 0 or index >= len(manifest["units"]):
            raise ValueError("Unit record index differs")
        if path.name != f"UNIT_{index:03d}.json" or value.get("descriptor") != manifest["units"][index]:
            raise ValueError("Unit record descriptor differs")
        if value.get("provider_submission_allowed") is not False or value.get("formal_result") is not False:
            raise ValueError("Unit record is not prospective-only")
    return len(files)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    manifest = root / "reports/b1_remaining_kaggle_20261025/prospective44/PREPARATION_MANIFEST_001.json"
    destination = root / "reports/b1_remaining_kaggle_20261025/prospective44/unit_records_001"
    generate_records(manifest, destination)
    print(f"{validate_records(manifest, destination)} immutable records")
