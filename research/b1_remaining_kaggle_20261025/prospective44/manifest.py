"""Build and validate a source-bound descriptor for all 44 B1 segment units.

This is deliberately a preparation artifact.  It creates no notebook, provider
request, upload, model call, or campaign state.  The existing first-unit
notebook remains immutable; this manifest describes the exact inputs needed to
prepare each unit in a later prospective revision.
"""
from pathlib import Path
import json

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, digest, read, sha
from research.b1_remaining_kaggle_20261025.segment_schedule import build

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "reports/b1_remaining_kaggle_20261025/prospective44"
OUTPUT = REPORT / "PREPARATION_MANIFEST_001.json"
BINDING = ROOT / "reports/b1_remaining_kaggle_20261025/SEGMENT_INITIAL0_BINDING_001.json"
CONTRACT = ROOT / ".runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json"
PREFIX = ROOT / "reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json"

PROVIDER_SECONDS = 2400
CHILD_SECONDS = 2400
CHILD_GRACE_SECONDS = 30
SAVE_RESERVE_SECONDS = 30
CAMPAIGN_UNITS = 44
CAMPAIGN_SECONDS = CAMPAIGN_UNITS * PROVIDER_SECONDS


def _hex(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"Invalid {name} hash")


def generate(*, output=OUTPUT):
    """Create one immutable descriptor manifest; refuse overwrite."""
    output = Path(output)
    if output.exists():
        raise FileExistsError("Existing prospective manifest requires reconciliation")
    binding = read(BINDING)
    contract = read(CONTRACT)
    prefix = read(PREFIX)
    schedule = build(contract, prefix)
    if binding["unit"] != schedule["units"][0]:
        raise ValueError("Frozen first-unit binding differs from schedule")
    _hex(binding["notebook_sha256"], "notebook")
    _hex(binding["runtime_revision_sha256"], "runtime revision")
    _hex(binding["bootstrap_sha256"], "bootstrap")
    units = []
    for index, unit in enumerate(schedule["units"]):
        predecessor = None if unit["fresh_initialization"] else dict(
            unit_id=unit["restore_from"],
            required_acceptance_status="KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION",
            capsule_sha256_from="accepted_predecessor_receipt",
            source_acceptance_sha256_from="accepted_predecessor_receipt",
        )
        units.append(dict(
            index=index,
            unit=unit,
            preparation_status=("EXISTING_INITIAL0_BINDING" if index == 0 else "DESCRIPTOR_ONLY_NOT_PREPARED"),
            source=dict(
                contract_id=schedule["contract_id"],
                bootstrap_notebook_sha256=binding["bootstrap_sha256"],
                existing_first_notebook_sha256=binding["notebook_sha256"],
                runtime_revision_sha256=binding["runtime_revision_sha256"],
                schedule_sha256=digest(schedule),
                source_acceptance_required=True,
            ),
            predecessor=predecessor,
            runtime=dict(
                provider_seconds=PROVIDER_SECONDS,
                child_seconds=CHILD_SECONDS,
                child_grace_seconds=CHILD_GRACE_SECONDS,
                save_reserve_seconds=SAVE_RESERVE_SECONDS,
                automatic_replay=False,
            ),
        ))
    result = dict(
        schema="b1.prospective44-preparation.v1",
        status="PROSPECTIVE_DESCRIPTORS_ONLY_NOT_LAUNCH_ADMISSION",
        schedule_status=schedule["status"],
        contract_id=schedule["contract_id"],
        schedule_sha256=digest(schedule),
        source_binding_sha256=sha(BINDING),
        source_binding_status=binding["status"],
        campaign=dict(units=CAMPAIGN_UNITS, provider_seconds_per_unit=PROVIDER_SECONDS,
                      required_seconds=CAMPAIGN_SECONDS, quota_gate="WHOLE_SCOPE_REQUIRED"),
        units=units,
        provider_submission_allowed=False,
        formal_result=False,
        automatic_replay=False,
    )
    result["manifest_sha256"] = digest(result)
    atomic(output, result)
    return result


def validate(manifest, *, contract_path=CONTRACT, prefix_path=PREFIX, binding_path=BINDING):
    """Validate hashes, exact schedule, and all descriptor invariants."""
    value = read(manifest) if not isinstance(manifest, dict) else manifest
    saved_hash = value.get("manifest_sha256")
    if saved_hash != digest({k: v for k, v in value.items() if k != "manifest_sha256"}):
        raise ValueError("Manifest digest differs")
    if value.get("schema") != "b1.prospective44-preparation.v1" or value.get("provider_submission_allowed") is not False:
        raise ValueError("Manifest is not prospective-only")
    schedule = build(read(contract_path), read(prefix_path))
    binding = read(binding_path)
    if value.get("schedule_sha256") != digest(schedule) or value.get("source_binding_sha256") != sha(binding_path):
        raise ValueError("Source or schedule binding differs")
    if len(value.get("units", [])) != 44:
        raise ValueError("Exactly 44 descriptors required")
    for index, descriptor in enumerate(value["units"]):
        unit = schedule["units"][index]
        if descriptor["index"] != index or descriptor["unit"] != unit:
            raise ValueError("Descriptor unit order differs")
        if descriptor["source"]["schedule_sha256"] != value["schedule_sha256"]:
            raise ValueError("Descriptor schedule binding differs")
        if descriptor["runtime"] != dict(provider_seconds=2400, child_seconds=2400,
                                         child_grace_seconds=30, save_reserve_seconds=30,
                                         automatic_replay=False):
            raise ValueError("Descriptor runtime budget differs")
        expected = None if unit["fresh_initialization"] else unit["restore_from"]
        if (descriptor["predecessor"] is None) != (expected is None):
            raise ValueError("Fresh/predecessor boundary differs")
        if expected is not None and descriptor["predecessor"]["unit_id"] != expected:
            raise ValueError("Predecessor unit differs")
    return value


if __name__ == "__main__":
    result = generate()
    validate(result)
    print(json.dumps({"status": result["status"], "units": len(result["units"]), "manifest": OUTPUT.as_posix()}))
