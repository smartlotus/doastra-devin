"""Build source-bound descriptors for the 43 units after frozen initial0.

Revision 002 is intentionally descriptor-only.  It reads the immutable 44-unit
manifest and frozen initial0 binding, then emits a new manifest containing only
units 1..43.  It never edits or regenerates the initial0 notebook and never
creates a provider submission or formal result.
"""
from pathlib import Path

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, digest, read, sha

ROOT = Path(__file__).resolve().parents[3]
BASE_MANIFEST = ROOT / "reports/b1_remaining_kaggle_20261025/prospective44/PREPARATION_MANIFEST_001.json"
BINDING = ROOT / "reports/b1_remaining_kaggle_20261025/SEGMENT_INITIAL0_BINDING_001.json"
NOTEBOOK = ROOT / "research/b1_remaining_kaggle_20261025/segment_initial0_001.ipynb"
PREPARER = ROOT / "research/b1_remaining_kaggle_20261025/prepare_segment.py"
MANIFEST_OUTPUT = ROOT / "reports/b1_remaining_kaggle_20261025/prospective44/PREPARATION_MANIFEST_002.json"
PLANS_OUTPUT = ROOT / "reports/b1_remaining_kaggle_20261025/prospective44/PREPARATION_PLANS_002.json"


def _sources():
    binding = read(BINDING)
    if binding.get("status") != "SEGMENT_INITIAL0_PREPARED_NOT_SUBMITTED":
        raise ValueError("Frozen initial0 binding is not the expected prepared state")
    if binding.get("formal_result") is not False:
        raise ValueError("Frozen initial0 binding cannot be a formal result")
    if binding.get("notebook_sha256") != sha(NOTEBOOK):
        raise ValueError("Frozen initial0 notebook changed")
    if binding.get("bootstrap_sha256") is None:
        raise ValueError("Frozen bootstrap source hash is missing")
    return {
        "base_manifest_sha256": sha(BASE_MANIFEST),
        "frozen_binding_sha256": sha(BINDING),
        "initial0_notebook_sha256": sha(NOTEBOOK),
        "preparer_sha256": sha(PREPARER),
        "runtime_revision_sha256": binding["runtime_revision_sha256"],
    }


def generate_manifest(*, output=MANIFEST_OUTPUT):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Existing revision 002 manifest requires reconciliation")
    base = read(BASE_MANIFEST)
    sources = _sources()
    units = base.get("units", [])
    if len(units) != 44 or [d["index"] for d in units] != list(range(44)):
        raise ValueError("Base manifest must contain the exact 44-unit schedule")
    remaining = []
    for position, descriptor in enumerate(units[1:]):
        remaining.append({
            "position": position,
            "base_index": descriptor["index"],
            "unit": descriptor["unit"],
            "preparation_status": "PLAN_ONLY_ARTIFACT_NOT_GENERATED",
            "descriptor_sha256": digest(descriptor),
            "source": sources,
            "predecessor": descriptor["predecessor"],
            "runtime": descriptor["runtime"],
            "provider_submission_allowed": False,
            "formal_result": False,
        })
    result = {
        "schema": "b1.prospective43-revision002.v1",
        "status": "PLAN_ONLY_DESCRIPTOR_ONLY_NOT_LAUNCH_ADMISSION",
        "base_manifest_sha256": sources["base_manifest_sha256"],
        "frozen_initial0_binding_sha256": sources["frozen_binding_sha256"],
        "source": sources,
        "units": remaining,
        "unit_count": 43,
        "provider_submission_allowed": False,
        "formal_result": False,
        "automatic_replay": False,
    }
    result["manifest_sha256"] = digest(result)
    atomic(output, result)
    return result


def validate_manifest(value_or_path, *, base_path=BASE_MANIFEST, binding_path=BINDING):
    value = read(value_or_path) if not isinstance(value_or_path, dict) else value_or_path
    if value.get("manifest_sha256") != digest({k: v for k, v in value.items() if k != "manifest_sha256"}):
        raise ValueError("Revision 002 manifest digest differs")
    if value.get("schema") != "b1.prospective43-revision002.v1" or value.get("unit_count") != 43:
        raise ValueError("Revision 002 manifest shape differs")
    if value.get("provider_submission_allowed") is not False or value.get("formal_result") is not False:
        raise ValueError("Revision 002 manifest is not prospective-only")
    base = read(base_path)
    if value.get("base_manifest_sha256") != sha(base_path) or len(value.get("units", [])) != 43:
        raise ValueError("Base manifest binding differs")
    sources = value["source"]
    if sources.get("frozen_binding_sha256") != sha(binding_path) or sources != _sources():
        raise ValueError("Source binding differs")
    for position, descriptor in enumerate(value["units"]):
        base_descriptor = base["units"][position + 1]
        if (descriptor["position"] != position or descriptor["base_index"] != position + 1
                or descriptor["unit"] != base_descriptor["unit"]
                or descriptor["descriptor_sha256"] != digest(base_descriptor)
                or descriptor["provider_submission_allowed"] is not False
                or descriptor["formal_result"] is not False):
            raise ValueError("Revision 002 descriptor linkage differs")
    return value


def generate_plans(*, manifest_path=MANIFEST_OUTPUT, output=PLANS_OUTPUT):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Existing revision 002 plans require reconciliation")
    manifest = validate_manifest(manifest_path)
    plans = []
    for descriptor in manifest["units"]:
        plans.append({
            "position": descriptor["position"],
            "base_index": descriptor["base_index"],
            "unit_id": descriptor["unit"]["id"],
            "status": "PLAN_ONLY_ARTIFACT_NOT_GENERATED",
            "manifest_sha256": sha(manifest_path),
            "descriptor_sha256": descriptor["descriptor_sha256"],
            "source": descriptor["source"],
            "output": {"notebook_relative_path": f"prospective_notebooks/UNIT_{descriptor['base_index']:03d}.ipynb",
                       "binding_relative_path": f"prospective_bindings/UNIT_{descriptor['base_index']:03d}.json",
                       "overwrite_allowed": False},
            "provider_submission_allowed": False,
            "formal_result": False,
        })
    result = {"schema": "b1.prospective43-revision002-plans.v1",
              "status": "PLAN_ONLY_DESCRIPTOR_ONLY_NOT_LAUNCH_ADMISSION",
              "manifest_sha256": sha(manifest_path), "plans": plans, "generated_notebooks": 0,
              "provider_submission_allowed": False, "formal_result": False}
    result["plans_sha256"] = digest(result)
    atomic(output, result)
    return result


if __name__ == "__main__":
    manifest = generate_manifest()
    plans = generate_plans()
    print({"manifest": sha(MANIFEST_OUTPUT), "plans": sha(PLANS_OUTPUT), "units": len(manifest["units"]), "generated_notebooks": plans["generated_notebooks"]})
