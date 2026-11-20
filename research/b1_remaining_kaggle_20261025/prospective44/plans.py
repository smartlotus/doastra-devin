"""Create deterministic, source-closed preparation plans without notebooks."""
from pathlib import Path

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, digest, read, sha

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "reports/b1_remaining_kaggle_20261025/prospective44/PREPARATION_MANIFEST_001.json"
BINDING = ROOT / "reports/b1_remaining_kaggle_20261025/SEGMENT_INITIAL0_BINDING_001.json"
BOOTSTRAP = ROOT / "research/b1_remaining_kaggle_20261025/qualification001.ipynb"
PREPARER = ROOT / "research/b1_remaining_kaggle_20261025/prepare_segment.py"
OUTPUT = ROOT / "reports/b1_remaining_kaggle_20261025/prospective44/PREPARATION_PLANS_001.json"


def generate(*, output=OUTPUT):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Existing preparation plans require reconciliation")
    manifest = read(MANIFEST); binding = read(BINDING)
    if binding["bootstrap_sha256"] != sha(BOOTSTRAP):
        raise ValueError("Bootstrap source differs from frozen binding")
    overlay = dict(binding["overlay"])
    for relative, expected in overlay.items():
        actual = sha(ROOT / relative)
        if actual != expected:
            raise ValueError("Overlay source differs: " + relative)
    source = dict(
        bootstrap_notebook_sha256=sha(BOOTSTRAP),
        preparer_sha256=sha(PREPARER),
        overlay_sha256=overlay,
        frozen_binding_sha256=sha(BINDING),
        runtime_revision_sha256=binding["runtime_revision_sha256"],
    )
    plans = []
    for descriptor in manifest["units"]:
        unit = descriptor["unit"]
        index = descriptor["index"]
        plans.append(dict(
            index=index,
            unit_id=unit["id"],
            status=("EXISTING_FROZEN_PREPARATION" if index == 0 else "PLAN_ONLY_ARTIFACT_NOT_GENERATED"),
            manifest_sha256=sha(MANIFEST),
            descriptor_sha256=digest(descriptor),
            source=dict(source),
            output=dict(
                notebook_relative_path=f"prospective_notebooks/UNIT_{index:03d}.ipynb",
                binding_relative_path=f"prospective_bindings/UNIT_{index:03d}.json",
                overwrite_allowed=False,
            ),
            runtime=descriptor["runtime"],
            predecessor=descriptor["predecessor"],
            provider_submission_allowed=False,
        ))
    result = dict(
        schema="b1.prospective44-preparation-plans.v1",
        status="SOURCE_CLOSED_PLANS_ONLY_NOT_LAUNCH_ADMISSION",
        manifest_sha256=sha(MANIFEST),
        preparer_sha256=sha(PREPARER),
        plans=plans,
        generated_notebooks=0,
        provider_submission_allowed=False,
        formal_result=False,
    )
    result["plans_sha256"] = digest(result)
    atomic(output, result)
    return result


def validate(value_or_path, *, manifest_path=MANIFEST, binding_path=BINDING):
    value = read(value_or_path) if not isinstance(value_or_path, dict) else value_or_path
    if value.get("plans_sha256") != digest({k: v for k, v in value.items() if k != "plans_sha256"}):
        raise ValueError("Preparation plans digest differs")
    manifest = read(manifest_path); binding = read(binding_path)
    if value.get("manifest_sha256") != sha(manifest_path) or len(value.get("plans", [])) != 44:
        raise ValueError("Manifest binding or plan count differs")
    source = value["plans"][0]["source"]
    if (source["bootstrap_notebook_sha256"] != sha(BOOTSTRAP)
            or source["preparer_sha256"] != sha(PREPARER)
            or source["frozen_binding_sha256"] != sha(binding_path)
            or source["runtime_revision_sha256"] != binding["runtime_revision_sha256"]):
        raise ValueError("Current preparation source differs")
    for relative, expected in source["overlay_sha256"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError("Current overlay source differs: " + relative)
    for index, plan in enumerate(value["plans"]):
        descriptor = manifest["units"][index]
        if (plan["index"] != index or plan["unit_id"] != descriptor["unit"]["id"]
                or plan["manifest_sha256"] != value["manifest_sha256"]
                or plan["descriptor_sha256"] != digest(descriptor)
                or plan["predecessor"] != descriptor["predecessor"]):
            raise ValueError("Plan descriptor linkage differs")
        if plan["source"]["frozen_binding_sha256"] != sha(binding_path):
            raise ValueError("Frozen source binding differs")
        expected_status = "EXISTING_FROZEN_PREPARATION" if index == 0 else "PLAN_ONLY_ARTIFACT_NOT_GENERATED"
        if plan["status"] != expected_status or plan["provider_submission_allowed"] is not False:
            raise ValueError("Plan status differs")
    return len(value["plans"])


if __name__ == "__main__":
    result = generate(); print(f"{validate(result)} source-closed plans")
