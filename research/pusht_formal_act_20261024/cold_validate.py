"""Validate the formal package without data execution or GPU allocation."""
import json
from pathlib import Path
from .portable_unit.manifest import read, sha, digest
from .portable_unit.formal_identity import contract
from .portable_unit.recipe import validate_model_recipe
from .portable_unit.runtime_policy import require_no_user_cap

ROOT = Path(__file__).resolve().parent


def run():
    deployment = read(ROOT / "manifest.json")
    if deployment["contract_id"] != digest({k:v for k,v in deployment.items() if k != "contract_id"}):
        raise ValueError("Deployment digest differs")
    binding = contract(ROOT, deployment)
    output = read(ROOT / "OUTPUT_CONTRACT.json")
    if binding["output_contract_sha256"] != sha(ROOT / "OUTPUT_CONTRACT.json"):
        raise ValueError("Frozen downstream interface differs")
    if binding["experiment"] != output["experiment"] or binding["model_outputs"] != output["model_outputs"]:
        raise ValueError("Formal workload or output paths differ")
    counts = validate_model_recipe(binding["experiment"])
    if counts["model_count"] != 4 or binding["evaluation_episodes"] != 384:
        raise ValueError("Scientific denominators differ")
    require_no_user_cap(deployment["budget"])
    environment = binding["training_environment"]
    if environment["sha256"] != "2827b64e9e1a98e5fdc84c198ede4e617e2e61e396893cbbdcaa98a3b20b8b7f" or environment["bytes"] != 4531578880:
        raise ValueError("ACT wheelhouse replaced by another environment")
    if len(deployment["runtime"]["lerobot_source_hashes"]) != 316:
        raise ValueError("Complete LeRobot source inventory missing")
    original = read(ROOT / "data_manifest.json")
    return dict(status="COLD_PACKAGE_SOURCE_AND_CONTRACT_PASS_DATA_GPU_NOT_RUN",
                source_asset_count=len(binding["source_sha256"]),
                data_assets_expected=len(original["assets"]),
                formal_execution_observed=False, provider_assignment="NOT_REQUESTED",
                readiness="HOST_LIFECYCLE_RENEWAL_AND_CAPACITY_INTEGRATION_PENDING")


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
