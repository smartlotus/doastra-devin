"""Identity shared by the original capsule and downstream consumers."""
from .manifest import digest, inside, read, sha


def contract(root, manifest):
    binding = manifest["formal_binding"]
    path = inside(root, binding["contract_asset"])
    if sha(path) != binding["contract_sha256"]:
        raise ValueError("Formal contract bytes differ")
    value = read(path)
    expected = digest({k: v for k, v in value.items() if k != "contract_id"})
    if value.get("contract_id") != expected:
        raise ValueError("Formal contract digest differs")
    if sha(inside(root, "data_manifest.json")) != value["data_manifest_sha256"]:
        raise ValueError("Original admitted manifest differs")
    original = read(inside(root, "data_manifest.json"))
    if any(manifest[k] != original[k] for k in ("line_id", "data", "stats", "episodes")):
        raise ValueError("Deployment changed admitted dataset semantics")
    if manifest["experiment"] != value["experiment"]:
        raise ValueError("Deployment changed frozen scientific work")
    if manifest["runtime"] != value["runtime"]:
        raise ValueError("Deployment changed frozen execution inputs")
    declared = {a["relative_path"]: a for a in manifest["assets"]}
    for asset in original["assets"]:
        if declared.get(asset["relative_path"]) != asset:
            raise ValueError("Deployment changed original data asset")
    for relative, spec in value["input_assets"].items():
        path = inside(root, relative)
        if path.stat().st_size != spec["bytes"] or sha(path) != spec["sha256"]:
            raise ValueError("Frozen formal input differs: " + relative)
    return value


def model_identity(training_contract, item, platform):
    if item not in training_contract["experiment"]["model_order"]:
        raise ValueError("Unregistered formal model")
    return digest(dict(training_contract_id=training_contract["contract_id"],
                       data_manifest_sha256=training_contract["data_manifest_sha256"],
                       model_id=item["id"], seed=item["seed"], dose=item["dose"], platform=platform))
