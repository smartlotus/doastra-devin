"""Export fixed5000 originals using the frozen 20261022 consumer interface."""
import os
from pathlib import Path
import shutil
from .manifest import atomic, inside, read, sha
from .checkpoint_store import validate
from .formal_identity import model_identity
from .provider_persistence import archive_files, provider_receipt_path, require_readback
from .state import fingerprint


def copy_original(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    # Export and run are on the same VM filesystem; preserve exact bytes.
    os.link(source, destination)
    if sha(source) != sha(destination):
        raise ValueError("Export copy differs")


def export_final(run_dir, project_root, training_contract, publisher):
    import torch
    run_dir, project_root = Path(run_dir), Path(project_root)
    run, terminal = read(run_dir / "RUN.json"), read(run_dir / "TERMINAL.json")
    item = run["item"]
    if run.get("mode_family") != "formal" or terminal.get("status") != "COMPLETE_FIXED_FINAL":
        raise ValueError("A completed formal run is required")
    final_path = Path(terminal["checkpoint"])
    if final_path.resolve().parent != (run_dir / "checkpoints").resolve():
        raise ValueError("Final receipt must belong to this exact run")
    final, obj = validate(final_path)
    identity = model_identity(training_contract, item, final["platform"])
    if any(v.get("identity") != identity for v in (run, terminal, final)):
        raise ValueError("Original final identity differs")
    if any(v.get("training_contract_id") != training_contract["contract_id"] for v in (run, terminal)):
        raise ValueError("Original training contract differs")
    if terminal.get("step") != 5000 or final.get("step") != 5000:
        raise ValueError("Only fixed5000 final can be exported")
    require_readback(provider_receipt_path(final_path), final_path)
    capsule = torch.load(obj, map_location="cpu", weights_only=False)
    required = {"step", "model", "optimizer", "scheduler", "sampler", "rng", "identity",
                "elapsed", "platform", "sampled_windows", "scaler", "precision"}
    if not required.issubset(capsule) or capsule["step"] != 5000 or capsule["identity"] != identity:
        raise ValueError("Final complete capsule differs")
    if (capsule["precision"] != "fp32" or capsule["scaler"] is not None
            or capsule["sampled_windows"] != 80000 or capsule["platform"] != final["platform"]):
        raise ValueError("Final capsule precision/count/platform differs")
    tensor_hash = fingerprint(capsule["model"])
    del capsule
    output = training_contract["model_outputs"][item["id"]]
    destination = inside(project_root, output["manifest"]).parent
    if destination.exists():
        raise FileExistsError("Immutable export directory already exists; reconcile without replay")
    destination.mkdir(parents=True)
    originals = {"FINAL_COMMITTED.json": final_path, "RUN.json": run_dir / "RUN.json",
                 "TERMINAL.json": run_dir / "TERMINAL.json", obj.name: obj}
    for name, source in originals.items():
        copy_original(source, destination / name)
    archive = archive_files(destination / "final5000.tar",
                            {name: destination / name for name in originals})
    provider = publisher.publish(archive, "act_final_" + item["id"] + "_" + identity[:24])
    provider.update(schema="doastra.pusht.final-provider.v1", format="tar",
                    checkpoint_sha256=final["sha256"], checkpoint_bytes=final["bytes"],
                    checkpoint_member=obj.name, identity=identity, step=5000)
    provider_path = destination / "CHECKPOINT_PROVIDER_REF.json"
    atomic(provider_path, provider)
    def asset(name):
        path = destination / name
        return dict(path=path.relative_to(project_root).as_posix(),
                    bytes=path.stat().st_size, sha256=sha(path))
    manifest = dict(schema="doastra.pusht.act-final.v1", status="FINAL_5000_PROVIDER_VERIFIED",
                    model_id=item["id"], seed=item["seed"], dose=item["dose"], step=5000,
                    training_contract_id=training_contract["contract_id"],
                    source_sha256=training_contract["source_sha256"],
                    data_manifest_sha256=training_contract["data_manifest_sha256"],
                    normalization_sha256=training_contract["normalization_sha256"],
                    selection_sha256=training_contract["selection_sha256"],
                    config_sha256=training_contract["config_sha256"],
                    checkpoint_sha256=final["sha256"], checkpoint_bytes=final["bytes"],
                    tensor_fingerprint=tensor_hash, provider_ref_sha256=sha(provider_path),
                    final_receipt_sha256=sha(final_path),
                    native_environment_reference=training_contract["native_environment_reference"],
                    identity=identity, platform=final["platform"],
                    final_receipt_asset=asset("FINAL_COMMITTED.json"),
                    run_asset=asset("RUN.json"), terminal_asset=asset("TERMINAL.json"))
    atomic(destination / "MODEL_MANIFEST.json", manifest)
    return destination / "MODEL_MANIFEST.json"
