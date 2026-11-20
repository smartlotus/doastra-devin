"""Prepare exact source/data bindings; never allocate or mark the host admitted."""
from pathlib import Path
import shutil
from .portable_unit.manifest import atomic, digest, read, sha

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DEPLOY = PROJECT / "webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment"


def prepare(revision=None):
    previous = None
    if (HERE / "FORMAL_EXECUTION_CONTRACT.json").exists():
        if revision is None:
            raise FileExistsError("Prepared contract exists; explicit archived prospective revision required")
        history = Path(revision).resolve()
        history.relative_to(PROJECT / "reports/pusht_formal_act_20261024")
        previous = read(history / "REVISION.json")
        if (previous["status"] != "PROSPECTIVE_REVISION_OPEN_NO_RUN_ADMITTED"
                or read(HERE / "manifest.json")["status"] != "SOURCE_PREPARED_HOST_ADMISSION_REQUIRED"
                or any(sha(history / name) != sha(HERE / name) for name in ("manifest.json", "FORMAL_EXECUTION_CONTRACT.json"))):
            raise ValueError("Revision must preserve the exact unadmitted original contract")
    inputs = {
        "data_manifest.json": PROJECT / "deliverables/pusht_dataset192_20261022/manifest.json",
        "OUTPUT_CONTRACT.json": PROJECT / "plans/pusht_formal_act_20261022/OUTPUT_CONTRACT.json",
        "evidence/DATASET_PROVIDER_REF.json": PROJECT / "deliverables/pusht_dataset192_20261022/DATASET_PROVIDER_REF.json",
        "evidence/ADMISSION_RECEIPT.json": PROJECT / "deliverables/pusht_dataset192_20261022/ADMISSION_RECEIPT.json",
        "evidence/FINAL_ACCEPTANCE.json": PROJECT / "reports/pusht_dataset192_cloud_readback_20261023/run001/FINAL_ACCEPTANCE.json",
        "evidence/BACKBONE_PROVIDER_REF.json": PROJECT / "reports/colab_maintenance_20261021/storage/PROVIDER_act_time-backbone.json",
        "runtime_assets/boundary.py": HERE / "runtime_support/boundary.py",
        "runtime_assets/BOUNDARY_UPSTREAM.json": HERE / "runtime_support/UPSTREAM.json",
        "runtime_assets/download.py": PROJECT / "research/pusht_dataset192_export_fix_20261023/download.py",
        "runtime_assets/lerobot_source_hashes.json": DEPLOY / "environment_payload/lerobot_source_hashes.json",
        "runtime_assets/namespace-mainline.json": DEPLOY / "drive_transport_20261021/qualification/t0_20261021_a1/namespace-mainline.json",
        "runtime_assets/drive_transport.py": PROJECT / "webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/drive_transport.py",
    }
    for relative, source in inputs.items():
        destination = HERE / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if sha(destination) != sha(source):
                if previous is None:
                    raise ValueError("Previously staged input differs: " + relative)
                archived = read(history / "FORMAL_EXECUTION_CONTRACT.json")["input_assets"]
                if archived.get(relative, {}).get("sha256") != sha(destination):
                    raise ValueError("Staged input changed outside the archived prospective revision")
                shutil.copyfile(source, destination)
        else:
            shutil.copyfile(source, destination)
    original = read(HERE / "data_manifest.json")
    output = read(HERE / "OUTPUT_CONTRACT.json")
    admission = read(HERE / "evidence/ADMISSION_RECEIPT.json")
    assets = read(PROJECT / "plans/pusht_min_train_adapter_20261021/EXISTING_ASSETS.json")
    environment = read(PROJECT / "plans/pusht_fresh_restore_20261022/CONTRACT.json")["environment"]
    source_files = sorted(HERE.glob("portable_unit/*.py"))
    source_hashes = {p.relative_to(HERE).as_posix(): sha(p) for p in source_files}
    bound_files = source_files + sorted((HERE / "model_assets").glob("*")) + [HERE / rel for rel in inputs]
    binding = {p.relative_to(HERE).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
               for p in bound_files if p.is_file()}
    runtime = dict(versions=assets["versions"],
        checkpoint_retention=dict(provider="ALL_COMMITTED_ORIGINAL_GENERATIONS",
            local="STEP0_LATEST2_FINAL5000_VERIFIED_PROVIDER_CACHE_ONLY"),
        lerobot_source_hashes=read(HERE / "runtime_assets/lerobot_source_hashes.json"),
        act_config="model_assets/config.json", backbone="model_assets/resnet18-f37072fd.pth",
        access_exchange=dict(module_directory="runtime_assets",
            source_sha256={name: sha(HERE / "runtime_assets" / name) for name in ("boundary.py", "download.py")},
            boundary="COMPLETE_OPTIMIZER_UPDATE_OR_PROVIDER_OBJECT",
            incomplete_previous_exchange="STOP_NO_SEQUENCE_REUSE"),
        provider=dict(transport_asset="runtime_assets/drive_transport.py",
            transport_sha256=binding["runtime_assets/drive_transport.py"]["sha256"],
            namespace_asset="runtime_assets/namespace-mainline.json",
            namespace_sha256=binding["runtime_assets/namespace-mainline.json"]["sha256"]))
    contract = dict(schema="doastra.pusht.formal-execution.v1",
        status="SCIENTIFIC_SCOPE_FROZEN_HOST_ADMISSION_REQUIRED",
        authority="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016",
        experiment=output["experiment"], model_outputs=output["model_outputs"],
        output_contract_sha256=sha(HERE / "OUTPUT_CONTRACT.json"),
        data_manifest_sha256=sha(HERE / "data_manifest.json"),
        normalization_sha256=digest(original["stats"]),
        selection_sha256=admission["selection_sha256"],
        config_sha256=sha(HERE / "model_assets/config.json"),
        source_sha256=source_hashes, input_assets=binding, runtime=runtime,
        training_environment=environment,
        native_environment_reference=dict(status="NEURAL_EVALUATION_CALLER_NOT_QUALIFIED",
            source="plans/pusht_formal_act_20261022/OUTPUT_CONTRACT.json"),
        qualification=dict(physical_optimizer_updates=3, formal_optimizer_updates=0,
            reference_updates=2, replay_updates=1, processes=2, step_zero_required=True,
            provider_readback_required=True, restore_from="FRESH_PROVIDER_ARCHIVE_BYTES",
            release="AFTER_TASK_CLOSEOUT; QUALIFICATION_PROCESS_EXIT_BEFORE_FORMAL"),
        policy_mode="NO_USER_CAP", max_cu=None, max_wall_seconds_per_model=None,
        provider_lease_deadline=None, provider_lease_status="NOT_EXPOSED_BY_INSTALLED_SDK",
        resource_admission="NOT_ISSUED", evaluation_episodes=384,
        conditions=["home", "target_x_p030"], clustering="48_ROOTS")
    if previous is not None:
        contract["prospective_revision"] = previous
    contract["contract_id"] = digest(contract)
    atomic(HERE / "FORMAL_EXECUTION_CONTRACT.json", contract, replace=previous is not None)
    deployment = dict(original, status="SOURCE_PREPARED_HOST_ADMISSION_REQUIRED",
        experiment=output["experiment"], runtime=runtime,
        budget=dict(policy_mode="NO_USER_CAP", max_cu=None, max_wall_seconds_per_model=None,
            checkpoint_reserve_bytes=1024**3, min_free_bytes=2*1024**3,
            max_output_bytes=128*1024**3),
        formal_binding=dict(contract_asset="FORMAL_EXECUTION_CONTRACT.json",
                            contract_sha256=sha(HERE / "FORMAL_EXECUTION_CONTRACT.json")))
    deployment["assets"] = original["assets"] + [dict(relative_path=rel,
        size_bytes=spec["bytes"], sha256=spec["sha256"]) for rel, spec in binding.items()]
    deployment["assets"].append(dict(relative_path="FORMAL_EXECUTION_CONTRACT.json",
        size_bytes=(HERE / "FORMAL_EXECUTION_CONTRACT.json").stat().st_size,
        sha256=sha(HERE / "FORMAL_EXECUTION_CONTRACT.json")))
    deployment["contract_id"] = digest({k:v for k,v in deployment.items() if k != "contract_id"})
    atomic(HERE / "manifest.json", deployment, replace=previous is not None)
    return dict(status=deployment["status"], contract_id=contract["contract_id"],
                data_assets=len(original["assets"]), source_assets=len(binding))


if __name__ == "__main__":
    import argparse, json
    parser = argparse.ArgumentParser(); parser.add_argument("--revision", type=Path)
    print(json.dumps(prepare(parser.parse_args().revision), indent=2))
