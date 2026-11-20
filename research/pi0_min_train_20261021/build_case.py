"""Freeze the scientific owner case consumed by E's pi0-specific adapter."""
import argparse
from pathlib import Path
from .core import read,sha,write
from .acceptance import EXPECTED

ROOT=Path(__file__).resolve().parents[2]


def build(receipt,output):
    receipt=read(receipt);case_id=receipt["package_id"]
    package=ROOT/"reports/pi0_min_train_20261021/local_assets"/("package_"+case_id[:12]+".tar")
    contract_path="plans/pi0_min_train_20261021/CONTRACT_"+case_id[:12]+".json"
    if sha(package)!=receipt["archive_sha256"]:raise ValueError("Final source/asset package differs")
    contract=read(ROOT/contract_path)
    if contract["asset_bindings"]["tokenizer_sha256"]=="NOT_BOUND":raise ValueError("Actual tokenizer required before execution case")
    bindings=read(ROOT/"reports/smolvla_portable_processor_r1_20261021/cloud_min_train/INPUT_BINDINGS.json")
    base=read(ROOT/"plans/pi0_min_train_20261021/ASSET_REVISIONS.json")
    cfg=dict(schema="pi0.finite_training_case.v1",owner_thread="01a15efa-5115-7262-9b5e-9f2796bd831e",
        task_id=contract["task_id"],case_id=case_id,contract_path=contract_path,
        contract_sha256=sha(ROOT/contract_path),policy_mode="NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS",
        user_time_cap="NO_USER_CAP",user_CU_cap="NO_USER_CAP",requested_hardware="A100",
        allocation_requests=1,auto_replacement=False,namespace_request="pi0",
        namespace_ref="PUBLIC_V2_PI0_EXISTING_MANIFEST",
        package=dict(local_path=str(package),sha256=receipt["archive_sha256"],bytes=package.stat().st_size,
                     members_sha256=receipt["member_sha256"]),
        environment={k:bindings["environment"][k] for k in ("file_id","sha256","bytes")},
        environment_support={name:{k:bindings[name][k] for k in ("file_id","sha256","bytes")} for name in ("bootstrap","supplements")},
        environment_overlay=dict(plan="ENVIRONMENT_OVERLAY_R2.json",source_lock="ENVIRONMENT_SOURCE_LOCK.json",
            argv=["{python}","-B","-m","research.pi0_min_train_20261021.environment_overlay","install",
                  "--plan","{package_root}/ENVIRONMENT_OVERLAY_R2.json","--case-root","{package_root}",
                  "--logs","{run_root}/overlay","--installer-python","{host_python}"],
            shared_environment_mutations=False),
        public_base=dict(repo=base["base_repo"],revision=base["base_revision"],bytes=base["weight_bytes"],sha256=base["weight_sha256"],
            url="https://huggingface.co/"+base["base_repo"]+"/resolve/"+base["base_revision"]+"/model.safetensors",
            target="base/model.safetensors",local_download_forbidden=True,credentials_required=False),
        external_assets={},
        argv=[["{python}","-B","-m","research.pi0_min_train_20261021.entry","run","--root","{package_root}"]],
        preflight_argv=["{python}","-B","-m","research.pi0_min_train_20261021.entry","inspect","--root","{package_root}"],
        acceptance_argv=["{python}","-B","-m","research.pi0_min_train_20261021.acceptance","accept","--root","{package_root}"],
        terminal_evidence_argv=["{python}","-B","-m","research.pi0_min_train_20261021.evidence","--root","{package_root}","--output","{run_root}/final_evidence.tar"],
        worker_storage=dict(transport="drive_transport.py",namespace="NAMESPACE.json",binding="PUBLIC_STORAGE.json",access_only=".private/access.json"),
        environment_overrides=dict(CUBLAS_WORKSPACE_CONFIG=":4096:8",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1"),
        capacity=dict(min_free_bytes=65*1024**3,checkpoint_reserve_bytes=6*1024**3,max_output_bytes=32*1024**3,min_host_available_bytes=38*1024**3),
        initial_access_minimum_valid_seconds=3000,
        acceptance=dict(actual_call_counts=EXPECTED,actual_optimizer_updates=4,formal_updates=0,native_rollouts=0,child_exit_codes=[0],
            child_status="PI0_SCIENCE_CHILD_PASS_PENDING_EXTERNAL_FINAL_READBACK_AND_RELEASE"),
        result_files=["LOOP_RESULT.json","LOADING_main.json","LOADING_replay.json","RESULT_main.json","RESULT_replay.json",
                      "receipts/step0.json","receipts/step2.json","receipts/step3.json","receipts/replay_step3.json"],
        archive_policy="Use terminal_evidence_argv explicit whitelist; never recursively archive package_root with .private/Base/tokenizer. Checkpoints already have individual provider commits.",
        execution_status="SOURCE_AND_ASSETS_FROZEN_E_BINDING_AND_PUBLIC_ADMISSION_REQUIRED")
    write(output,cfg)
    print(__import__("json").dumps(dict(case_id=case_id,path=str(output),case_sha256=sha(output),package_sha256=receipt["archive_sha256"])))
    return cfg


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--receipt",required=True);p.add_argument("--output",required=True);a=p.parse_args();build(a.receipt,a.output)
