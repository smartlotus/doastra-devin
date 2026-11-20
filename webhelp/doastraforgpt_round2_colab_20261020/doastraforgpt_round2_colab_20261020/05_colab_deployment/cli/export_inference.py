"""Export the fixed trained final, weights and minimal inference provenance only."""
from pathlib import Path
from types import SimpleNamespace
import json
import shutil
import tarfile
import time
import uuid
import hashlib


def main():
    import torch
    import numpy as np
    from safetensors.torch import save_file,load_file
    from portable_unit.manifest import read,atomic,sha,digest,verify
    from portable_unit.checkpoint_store import validate
    from portable_unit.state import fingerprint
    from cubeplace_unit import worker,vendor_model
    from cubeplace_unit.adapter import RECIPE,dataset
    base=Path("/content/doastra_round2")
    dispatch=read(base/"B1_TRAIN_DISPATCH.json")
    run=Path(dispatch["run"])
    c=read(run/"CONTRACT.json")
    result=read(run/"RESULT.json")
    if result!=read(run/"TERMINAL.json") or result["status"]!="COMPLETE_FIXED_FINAL_BASE30_STANDALONE" or result["step"]!=10000:
        raise ValueError("Only the unchanged fixed final10000 is exportable")
    if (run/"OWNER.json").exists() or (base/"GPU_TRAIN_OWNER.json").exists():
        raise RuntimeError("Training still owns GPU/run; no overlapping export")
    if c["contract_id"]!=dispatch["contract_id"] or c["contract_id"]!=result["identity"]:
        raise ValueError("Training contract/result identity differs")
    root=Path(c["input_root"])
    outer,data=worker.load_inputs(root,formal=False)
    if outer["contract_id"]!=c["input_contract"]:raise ValueError("Original input changed")
    receipt=Path(result["checkpoint"])
    if receipt.parent.resolve()!=(run/"checkpoints").resolve():raise ValueError("Final receipt is outside this run")
    checkpoint,obj=validate(receipt,c["contract_id"])
    if checkpoint["step"]!=10000:raise ValueError("Not the final checkpoint")
    capsule=torch.load(obj,map_location="cpu",weights_only=False)
    if capsule["step"]!=10000 or capsule["identity"]!=c["contract_id"] or capsule["recipe"]!=RECIPE or capsule["stats"]!=data["stats"]:
        raise ValueError("Capsule/input/recipe differs")
    saved=run/"exports"/"fixed_final10000_v2"
    if saved.exists():raise FileExistsError("Immutable export exists; inspect without rebuilding")
    output=base/"inference_exports"/(run.name+"_export_v2")
    output.mkdir(parents=True,exist_ok=False)
    tensors={name:v.detach().cpu().contiguous().clone() for name,v in capsule["model"].items()}
    original_fingerprint=fingerprint(capsule["model"])
    save_file(tensors,str(output/"model.safetensors"))
    loaded=load_file(str(output/"model.safetensors"))
    # torch state_dict is OrderedDict; safetensors returns dict. Retain tensor
    # names/bytes while restoring the mapping type for the strict fingerprint.
    if fingerprint(type(capsule["model"])(loaded))!=original_fingerprint:raise ValueError("Inference weights serialization differs")
    # Preserve exact original constructor/data semantics. No train/eval worker or
    # optimizer objects are included in the inference-only package.
    for name in ("vendor_model.py","vendor_data.py","control_memory.py","__init__.py"):
        dest=output/"frozen_model"/name;dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(root/"cubeplace_unit"/name,dest)
    for name in ("manifest.py","__init__.py"):
        dest=output/"portable_unit"/name;dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(root/"portable_unit"/name,dest)
    atomic(output/"STATS.json",data["stats"])
    atomic(output/"RECIPE.json",RECIPE)
    atomic(output/"TASK_CONTRACT.json",data["task_contract"])
    shutil.copyfile(run/"CONTRACT.json",output/"TRAINING_CONTRACT.json")
    shutil.copyfile(run/"RESULT.json",output/"TRAINING_RESULT.json")
    atomic(output/"SOURCE_CHECKPOINT.json",checkpoint)
    # One frozen train-only compatibility batch, never test or model selection.
    ds=dataset(root,data,dose=30)
    batch={k:v for k,v in ds.batch([(0,0),(0,ds.rows[0]["frames"]//2)],"cpu").items() if k.startswith("observation.")}
    np.savez(output/"PROBE_INPUT.npz",**{k:v.numpy() for k,v in batch.items()})
    torch.set_num_threads(2)
    spec=SimpleNamespace(**{k:RECIPE[k] for k in ("chunk_size","action_steps","dim_model","encoder_layers",
                            "task_reference","control_memory","pretrained_backbone_weights")},device="cpu")
    policy=vendor_model.model(spec,128).float()
    policy.load_state_dict(loaded,strict=True);policy.eval()
    if fingerprint(policy.state_dict())!=original_fingerprint:raise ValueError("Actual ACT inference load differs")
    with torch.no_grad():prediction=policy.predict_action_chunk(batch)
    if prediction.shape!=(2,16,4) or not torch.isfinite(prediction).all():raise ValueError("Inference prediction shape/finiteness differs")
    np.save(output/"PROBE_EXPECTED.npy",prediction.numpy(),allow_pickle=False)
    probe=dict(status="ACTUAL_FINAL_ACT_CPU_INFERENCE_LOAD_AND_FORWARD_PASS",shape=list(prediction.shape),
        tensor_fingerprint=original_fingerprint,train_anchors=[[ds.rows[0]["id"],0],[ds.rows[0]["id"],ds.rows[0]["frames"]//2]],
        target_platform_comparison=dict(rtol=1.3e-6,atol=1e-5,scope="FP32 compatibility only; fail without relaxing, retain actual error"),
        optimizer_updates=0,closed_loop_evaluation=False,student_learning="NOT_EVALUATED")
    atomic(output/"INFERENCE_VERIFICATION.json",probe)
    assets=[dict(relative_path=p.relative_to(output).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted(output.rglob("*")) if p.is_file()]
    m=dict(schema="doastra.round2.portable.v1",status="TRAINED_FINAL_INFERENCE_ONLY_NOT_RECOVERY_CAPSULE",
        bundle_kind="cubeplace_inference",line_id="branch1_cubeplace",training_contract=c["contract_id"],step=10000,
        model_fingerprint=original_fingerprint,source_checkpoint_sha256=checkpoint["sha256"],
        stats_sha256=digest(data["stats"]),recipe_sha256=digest(RECIPE),assets=assets)
    m["contract_id"]=digest(m);atomic(output/"manifest.json",m);verify(output)
    archive=output.with_suffix(".tar.xz")
    with tarfile.open(archive,"x:xz",preset=1) as tf:
        for p in sorted(output.rglob("*")):
            if p.is_file():tf.add(p,arcname=p.relative_to(output).as_posix(),recursive=False)
    saved.mkdir(parents=True,exist_ok=False)
    target=saved/archive.name
    with archive.open("rb") as src,target.open("xb") as dst:shutil.copyfileobj(src,dst,1024**2)
    if target.stat().st_size!=archive.stat().st_size or sha(target)!=sha(archive):raise ValueError("Drive inference export readback differs")
    record=dict(status="COMMITTED_INFERENCE_ARCHIVE_DRIVE_MOUNT_READBACK",archive=str(target),
        local_archive=str(archive),sha256=sha(target),bytes=target.stat().st_size,
        contract_id=m["contract_id"],training_contract=c["contract_id"],step=10000,
        verification=probe,optimizer_included=False,recovery_capsule_in_drive=result["checkpoint"],
        durability_level="DRIVE_MOUNT_READBACK_NOT_INDEPENDENT_PROVIDER_OR_FRESH_VM_RESTORE")
    atomic(saved/"COMMITTED.json",record)
    atomic(base/"B1_INFERENCE_EXPORT.json",record)
    # Only small results are copied alongside the inference object.
    print(json.dumps(record,indent=2))


if __name__=="__main__":main()
