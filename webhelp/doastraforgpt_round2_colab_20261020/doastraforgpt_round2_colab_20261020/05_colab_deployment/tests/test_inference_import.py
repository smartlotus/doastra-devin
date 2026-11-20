"""Inference receipt binding and no-overwrite checks; not an ACT test."""
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
import pytest
from portable_unit.manifest import atomic,digest,sha

BASE=Path(__file__).resolve().parents[1]


def module():
    spec=importlib.util.spec_from_file_location("inference_import_fixture",BASE/"cli/import_inference.py")
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def bundle(tmp_path,status="COMPLETE_FIXED_FINAL_BASE30_STANDALONE"):
    root=tmp_path/"source";root.mkdir()
    contract=dict(schema="FIXTURE_NOT_ACT",seed=1)
    contract["contract_id"]=digest(contract)
    atomic(root/"TRAINING_CONTRACT.json",contract)
    atomic(root/"TRAINING_RESULT.json",dict(status=status,identity=contract["contract_id"],step=10000))
    atomic(root/"STATS.json",dict(action=dict(mean=[0],std=[1])))
    atomic(root/"RECIPE.json",dict(note="FIXTURE_NOT_ACT"))
    (root/"model.safetensors").write_bytes(b"FIXTURE_ONLY_NO_MODEL_LOAD")
    m=dict(schema="doastra.round2.portable.v1",status="TRAINED_FINAL_INFERENCE_ONLY_NOT_RECOVERY_CAPSULE",
           bundle_kind="cubeplace_inference",step=10000,training_contract=contract["contract_id"],
           stats_sha256=digest(json.loads((root/"STATS.json").read_text())),
           recipe_sha256=digest(json.loads((root/"RECIPE.json").read_text())),
           assets=[dict(relative_path=p.name,size_bytes=p.stat().st_size,sha256=sha(p)) for p in root.iterdir()])
    m["contract_id"]=digest(m);atomic(root/"manifest.json",m)
    archive=tmp_path/"fixture.tar"
    with tarfile.open(archive,"x") as tf:
        for p in root.iterdir():tf.add(p,arcname=p.name,recursive=False)
    return archive


def test_hash_bound_new_directory_import_and_no_overwrite(tmp_path,monkeypatch):
    archive=bundle(tmp_path)
    dest=tmp_path/"imported"
    monkeypatch.setattr(sys,"argv",["fixture","--archive",str(archive),"--sha256",sha(archive),"--destination",str(dest)])
    module().main()
    receipt=json.loads((dest/"LOCAL_IMPORT_RECEIPT.json").read_text())
    assert receipt["optimizer_downloaded"] is False
    assert receipt["closed_loop_evaluation"] is False
    with pytest.raises(FileExistsError):module().main()


def test_matching_step_cannot_promote_failed_training_to_inference_ready(tmp_path,monkeypatch):
    archive=bundle(tmp_path,status="FAILED")
    dest=tmp_path/"imported"
    monkeypatch.setattr(sys,"argv",["fixture","--archive",str(archive),"--sha256",sha(archive),"--destination",str(dest)])
    with pytest.raises(ValueError,match="binding differs"):module().main()
    assert not (dest/"LOCAL_IMPORT_RECEIPT.json").exists()


def test_safetensors_mapping_type_does_not_hide_or_fabricate_tensor_drift(tmp_path):
    import torch
    from safetensors.torch import save_file,load_file
    from portable_unit.state import fingerprint
    policy=torch.nn.Linear(2,4)
    original=policy.state_dict()
    path=tmp_path/"weights.safetensors"
    save_file({k:v.clone().contiguous() for k,v in original.items()},str(path))
    actual=load_file(str(path))
    assert fingerprint(type(original)(actual))==fingerprint(original)
    actual["weight"][0,0]+=1
    assert fingerprint(type(original)(actual))!=fingerprint(original)
