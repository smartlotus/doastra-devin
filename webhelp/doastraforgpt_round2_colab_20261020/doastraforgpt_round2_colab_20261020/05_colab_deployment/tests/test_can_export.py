"""Real archive transfer of synthetic Can arrays; never native qualification."""
import importlib.util
import json
from pathlib import Path
import os
import subprocess
import sys
import pytest
from can_unit.export import build
from portable_unit.manifest import atomic,stage,sha,read,digest

BASE=Path(__file__).resolve().parents[1]


def synthetic(source):
    spec=importlib.util.spec_from_file_location("can_data_fixture_for_export",Path(__file__).with_name("test_can_data.py"))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.fixture(source)


def test_current_real_unqualified_data_never_creates_export(tmp_path):
    output=tmp_path/"cannot_export"
    with pytest.raises(ValueError,match="UNQUALIFIED"):
        build(BASE/"can_r2_preparation_v1",BASE/"can_r2_preparation_v1/DATA_CONTRACT.json",output)
    assert not output.exists() and not output.with_suffix(".tar.xz").exists()


def test_whitelisted_archive_verifies_in_fresh_process_without_original_source(tmp_path):
    source=tmp_path/"source";source.mkdir()
    m=synthetic(source);contract=source/"DATA_CONTRACT.json";atomic(contract,m)
    (source/"credentials_PRIVATE_DO_NOT_EXPORT.txt").write_text("synthetic exclusion sentinel")
    (source/"raw_state_DO_NOT_EXPORT.npy").write_bytes(b"synthetic forbidden source")
    output=tmp_path/"export"
    receipt=build(source,contract,output)
    staged=tmp_path/"staged"
    stage(receipt["archive"],receipt["sha256"],staged,max_bytes=16*1024**2,max_members=1000)
    assert not (staged/"credentials_PRIVATE_DO_NOT_EXPORT.txt").exists()
    assert not (staged/"raw_state_DO_NOT_EXPORT.npy").exists()
    assert read(staged/"can_data_contract.json")==m
    # Corrupt the synthetic original after staging; the exported copy must be
    # self-contained and independent of any original input location.
    (source/"qualification.json").write_text("{}")
    env=dict(os.environ,PYTHONPATH=str(staged),PYTHONDONTWRITEBYTECODE="1")
    probe="import json; from pathlib import Path; from can_unit.export import verify_bundle; from can_unit.dataset import Dataset; from portable_unit.manifest import read; r=Path('.'); proof=verify_bundle(r); m=read(r/'can_data_contract.json'); ds=Dataset(r,m,horizon=5); x=ds.batch_numpy([(0,0)]); assert x['action'].shape==(1,5,7); print(json.dumps(proof))"
    result=subprocess.run([sys.executable,"-B","-c",probe],cwd=staged,env=env,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    verification=json.loads(result.stdout)
    assert verification["formal_training_ready"] is False
    assert verification["native_calls"]==0 and verification["episodes"]==200
    # Refuse rerunning into an existing immutable export.
    with pytest.raises(FileExistsError):build(source,contract,output)
    # A changed staged feature must fail before it reaches model construction.
    item=m["episodes"][0]["files"]["action"]
    with (staged/item["path"]).open("ab") as f:f.write(b"tamper")
    bad=subprocess.run([sys.executable,"-B","-c",probe],cwd=staged,env=env,capture_output=True,text=True,timeout=30)
    assert bad.returncode!=0 and "changed asset" in bad.stderr


def test_feature_path_cannot_collide_with_exported_source(tmp_path):
    source=tmp_path/"source";source.mkdir()
    m=synthetic(source)
    row=m["episodes"][0];old=row["files"]["proprio"]
    target=source/"can_unit/hidden.npy";target.parent.mkdir()
    target.write_bytes((source/old["path"]).read_bytes())
    row["files"]["proprio"]=dict(old,path="can_unit/hidden.npy")
    m["contract_id"]=digest({k:v for k,v in m.items() if k!="contract_id"})
    contract=source/"DATA_CONTRACT.json";atomic(contract,m)
    output=tmp_path/"export"
    with pytest.raises(ValueError,match="collides"):
        build(source,contract,output)
    assert not output.exists()
