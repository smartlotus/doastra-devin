"""Retain committed generations and refuse capacity exhaustion without deleting evidence."""
from pathlib import Path
import ast
import pytest
from portable_unit import checkpoint_store as store
from portable_unit.manifest import sha

BASE=Path(__file__).resolve().parents[1]


def test_all_new_generations_remain_verified_with_frozen_capacity(tmp_path):
    local=tmp_path/"local";local.mkdir()
    run=tmp_path/"drive_run";run.mkdir()
    budget=dict(min_free_bytes=1,checkpoint_reserve_bytes=1024,max_output_bytes=1024**2)
    receipts=[]
    for step in (0,250,500,750):
        store.capacity_check(local,run,budget)
        source=local/(str(step)+".pt");source.write_bytes(bytes([step%256])*64)
        receipt=store.commit(source,run/"checkpoints",dict(identity="fixture",step=step),str(receipts[-1]) if receipts else None)
        receipts.append(receipt)
    assert len(list((run/"checkpoints").glob("*.COMMITTED.json")))==4
    assert not list((run/"checkpoints").glob("*.RETIRED.json"))
    for receipt in receipts:
        r,obj=store.validate(receipt,"fixture")
        assert sha(obj)==r["sha256"]
        assert r["verification_level"]=="DESTINATION_FILESYSTEM_SIZE_AND_SHA256_READBACK"
    before={p.name:sha(p) for p in (run/"checkpoints").iterdir()}
    # Exhausted output budget never frees earlier generations to squeeze in a new one.
    budget["max_output_bytes"]=1024
    with pytest.raises(RuntimeError,match="no checkpoint is deleted"):
        store.capacity_check(local,run,budget)
    assert before=={p.name:sha(p) for p in (run/"checkpoints").iterdir()}


def test_absent_or_unrealistic_storage_contract_cannot_admit_save(tmp_path):
    with pytest.raises(ValueError,match="Freeze positive integer"):
        store.capacity_check(tmp_path,tmp_path,{})
    with pytest.raises(ValueError,match="reserve exceeds"):
        store.capacity_check(tmp_path,tmp_path,dict(checkpoint_reserve_bytes=10,max_output_bytes=9,min_free_bytes=1))


def test_new_worker_save_routes_never_call_legacy_cloud_pruning():
    # The historical prune utility and immutable old bundles remain available
    # for their frozen policies. New worker code must not accidentally invoke it.
    for relative in ("portable_unit/train_worker.py","cubeplace_unit/worker.py"):
        tree=ast.parse((BASE/relative).read_text(encoding="utf8"))
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
        assert not any((isinstance(c.func,ast.Name) and c.func.id=="prune") or
                       (isinstance(c.func,ast.Attribute) and c.func.attr=="prune") for c in calls)
        assert any((isinstance(c.func,ast.Name) and c.func.id=="capacity_check") or
                   (isinstance(c.func,ast.Attribute) and c.func.attr=="capacity_check") for c in calls)
