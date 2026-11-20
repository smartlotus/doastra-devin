"""Synthetic tensor/receipt tests; no Can physics, RGB reconstruction or ACT."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from portable_unit.manifest import read,atomic,sha,digest
from can_unit.contract import selection,check,RAW_SHA
from can_unit.prepare import masks_from_dump
from can_unit.dataset import Dataset,verify_visual,fit_base45

BASE=Path(__file__).resolve().parents[1]


def resign(m):
    m["contract_id"]=digest({k:v for k,v in m.items() if k!="contract_id"})
    return m


def original():
    return read(BASE/"can_r2_preparation_v1/DATA_CONTRACT.json")


def fixture(tmp_path):
    m=original()
    m["status"]="LEGAL_VISUAL_DATA_ADMITTED_NOT_TRAINING_QUALIFIED"
    q=dict(status="PASS_LEGAL_RGB_PROPRIO_ACTION_ALIGNMENT",raw_source_sha256=RAW_SHA,
           platform_id="SYNTHETIC_FIXTURE_NOT_NATIVE",environment_id="SYNTHETIC_NOT_CAN")
    for key in ("q_extraction_sha256","camera_semantics_sha256","action_semantics_sha256",
                "state_action_alignment_sha256","initial_state_split_audit_sha256"):
        q[key]=digest(dict(fixture=key))
    atomic(tmp_path/"qualification.json",q)
    m["qualification"]=dict(q,receipt_path="qualification.json",receipt_sha256=sha(tmp_path/"qualification.json"))
    m["observations"]=dict(timing="obs_t_before_action_t",includes_terminal_observation=True,
        proprio_dim=3,proprio_source="robot_proprio",cameras=["agentview"],image_shape=[2,2,3])
    m["action_semantics"]=dict(dim=7,control_hz=20,adapter_qualified=True,
        ordered_components=["fixture_"+str(i) for i in range(7)],reference_frame="fixture_world",
        scale=[1]*7,gripper_sign="FIXTURE_ONLY",delta_or_absolute="fixture_delta")
    m["normalization"]=dict(fit_ids=m["data"]["base45_ids"],mode=dict(proprio="NONE",action="NONE"),
        stats=dict(proprio=None,action=None),image_mean=[0,0,0],image_std=[1,1,1],std_floor=.001)
    m["normalization"]["stats_sha256"]=digest(m["normalization"]["stats"])
    # Reuse identical tiny arrays for equal source lengths in this fixture only.
    # No claim of original data independence follows from synthetic arrays.
    cache={}
    for row in m["episodes"]:
        n=row["actions"]
        if n not in cache:
            arrays=dict(proprio=np.arange((n+1)*3,dtype=np.float32).reshape(n+1,3),
                action=np.linspace(-.8,.8,n*7,dtype=np.float32).reshape(n,7),
                **{"rgb/agentview":np.full((n+1,2,2,3),128,dtype=np.uint8)})
            cache[n]={}
            for key,value in arrays.items():
                name=f"n{n}_"+key.replace("/","_")+".npy"
                np.save(tmp_path/name,value,allow_pickle=False)
                cache[n][key]=dict(path=name,bytes=(tmp_path/name).stat().st_size,sha256=sha(tmp_path/name))
        row["files"]=deepcopy(cache[n])
    return resign(m)


def test_real_preparation_remains_unqualified_and_counts_complete(tmp_path):
    m=original();byid=check(m)
    assert len(byid)==200 and sum(r["actions"] for r in byid.values())==23207
    assert len(m["data"]["fit_ids"])==45
    with pytest.raises(ValueError,match="UNQUALIFIED"):Dataset(tmp_path,m,horizon=16)


def test_hash_selection_ignores_train_listing_order_and_never_selects_valid():
    d=original()["data"]
    expected=selection(d["large180_ids"],d["validation_ids"])
    actual=selection(list(reversed(d["large180_ids"])),d["validation_ids"])
    assert expected==actual
    assert not set(actual["fit_ids"])&set(d["validation_ids"])
    with pytest.raises(ValueError):selection(d["large180_ids"]+[d["large180_ids"][0]],d["validation_ids"])


def test_actual_h5dump_parser_matches_frozen_source_masks():
    m=original()
    dump=(BASE/"can_r2_preparation_v1/CURRENT_MASKS_H5DUMP.txt").read_text()
    masks=masks_from_dump(dump)
    assert set(masks["train"])==set(m["data"]["large180_ids"])
    assert masks["valid"]==m["data"]["validation_ids"]
    with pytest.raises(ValueError):masks_from_dump(dump.replace('DATASET "/mask/train"','DATASET "/mask/other"'))


def test_lazy_batch_preserves7d_action_terminal_padding_and_observation_time(tmp_path):
    m=fixture(tmp_path);ds=Dataset(tmp_path,m,dose=45,horizon=4)
    assert isinstance(ds.arrays[0]["rgb/agentview"],np.memmap)
    n=ds.rows[0]["actions"]
    batch=ds.batch_numpy([(0,n-1)])
    assert batch["action"].shape==(1,4,7)
    assert batch["action_is_pad"].tolist()==[[False,True,True,True]]
    np.testing.assert_array_equal(batch["action"][0],np.repeat(ds.arrays[0]["action"][-1:],4,axis=0))
    np.testing.assert_array_equal(batch["observation.state"][0],ds.arrays[0]["proprio"][n-1])
    np.testing.assert_allclose(batch["observation.images.agentview"],128/255.)
    with pytest.raises(ValueError,match="Terminal"):ds.batch_numpy([(0,n)])


def test_receipt_missing_or_changed_blocks_dataset_before_array_reads(tmp_path):
    m=fixture(tmp_path)
    (tmp_path/"qualification.json").write_text('{}')
    with pytest.raises(ValueError,match="receipt changed"):Dataset(tmp_path,m,horizon=4)


@pytest.mark.parametrize("corruption",["raw71","extra_hidden_feature","validation_fit","action_order","nan_action"])
def test_unsafe_features_or_fit_semantics_rejected(tmp_path,corruption):
    m=fixture(tmp_path)
    if corruption=="raw71":m["observations"]["proprio_dim"]=71
    elif corruption=="extra_hidden_feature":m["episodes"][0]["files"]["simulator_state"]={}
    elif corruption=="validation_fit":m["normalization"]["fit_ids"]=m["data"]["validation_ids"]
    elif corruption=="action_order":m["action_semantics"]["ordered_components"]=["same"]*7
    else:
        row=next(r for r in m["episodes"] if r["id"]==m["data"]["base45_ids"][0])
        item=row["files"]["action"];path=tmp_path/item["path"]
        a=np.load(path);a[0,0]=np.nan;np.save(path,a)
        for r in m["episodes"]:
            if r["files"]["action"]["path"]==item["path"]:r["files"]["action"]["sha256"]=sha(path)
    resign(m)
    with pytest.raises(ValueError):
        # verify_visual covers every asset even if the changed row isn't base45.
        verify_visual(tmp_path,m)


def test_stats_exclude_terminal_rows_and_validation_sources(tmp_path):
    m=fixture(tmp_path)
    actual=fit_base45(tmp_path,m)
    rows={r["id"]:r for r in m["episodes"]}
    expected=np.concatenate([np.load(tmp_path/rows[i]["files"]["proprio"]["path"])[:rows[i]["actions"]]
                             for i in m["data"]["fit_ids"]]).astype(np.float64)
    np.testing.assert_array_equal(actual["proprio"]["mean"],expected.mean(0))
    assert actual["proprio"]["rows"]==5197


def test_mean_std_is_fitted_once_from_base45_for_both_doses(tmp_path):
    m=fixture(tmp_path)
    stats=fit_base45(tmp_path,m)
    norm=m["normalization"]
    norm["mode"]=dict(proprio="MEAN_STD",action="MEAN_STD")
    norm["stats"]={k:{f:v for f,v in s.items() if f!="rows"} for k,s in stats.items()}
    norm["stats_sha256"]=digest(norm["stats"]);resign(m)
    small=Dataset(tmp_path,m,dose=45,horizon=3)
    large=Dataset(tmp_path,m,dose=180,horizon=3)
    assert small.rows[0]["id"]==large.rows[0]["id"]
    for key,value in small.batch_numpy([(0,0)]).items():
        np.testing.assert_array_equal(value,large.batch_numpy([(0,0)])[key])
    norm["stats"]["action"]["mean"][0]+=.1
    norm["stats_sha256"]=digest(norm["stats"]);resign(m)
    with pytest.raises(ValueError,match="base45 only"):Dataset(tmp_path,m,dose=180,horizon=3)
