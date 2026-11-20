"""CubePlace adapter checks; no GPU/model/physics execution."""
from copy import deepcopy
from pathlib import Path
import ast
import json
import numpy as np
import pytest
from cubeplace_unit import adapter
from cubeplace_unit import control_memory
from cubeplace_unit.model_backend import admit_cuda,SamplingStream,construct
from portable_unit.manifest import read,sha,digest

BASE=Path(__file__).resolve().parents[1]
CONTRACT=BASE/"b1_r2_preparation_v1/CONTRACT.json"


def draft():
    return read(CONTRACT)


def resign(value):
    value["contract_id"]=adapter.contract_hash(value)
    return value


def test_uncollected_dose_blocks_formal_before_model():
    m=draft()
    assert len(m["data"]["base30_ids"])==30
    assert len(m["data"]["pending"])==90
    adapter.metadata(m)
    with pytest.raises(ValueError,match="NOT_COLLECTED"):adapter.metadata(m,formal=True)
    with pytest.raises(ValueError,match="NOT_COLLECTED"):construct(m,886102)


@pytest.mark.parametrize("kind",["fit_leak","duplicate_root","duplicate_group","test_leak","future_recipe","wrong_action","missing_source","wrong_source"])
def test_contract_semantic_errors(kind):
    m=draft()
    if kind=="fit_leak":m["data"]["fit_ids"][0]=m["data"]["validation_ids"][0]
    elif kind=="duplicate_root":m["episodes"][1]["seed"]=m["episodes"][0]["seed"]
    elif kind=="duplicate_group":m["episodes"][1]["group"]=m["episodes"][0]["group"]
    elif kind=="test_leak":m["data"]["reserved_test_metadata"][0]["id"]=m["data"]["base30_ids"][0]
    elif kind=="future_recipe":m["recipe"]["control_memory"]="current_truth"
    elif kind=="wrong_action":m["recipe"]["action_steps"]=6
    elif kind=="missing_source":m["episodes"][0].pop("trace_sha256")
    elif kind=="wrong_source":m["source"]="unregistered_human"
    with pytest.raises(ValueError):adapter.metadata(resign(m))


def test_source_functions_ast_unchanged():
    source=read(BASE/"cubeplace_unit/SOURCE_MANIFEST.json")
    root=next(p for p in BASE.parents if (p/"extensions/manipulation_lab/src/manipulation_lab/dataset.py").is_file())
    for rel,h in source["sources"].items():assert sha(root/rel)==h
    pairs=[("dataset.py","vendor_data.py",("ChunkDataset","normalize","task_reference_contract")),
           ("learning.py","vendor_model.py",("model","seed_all","rng_state","restore_rng","tensor_digest"))]
    for old,new,names in pairs:
        a=ast.parse((root/"extensions/manipulation_lab/src/manipulation_lab"/old).read_text(encoding="utf-8-sig"))
        b=ast.parse((BASE/"cubeplace_unit"/new).read_text(encoding="utf-8-sig"))
        for name in names:
            x=next(n for n in a.body if getattr(n,"name",None)==name)
            y=next(n for n in b.body if getattr(n,"name",None)==name)
            assert ast.dump(x,include_attributes=False)==ast.dump(y,include_attributes=False)


def test_memory_is_strict_past_and_restorable():
    actions=np.array([[1.,0,0,1],[0,1.,0,-1],[0,0,1.,1]],np.float32)
    channels=control_memory.causal_channels(actions)
    changed=actions.copy();changed[1:]=-1
    np.testing.assert_array_equal(channels[:2],control_memory.causal_channels(changed)[:2])
    np.testing.assert_array_equal(channels[0],np.zeros(3))
    np.testing.assert_allclose(channels[1],[.08,0,0],rtol=1e-6)
    memory=control_memory.ControlMemory("executed_target_v1")
    memory.commit(actions[0]);saved=memory.state();memory.commit(actions[1]);memory.restore(saved)
    np.testing.assert_array_equal(memory.channel(),channels[1])
    with pytest.raises(ValueError):control_memory.causal_channels(np.full((2,4),np.nan))


def test_tesla_name_fixture_is_accepted_by_capability_not_name():
    result=admit_cuda(dict(available=True,device_count=1,free_bytes=2*1024**3,name="Tesla T4"))
    assert result["gpu_executed"] is False
    with pytest.raises(RuntimeError):admit_cuda(dict(available=False,device_count=0,name="NVIDIA T4"))


def test_new_sampler_matches_original_uniform_and_restores():
    m=draft();root=next(p for p in BASE.parents if (p/"extensions/manipulation_lab/datasets/c_base_v2_pool_20261001").is_dir())
    ds=adapter.dataset(root/"extensions/manipulation_lab/datasets/c_base_v2_pool_20261001",m)
    stream=SamplingStream(ds,7);rng=np.random.default_rng(8)
    assert stream.draw()==ds.sample(rng,4)
    saved=stream.state();expected=stream.draw();stream.restore(saved)
    assert stream.draw()==expected
    assert sum(stream.exposure.values())==8


def test_reserved_payload_and_expanded_dose_refused():
    m=draft()
    with pytest.raises(ValueError,match="test"):adapter.dataset(BASE,m,partition="test")
    with pytest.raises(ValueError,match="NOT_COLLECTED"):adapter.dataset(BASE,m,dose=120)


def test_current_cpu_evidence_covers_actual_batch_only():
    r=read(BASE/"b1_r2_preparation_v1/CPU_RESULT.json")
    assert r["actual_feature_files_verified"]==156 and r["actual_probe_anchors"]==9
    assert all(r["equal_batch_fields"].values())
    assert r["optimizer_updates"]==r["model_constructions"]==r["physics"]==r["renders"]==0
    assert r["cloud_execution"]=="NOT_RUN"


def test_cloud_worker_two_process_cpu_fixture(tmp_path):
    import subprocess,sys
    fixture=BASE/"tests/b1_worker_cpu_fixture.py";root=tmp_path/"payload";root.mkdir();run=tmp_path/"run"
    for mode in ("qualify-start","qualify-resume"):
        result=subprocess.run([sys.executable,"-B",str(fixture),str(root),str(run),mode],
                              cwd=BASE,capture_output=True,text=True,timeout=45)
        assert result.returncode==0,result.stdout+"\n"+result.stderr
    r=read(run/"QUALIFICATION.json")
    assert r["status"]=="PASS" and r["actual_optimizer_updates"]==3 and r["formal_optimizer_updates"]==0
    assert all(r["checks"].values()) and r["profile"]["gpu_executed"] is False
    assert not (run/"OWNER.json").exists()
    assert not list((root/"local_checkpoints").rglob("*.pt"))
    result=subprocess.run([sys.executable,"-B",str(fixture),str(root),str(run),"qualify-resume"],
                          cwd=BASE,capture_output=True,text=True,timeout=45)
    assert result.returncode!=0


def test_cubeplace_state_restores_stats_and_no_scheduler(tmp_path):
    import torch,random
    from cubeplace_unit import worker
    from cubeplace_unit.model_backend import SamplingStream,capsule
    from portable_unit import state
    class Data:
        rows=[dict(id="a",frames=3)]
        def sample(self,rng,count,return_trace=False):
            indices=[(0,int(rng.integers(3))) for _ in range(count)]
            return indices,[dict(episode_id="a",episode_index=0,start_frame=t,branch="uniform") for e,t in indices]
    torch.manual_seed(4);random.seed(4);np.random.seed(4)
    model=torch.nn.Linear(2,4);opt=torch.optim.AdamW(model.parameters(),lr=.01);stream=SamplingStream(Data(),4)
    def update():
        opt.zero_grad();x=torch.tensor(stream.draw(),dtype=torch.float32)
        loss=(model(x)+torch.rand(4,4)).square().mean();loss.backward();opt.step()
        return float(loss.detach())
    update();stats={"source":"base30_only"};value=capsule(1,model,opt,stream,"id",1.,{"CPU":True},stats)
    path=state.save(tmp_path/"capsule.pt",value)
    loss=update();expected=capsule(2,model,opt,stream,"id",2.,{"CPU":True},stats)
    value=torch.load(path,map_location="cpu",weights_only=False)
    worker.restore(value,model,opt,stream,"id",{"CPU":True},stats)
    assert update()==loss
    actual=capsule(2,model,opt,stream,"id",2.,{"CPU":True},stats)
    for k in ("model","optimizer","sampler","rng"):assert state.fingerprint(actual[k])==state.fingerprint(expected[k])
    with pytest.raises(ValueError):worker.restore(value,model,opt,stream,"id",{"CPU":True},{"source":"other"})


def test_fresh_cubeplace_worker_cannot_import_checkpoint(tmp_path):
    from cubeplace_unit.worker import work
    with pytest.raises(ValueError,match="Fresh work"):work(tmp_path,tmp_path/"run","train",checkpoint=tmp_path/"old.pt")


