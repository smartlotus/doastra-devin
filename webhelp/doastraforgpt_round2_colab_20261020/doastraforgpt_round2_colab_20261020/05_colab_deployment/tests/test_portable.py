"""Local engineering tests. None of these is a Colab/ACT qualification."""
import ast
import io
import json
from pathlib import Path
import tarfile
import numpy as np
import pytest
from portable_unit import manifest as m
from portable_unit import checkpoint_store as cs


def sealed(root, files):
    for name, data in files.items():
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    value=dict(schema=m.SCHEMA,status="SOURCE_ONLY",assets=[
        dict(relative_path=name,size_bytes=len(data),sha256=m.sha(root/name)) for name,data in files.items()])
    value["contract_id"]=m.digest(value)
    m.atomic(root/"manifest.json",value)
    return value


def archive(root, target):
    with tarfile.open(target,"w") as tf:
        for p in root.rglob("*"):
            if p.is_file():tf.add(p,arcname=p.relative_to(root).as_posix())
    return target


def test_valid_stage_and_immutable_destination(tmp_path):
    source=tmp_path/"src";source.mkdir();sealed(source,{"a.txt":b"payload"})
    tar=archive(source,tmp_path/"a.tar")
    out=tmp_path/"out";m.stage(tar,m.sha(tar),out)
    assert m.verify(out)["assets"][0]["sha256"]==m.sha(out/"a.txt")
    with pytest.raises(FileExistsError):m.stage(tar,m.sha(tar),out)
    (out/"a.txt").write_text("drift")
    with pytest.raises(ValueError):m.verify(out)


@pytest.mark.parametrize("name,kind",[
    ("../escape",tarfile.REGTYPE),("/absolute",tarfile.REGTYPE),
    ("C:/absolute",tarfile.REGTYPE),("link",tarfile.SYMTYPE),
    ("hard",tarfile.LNKTYPE),("fifo",tarfile.FIFOTYPE)])
def test_malicious_archive_rejected_before_output(tmp_path,name,kind):
    path=tmp_path/"bad.tar"
    with tarfile.open(path,"w") as tf:
        info=tarfile.TarInfo(name);info.type=kind;info.linkname="outside"
        tf.addfile(info)
    with pytest.raises(ValueError):m.stage(path,m.sha(path),tmp_path/"out")
    assert not (tmp_path/"out").exists()


def test_archive_bounds_duplicates_hash(tmp_path):
    path=tmp_path/"dup.tar"
    with tarfile.open(path,"w") as tf:
        for i in range(2):tf.addfile(tarfile.TarInfo("a"))
    with pytest.raises(ValueError):m.stage(path,m.sha(path),tmp_path/"out")
    with pytest.raises(ValueError):m.stage(path,"0"*64,tmp_path/"out")
    source=tmp_path/"source";source.mkdir();sealed(source,{"p":b"12345"})
    path=archive(source,tmp_path/"ok.tar")
    with pytest.raises(ValueError):m.stage(path,m.sha(path),tmp_path/"bounded",max_bytes=1)


def test_checkpoint_readback_identity_and_corrupt_fallback(tmp_path):
    local=tmp_path/"local.pt";local.write_bytes(b"first")
    drive=tmp_path/"drive"
    first=cs.commit(local,drive,dict(step=1,identity="abc"))
    local.write_bytes(b"second")
    second=cs.commit(local,drive,dict(step=2,identity="abc"),str(first))
    r,obj=cs.validate(second,"abc");obj.write_bytes(b"broken")
    selected,_,_,bad=cs.latest_valid(drive,"abc")
    assert selected==first and len(bad)==1
    with pytest.raises(ValueError):cs.validate(first,"different")
    receipt=m.read(first);receipt["object"]="../local.pt";m.atomic(first,receipt,replace=True)
    with pytest.raises(ValueError):cs.validate(first,"abc")


def test_retention_has_two_generations_and_initial(tmp_path):
    p=tmp_path/"local";p.write_bytes(b"state")
    drive=tmp_path/"drive"
    for step in (0,1,2,3):cs.commit(p,drive,dict(step=step,identity="abc"))
    retired=cs.prune(drive,"abc")
    assert len(retired)==1
    assert sorted(m.read(p)["step"] for p in drive.glob("*.COMMITTED.json"))==[0,2,3]
    assert p.exists()


def test_copy_corruption_never_committed(tmp_path,monkeypatch):
    p=tmp_path/"local";p.write_bytes(b"correct")
    def corrupt(src,dst,*args):dst.write(b"bad")
    monkeypatch.setattr(cs.shutil,"copyfileobj",corrupt)
    with pytest.raises(ValueError):cs.commit(p,tmp_path/"drive",dict(step=0,identity="abc"))
    assert not list((tmp_path/"drive").glob("*.COMMITTED.json"))


def test_sampler_matches_original_and_restores():
    from portable_unit.dataset_adapter import Sampler
    source=Path(__file__).resolve().parents[6]/"research/p3a_data_scale/data.py"
    # Locate the actual repository by its entrypoint, without importing its runtime.
    root=next(p for p in Path(__file__).resolve().parents if (p/"research/p3a_data_scale/data.py").is_file())
    text=(root/"research/p3a_data_scale/data.py").read_text(encoding="utf-8-sig")
    tree=ast.parse(text)
    selected=next(ast.get_source_segment(text,n) for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Sampler")
    import copy
    namespace=dict(np=np,copy=copy,CONDITIONS=("home","target_x_p030"));exec(selected,namespace)
    rows=[dict(condition=c,steps=10+i) for i,c in enumerate(("home","target_x_p030")*12)]
    a,b=Sampler(rows,7101),namespace["Sampler"](rows,7101)
    assert a.draw(100)==b.draw(100)
    state=a.state();expected=a.draw(25);assert expected==b.draw(25);a.restore(state)
    assert expected==a.draw(25)
    assert m.digest(a.state())==m.digest(b.state())


def test_padding_and_single_normalization(tmp_path):
    from portable_unit.dataset_adapter import Dataset
    n=2
    folder=tmp_path/"ep";folder.mkdir()
    data={"cam_top":np.full((n+1,224,224,3),255,np.uint8),
          "cam_side":np.zeros((n+1,224,224,3),np.uint8),
          "joint_state":np.array([[2]*5,[4]*5,[6]*5],np.float32),
          "action_xy":np.array([[.1,.2],[.3,.4]],np.float32)}
    refs={}
    for k,v in data.items():np.save(folder/(k+".npy"),v);refs[k]="ep/"+k+".npy"
    stats=dict(state=dict(mean=[1]*5,std=[2]*5),action=dict(mean=[.1,.2],std=[.1,.2]),
               images=dict(mean=[.485,.456,.406],std=[.229,.224,.225]))
    ds=Dataset(tmp_path,dict(stats=stats,episodes=[dict(id="a",steps=n,arrays=refs)]),["a"])
    batch=ds.batch_numpy([(0,1)])
    assert batch["action"].shape==(1,16,2)
    assert batch["action_is_pad"][0].tolist()==[False]+[True]*15
    np.testing.assert_allclose(batch["observation.state"][0],[1.5]*5)
    np.testing.assert_allclose(batch["action"][0,0],[2,1],rtol=1e-6)
    with pytest.raises(ValueError):ds.batch_numpy([(0,2)])
    assert isinstance(ds.arrays[0]["cam_top"],np.memmap)


def test_full_cpu_optimizer_capsule_continuation(tmp_path):
    import torch,random
    from portable_unit import state
    from portable_unit.dataset_adapter import Sampler
    torch.manual_seed(4);random.seed(4);np.random.seed(4)
    model=torch.nn.Linear(2,1)
    opt=torch.optim.AdamW(model.parameters(),lr=.01)
    scheduler=torch.optim.lr_scheduler.StepLR(opt,1,.9)
    sampler=Sampler([dict(condition="home",steps=3),dict(condition="target_x_p030",steps=4)],7)
    def update():
        opt.zero_grad()
        draws=sampler.draw(4)
        x=torch.tensor(draws,dtype=torch.float32)
        loss=(model(x)+torch.rand(4,1)).square().mean()
        loss.backward();opt.step();scheduler.step()
        return float(loss.detach())
    update()
    path=state.save(tmp_path/"cp.pt",state.payload(1,model,opt,scheduler,sampler,"id",1.,{"test":"CPU"}))
    expected_loss=update()
    expected=state.payload(2,model,opt,scheduler,sampler,"id",0.,{"test":"CPU"})
    value=torch.load(path,map_location="cpu",weights_only=False)
    state.restore(value,model,opt,scheduler,sampler,"id",{"test":"CPU"})
    assert update()==expected_loss
    actual=state.payload(2,model,opt,scheduler,sampler,"id",0.,{"test":"CPU"})
    for k in ("model","optimizer","scheduler","sampler","rng"):
        assert state.fingerprint(actual[k])==state.fingerprint(expected[k])
    with pytest.raises(ValueError):state.restore(value,model,opt,scheduler,sampler,"other",{"test":"CPU"})
    with pytest.raises(ValueError):state.restore(value,model,opt,scheduler,sampler,"id",{"test":"GPU"})


def test_budget_requires_real_finite_numbers():
    from portable_unit.environment import budget_check
    with pytest.raises((ValueError,KeyError)):budget_check({},6,5000)
    budget=dict(cu_available_observed=100,cu_per_hour_observed=2,seconds_per_update_observed=.1,
                prep_io_qualification_hours=.2,max_cu=50,max_wall_seconds_per_model=3600)
    assert budget_check(budget,6,5000)["estimate_cu"]<50
    budget["cu_per_hour_observed"]=float("nan")
    with pytest.raises(ValueError):budget_check(budget,6,5000)


def test_preserved_act_functions_match_authoritative_source():
    b=Path(__file__).resolve().parents[1]
    root=next(p for p in b.parents if (p/"research/short01_act_model_20261017.py").is_file())
    old=ast.parse((root/"research/short01_act_model_20261017.py").read_text(encoding="utf-8-sig"))
    new=ast.parse((b/"portable_unit/vendor_act.py").read_text(encoding="utf8"))
    for name in ("optimizer_and_scheduler","update","rng_state","restore_rng","tensor_digest"):
        a=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name==name)
        z=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name==name)
        assert ast.dump(a,include_attributes=False)==ast.dump(z,include_attributes=False)


def test_generated_notebook_and_delivered_source_match(tmp_path):
    b=Path(__file__).resolve().parents[1]
    j=m.read(b/"COLAB_TRAINING_UNITS.ipynb")
    for i,c in enumerate(j["cells"]):
        if c["cell_type"]=="code":ast.parse("".join(c["source"]),filename=str(i))
    record=m.read(b/"DELIVERY_BUILD.json")
    tar=b/"ready_to_upload"/record["source_archive"]
    m.stage(tar,record["sha256"],tmp_path/"stage")
    for p in (b/"portable_unit").glob("*.py"):
        assert (tmp_path/"stage/portable_unit"/p.name).read_bytes()==p.read_bytes()


def test_worker_two_process_cpu_fixture(tmp_path):
    """Actual independent processes, synthetic CPU model: control-path evidence only."""
    import subprocess,sys
    b=Path(__file__).resolve().parents[1]
    fixture=Path(__file__).parent/"worker_cpu_fixture.py"
    run=tmp_path/"run";root=tmp_path/"input";root.mkdir()
    m.atomic(root/"manifest.json",dict(note="synthetic fixture, not scientific input"))
    for mode in ("qualify-start","qualify-resume"):
        out=subprocess.run([sys.executable,"-B",str(fixture),str(root),str(run),mode],
                           cwd=b,capture_output=True,text=True,timeout=45)
        assert out.returncode==0,out.stdout+"\n"+out.stderr
    assert m.read(run/"QUALIFICATION.json")["status"]=="PASS"
    assert m.read(run/"QUALIFICATION.json")["actual_optimizer_updates"]==3
    assert not (run/"OWNER.json").exists()
    assert m.read(run/"TERMINAL.json")["terminal_kind"]=="QUALIFICATION_COMPLETE"
    repeat=subprocess.run([sys.executable,"-B",str(fixture),str(root),str(run),"qualify-resume"],
                          cwd=b,capture_output=True,text=True,timeout=45)
    assert repeat.returncode!=0


def test_linux_wheel_lock_is_hash_pinned(tmp_path):
    import zipfile
    from portable_unit.environment_setup import freeze_wheels
    wheels=tmp_path/"wheels";wheels.mkdir()
    path=wheels/"demo-1.2.3-py3-none-any.whl"
    with zipfile.ZipFile(path,"w") as z:
        z.writestr("demo-1.2.3.dist-info/METADATA","Metadata-Version: 2.1\nName: demo\nVersion: 1.2.3\n")
    record=freeze_wheels(wheels,tmp_path)
    assert record["versions"]["demo"]["version"]=="1.2.3"
    assert (tmp_path/"linux_requirements.lock").read_text()=="demo==1.2.3 --hash=sha256:"+m.sha(path)+"\n"
    assert m.verify(tmp_path)["contract_id"]==record["contract_id"]


def test_environment_payload_and_notebook(tmp_path):
    import zipfile,csv,base64,hashlib
    b=Path(__file__).resolve().parents[1]
    r=m.read(b/"ENVIRONMENT_PAYLOAD.json")
    path=b/"ready_to_upload"/r["archive"]
    m.stage(path,r["sha256"],tmp_path/"payload")
    manifest=m.verify(tmp_path/"payload")
    expected=m.read(tmp_path/"payload/lerobot_source_hashes.json")
    with zipfile.ZipFile(tmp_path/"payload"/manifest["lerobot_wheel"]) as z:
        assert any(".dist-info/licenses/" in n for n in z.namelist())
        for name,h in expected.items():
            assert hashlib.sha256(z.read("lerobot/"+name)).hexdigest()==h
        lines=z.read("lerobot-0.4.4.dist-info/RECORD").decode()
        for name,h,size in csv.reader(io.StringIO(lines)):
            if h:
                data=z.read(name)
                assert len(data)==int(size)
                assert "sha256="+base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()==h
    j=m.read(b/"COLAB_ENV_SETUP.ipynb")
    for i,c in enumerate(j["cells"]):
        if c["cell_type"]=="code":ast.parse("".join(c["source"]),filename=str(i))
    assert not r["contains_training_data"] and not r["contains_weights"]


def test_fresh_run_rejects_checkpoint_and_resume_rejects_other_run(tmp_path):
    from portable_unit.train_worker import run
    with pytest.raises(ValueError,match="Fresh run"):
        run(tmp_path,tmp_path/"new","train","x",checkpoint=tmp_path/"old.pt")
    with pytest.raises(ValueError,match="explicit run"):
        run(tmp_path,tmp_path/"new","resume","x",checkpoint=tmp_path/"other/g.COMMITTED.json")



