"""CPU-only fake environment, atomic storage, accounting and launch refusal."""
import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from research.synchronized_visual_capture import config, storage, worker, control
from research.synchronized_visual_capture.ledger import Ledger,Paused,Exhausted,UnknownWork
from research.synchronized_visual_capture.replay import new_capture,advance_chunk,JOINTS
from research.skill_recovery import common


def cfg():
    return dict(digest="b"*64,source_contract_digest="a"*64,cases=[dict(key="fixture",cut_step=300,controls=8)],
                caps=dict(controls=8,substeps=400,rendered_pairs=12,native_restores=4,backend_initializations=4),
                case_controls={"fixture":8},seconds_cap=1200,parity_atol=1e-10,truth_atol=1e-8,
                camera_health=dict(min_std_uint8=0,max_zero_fraction=1))


class Env:
    def __init__(self,total=8,cut=300):
        self.current_step=cut;self.cut=cut;self.total=total;self.i=0
    def frame(self,i):
        return dict(cam_top=np.full((224,224,3),i+1,np.uint8),
                    cam_side=np.full((224,224,3),i+2,np.uint8),**{k:float(i) for k in JOINTS})
    def native(self): return np.full(130,self.i,np.float64)
    def truth(self):
        return dict(block_xy=np.array([.2,.01]),target_xy=np.array([.2,.01]),
                    joint_state=np.full(5,self.i),dxy=0.,yaw_error_deg=0. if self.i==self.total else 30.,
                    mocap_xy=np.array([.2,.01],np.float32).astype(np.float64))
    def step(self,action):
        self.i+=1;self.current_step+=1
        return self.frame(self.i),0.,self.i==self.total,False,{}


def packet(env):
    blob=json.dumps(dict(i=env.i,total=env.total,cut=env.cut)).encode()
    return dict(integration=env.native(),native_data_bytes=blob,native_data_sha256=hashlib.sha256(blob).hexdigest(),
                body_pos=np.zeros((2,3)),body_quat=np.zeros((2,4)),current_step=env.current_step,
                absolute_horizon=1000,target_xy=np.array([.2,.01]),rng={},
                window=[env.frame(env.i-1),env.frame(env.i)],input_sha256=worker.native.arrays_digest(
                    worker.native.query_data([env.frame(env.i-1),env.frame(env.i)])))


def reference(total=8,cut=300):
    e=Env(total,cut);rows=[]
    for i in range(total+1):
        e.i=i;rows.append(e.truth())
    return dict(action_xy=np.full((total,2),[.2,.01],np.float32),
                integration=np.stack([np.full(130,i) for i in range(total+1)]),
                **{k:np.asarray([x[k] for x in rows]) for k in rows[0]})


def test_pending_physics_never_reexecutes_without_complete_matching_checkpoint(tmp_path):
    c=cfg();l=Ledger(tmp_path,c);l.begin("fixture",0);l.control()
    l.close()
    again=Ledger(tmp_path,c)
    with pytest.raises(UnknownWork):again.reconcile(lambda key:0)
    assert again.state["used"]["controls"]==1
    assert again.state["pending"]["attempted"]==1
    again.reconcile(lambda key:1)
    assert again.state["committed"]["fixture"]==1 and again.state["pending"] is None


def test_budget_is_cumulative_and_restore_reservations_bounded(tmp_path):
    c=cfg();l=Ledger(tmp_path,c)
    for _ in range(4):l.reserve(native_restores=1)
    with pytest.raises(Exhausted):l.reserve(native_restores=1)
    l.close()
    assert Ledger(tmp_path,c).state["used"]["native_restores"]==4


def test_clean_pause_wait_excluded_crash_gap_charged(tmp_path):
    c=cfg();clock=[0.];wall=[100.]
    l=Ledger(tmp_path,c,clock=lambda:clock[0],wall=lambda:wall[0])
    clock[0]=4.;wall[0]=104.;l.close()
    wall[0]=1000.;clock[0]=5.
    l2=Ledger(tmp_path,c,clock=lambda:clock[0],wall=lambda:wall[0])
    assert l2.state["spent_seconds"]==4.
    clock[0]=6.;wall[0]=1001.;l2.save()
    # Simulated crash: session left open. Downtime billed conservatively.
    wall[0]=1011.;clock[0]=7.
    l3=Ledger(tmp_path,c,clock=lambda:clock[0],wall=lambda:wall[0])
    assert l3.state["spent_seconds"]==15.


def test_checkpoint_roundtrip_and_corrupt_newer_slot_never_free_replays(tmp_path):
    c=cfg();case=c["cases"][0];e=Env()
    cap=new_capture(case,e.frame(-1),e.frame(0),e.native(),e.truth()["mocap_xy"])
    cap["initial_truth"]=e.truth()
    storage.save(tmp_path,c,case,cap,packet(e),0)
    l=Ledger(tmp_path,c);l.begin("fixture",0)
    advance_chunk(e,cap,reference(),integration=e.native,truth=e.truth,reserve=l.control,
                  commit=lambda x:storage.save(tmp_path,c,case,x,packet(e),1),
                  parity_atol=1e-10,truth_atol=1e-8)
    loaded=storage.load(tmp_path,c,case)
    assert loaded[1]["cursor"]==6
    for k in ("cam_top","cam_side","joint_state"):
        np.testing.assert_array_equal(loaded[1]["observations"][-1][k],cap["observations"][-1][k])
    # Break the newer NPZ; older complete cursor0 is usable only for inspection.
    stem=hashlib.sha256(b"fixture|1").hexdigest()
    (tmp_path/"units/capture_checkpoints"/(stem+".npz")).write_bytes(b"corrupt")
    assert storage.load(tmp_path,c,case)[1]["cursor"]==0
    with pytest.raises(UnknownWork):l.reconcile(lambda key:storage.load(tmp_path,c,case)[1]["cursor"])


def test_worker_refuses_authorization_before_run_or_backend_creation(tmp_path,monkeypatch):
    monkeypatch.setattr(config,"RUN",tmp_path/"run")
    monkeypatch.setattr(config,"FROZEN",tmp_path/"absent.json")
    with pytest.raises(ValueError,match="authorization absent"):control.main(["worker"])
    with pytest.raises(ValueError,match="human instruction"):control.main(["launch"])
    assert not (tmp_path/"run").exists()


def test_full_synthetic_capture_pause_resume_matches_uninterrupted(tmp_path,monkeypatch):
    c=cfg();case=c["cases"][0];ref=reference();initial=packet(Env())
    released=[]
    monkeypatch.setattr(storage,"source",lambda c,case:(copy.deepcopy(initial),ref))
    class World:
        substeps=50
        def __init__(self,b):self.env=b.env;self.backend=b
        def truth(self):return self.env.truth()
    def restore(b,p,charge):
        charge();b.env.i=p["current_step"]-300;b.env.current_step=p["current_step"]
        return [b.env.frame(b.env.i-1),b.env.frame(b.env.i)]
    monkeypatch.setattr(worker.native,"World",World)
    monkeypatch.setattr(worker.native,"restore",restore)
    monkeypatch.setattr(worker.native,"capture",lambda b,h:packet(b.env))
    monkeypatch.setattr(worker.native,"integration",lambda b:b.env.native())
    factory=lambda:(SimpleNamespace(env=Env()),{"synthetic":True})
    # Uninterrupted reference, same injected observations and fixed actions.
    straight=tmp_path/"straight";straight.mkdir()
    l=Ledger(straight,c)
    rows=worker.run_cases(straight,c,l,backend_factory=factory,release_backend=released.append);l.close()
    assert rows[0]["controls"]==8 and rows[0]["dataset_admitted"] is False
    expected=common.episode_unit(straight,"captures","fixture")[1]
    paused=tmp_path/"paused";paused.mkdir()
    save=storage.save
    def save_then_stop(run,c,case,cap,p,revision):
        save(run,c,case,cap,p,revision)
        if cap["cursor"]==6:(paused/"STOP").write_text("fixture pause")
    monkeypatch.setattr(storage,"save",save_then_stop)
    l=Ledger(paused,c)
    with pytest.raises(Paused):
        worker.run_cases(paused,c,l,backend_factory=factory,release_backend=released.append)
    l.close()
    assert l.state["committed"]["fixture"]==6 and l.state["pending"] is None
    (paused/"STOP").unlink()
    monkeypatch.setattr(storage,"save",save)
    l2=Ledger(paused,c)
    worker.run_cases(paused,c,l2,backend_factory=factory,release_backend=released.append);l2.close()
    got=common.episode_unit(paused,"captures","fixture")[1]
    assert l2.state["used"]["controls"]==8 and l2.state["used"]["rendered_pairs"]==10
    assert len(released)==3
    for key in expected:np.testing.assert_array_equal(got[key],expected[key])

def test_complete_authorized_worker_fixture_audits_all166_then_refuses_reopen(tmp_path,monkeypatch):
    from research.synchronized_visual_capture import audit as audit_module
    c=cfg()
    c.update(cases=copy.deepcopy(config.CASES),case_controls={x['key']:x['controls'] for x in config.CASES},
             caps=copy.deepcopy(config.CAPS))
    run=tmp_path/'full_worker'
    monkeypatch.setattr(config,'RUN',run)
    def validation(value,authorized=False):
        assert authorized
        return value
    monkeypatch.setattr(config,'validate',validation)
    original_owner=common.worker_session
    monkeypatch.setattr(common,'worker_session',lambda p,stage,device:original_owner(p,stage=stage,device='cpu'))
    monkeypatch.setattr(storage,'source',lambda c,x:(packet(Env(x['controls'],x['cut_step'])),reference(x['controls'],x['cut_step'])))
    class World:
        substeps=50
        def __init__(self,b):self.env=b.env;self.backend=b
        def truth(self):return self.env.truth()
    def restore(b,p,charge):
        charge();meta=json.loads(p['native_data_bytes'])
        b.env.i=meta['i'];b.env.total=meta['total'];b.env.cut=meta['cut'];b.env.current_step=p['current_step']
        return [b.env.frame(b.env.i-1),b.env.frame(b.env.i)]
    monkeypatch.setattr(worker.native,'World',World)
    monkeypatch.setattr(worker.native,'restore',restore)
    monkeypatch.setattr(worker.native,'capture',lambda b,h:packet(b.env))
    monkeypatch.setattr(worker.native,'integration',lambda b:b.env.native())
    original_cases=worker.run_cases
    destroyed=[]
    def cases(run,c,ledger):
        return original_cases(run,c,ledger,backend_factory=lambda:(SimpleNamespace(env=Env()),{'synthetic':True}),
                              release_backend=destroyed.append)
    monkeypatch.setattr(worker,'run_cases',cases)
    worker.execute(c)
    result=common.read_json(run/'RESULT.json');ledger=common.read_json(run/'budget_ledger.json')
    assert result['status']=='COMPLETE' and result['dataset_admitted'] is False
    assert ledger['used']['controls']==166 and ledger['used']['rendered_pairs']==168
    assert ledger['session_open'] is False and ledger['pending'] is None
    assert not (run/'owner.json').exists() and len(destroyed)==1
    assert audit_module.audit(run,c)['status']=='PASS_SAVED_SYNCHRONIZED_WINDOW_AUDIT'
    with pytest.raises(ValueError,match='completed capture'):worker.execute(c,resume=True)


def test_prepared_contract_rejects_source_semantic_drift_and_missing_authorization():
    c=config.build()
    assert config.validate(c)['launch_authorized'] is False
    with pytest.raises(ValueError,match='human launch instruction'):config.validate(c,authorized=True)
    wrong=copy.deepcopy(c);wrong['parity_atol']=1.
    wrong['digest']=config.digest({k:v for k,v in wrong.items() if k!='digest'})
    with pytest.raises(ValueError,match='measurement semantics'):config.validate(wrong)

@pytest.mark.parametrize("resume", [False,True])
@pytest.mark.parametrize("camera", ["cam_top","cam_side"])
def test_pixel_drift_rejected_before_next_control_reservation(tmp_path,monkeypatch,resume,camera):
    c=cfg();case=c["cases"][0];ref=reference();initial=packet(Env())
    run=tmp_path/"boundary";run.mkdir()
    ledger=Ledger(run,c)
    if resume:
        e=Env();cap=new_capture(case,e.frame(-1),e.frame(0),e.native(),e.truth()["mocap_xy"])
        cap["initial_truth"]=e.truth()
        ledger.begin("fixture",0)
        def commit(value):
            storage.save(run,c,case,value,packet(e),1)
            ledger.committed("fixture",value["cursor"])
        advance_chunk(e,cap,ref,integration=e.native,truth=e.truth,reserve=ledger.control,
                      commit=commit,parity_atol=1e-10,truth_atol=1e-8)
    ledger.close()
    monkeypatch.setattr(storage,"source",lambda c,case:(copy.deepcopy(initial),ref))
    class World:
        substeps=50
        def __init__(self,b):self.env=b.env
        def truth(self):return self.env.truth()
    def restore_with_visual_drift(b,p,charge):
        charge()
        m=json.loads(p["native_data_bytes"])
        b.env.i=m["i"];b.env.current_step=p["current_step"]
        h=[b.env.frame(b.env.i-1),b.env.frame(b.env.i)]
        h[1][camera][0,0,0]^=1
        return h
    monkeypatch.setattr(worker.native,"World",World)
    monkeypatch.setattr(worker.native,"restore",restore_with_visual_drift)
    l=Ledger(run,c);before=l.state["used"]["controls"]
    released=[]
    with pytest.raises(ValueError,match="restored visual history differs"):
        worker.run_cases(run,c,l,backend_factory=lambda:(SimpleNamespace(env=Env()),{"synthetic":True}),
                         release_backend=released.append)
    assert l.state["used"]["controls"]==before==(6 if resume else 0)
    assert l.state["pending"] is None
    assert len(released)==1
    l.close()
