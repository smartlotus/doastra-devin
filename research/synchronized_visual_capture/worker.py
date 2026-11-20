"""Authorized fixed-sequence capture worker; old diagnostic is read-only."""
import copy
from pathlib import Path
import numpy as np

from research.skill_recovery import common
from research.privileged_native_cut import native
from research.perception_lifecycle.probe import camera_stats
from research.p1_closeout.runtime import progress
from . import config, storage
from .ledger import Ledger, Paused, Exhausted, UnknownWork
from .qualification import validate_saved_case
from .replay import new_capture, advance_chunk, materialize, observation, JOINTS


def raw_frame(frame):
    return dict(cam_top=frame["cam_top"].copy(),cam_side=frame["cam_side"].copy(),
                **{name:float(frame["joint_state"][i]) for i,name in enumerate(JOINTS)})


def health(frames,c):
    for frame in frames:
        for name in ("cam_top","cam_side"):
            if not camera_stats(frame[name],c["camera_health"])["healthy"]:
                raise ValueError("actual camera health failed: "+name)


def verify_entry_history(history, packet, capture):
    """Check the same visual identity locally before any new physical reservation.

    native.restore and storage.unpack also enforce this through the packet hash
    chain. Keep this direct check at the worker boundary and test it separately.
    """
    if len(history)!=2:raise ValueError("exact two-frame restored history required")
    actual=[observation(x) for x in history]
    expected=([observation(x) for x in packet["window"]] if capture is None
              else capture["observations"][-2:])
    if len(expected)!=2:raise ValueError("missing genuine capture history")
    for i in (0,1):
        for name in ("cam_top","cam_side","joint_state"):
            if not np.array_equal(actual[i][name],expected[i][name]):
                raise ValueError("restored visual history differs: "+name)
    return actual


def make_backend():
    from spatial.backend import RealBackend
    from research.shared_cut.gpu import require_discrete
    b=RealBackend("cuda:0")
    try: receipt=require_discrete(b)
    except BaseException:
        release(b)
        raise
    return b,receipt


def release(backend):
    from research.perception_lifecycle.probe import bound_release
    bound_release(backend)


def run_cases(run,c,ledger,*,backend_factory=make_backend,release_backend=release):
    """Called only inside the authorized owner context; dependencies injectable for CPU fixtures."""
    backend=None
    cases={x["key"]:x for x in c["cases"]}
    def saved_cursor(key):
        saved=storage.load(run,c,cases[key])
        return None if saved is None else saved[1]["cursor"]
    try:
        ledger.reconcile(saved_cursor)
        rows=[]
        for case in c["cases"]:
            key=case["key"]
            done=common.episode_unit(run,"captures",key)
            if done is not None:
                if done[0]["contract_digest"]!=c["digest"]: raise ValueError("foreign committed capture")
                rows.append(done[0])
                continue
            ledger.boundary()
            packet,reference=storage.source(c,case)
            saved=storage.load(run,c,case)
            capture=None
            revision=0
            if saved is not None:
                revision,capture,packet=saved
                storage.validate_prefix(c,case,capture,reference)
            cursor=0 if capture is None else capture["cursor"]
            if ledger.state["committed"][key]!=cursor or ledger.state["case_controls"][key]!=cursor:
                raise UnknownWork("saved capture does not cover every charged physical control")
            if cursor<case["controls"]:
                if backend is None:
                    ledger.reserve(backend_initializations=1)
                    backend,gpu=backend_factory()
                    path=Path(run)/"GPU_IDENTITIES.json"
                    old=common.read_json(path) if path.exists() else []
                    common.write_json(path,old+[dict(role="synchronized_live_renderer",utc=common.now_utc(),**gpu)])
                world=native.World(backend)
                if world.substeps!=50: raise ValueError("actual control substeps changed")
                ledger.reserve(native_restores=1,rendered_pairs=1)
                history=native.restore(backend,packet,lambda:None)
                health(verify_entry_history(history,packet,capture),c)
                if capture is None:
                    capture=new_capture(case,history[0],history[1],packet["integration"],world.truth()["mocap_xy"])
                    capture["initial_truth"]=world.truth()
                    storage.validate_prefix(c,case,capture,reference)
                    storage.save(run,c,case,capture,native.capture(backend,history),revision)
                def commit(value):
                    nonlocal revision,history
                    health(value["observations"],c)
                    history=[raw_frame(x) for x in value["observations"][-2:]]
                    revision+=1
                    storage.save(run,c,case,value,native.capture(backend,history),revision)
                    ledger.committed(key,value["cursor"])
                while capture["cursor"]<case["controls"]:
                    ledger.boundary()
                    ledger.begin(key,capture["cursor"])
                    advance_chunk(world.env,capture,reference,
                                  integration=lambda:native.integration(backend),truth=world.truth,
                                  reserve=ledger.control,commit=commit,
                                  parity_atol=c["parity_atol"],truth_atol=c["truth_atol"])
                    progress(run,"synchronized replay checkpoint",case_key=key,episode_step=world.env.current_step,
                             controls_done=sum(ledger.state["committed"].values()),controls_planned=166)
            # A final capture checkpoint can finalize without constructing another backend.
            receipt,arrays=materialize(capture,c["source_contract_digest"])
            gate=validate_saved_case(receipt,arrays,action_low=[.075,-.17],action_high=[.39,.17])
            if not gate["observation_schema_qualified"]: raise ValueError("window schema qualification failed: "+str(gate["reasons"]))
            storage.validate_prefix(c,case,capture,reference)
            for name in storage.PHYSICAL:
                arrays["physical__"+name]=np.asarray([capture["initial_truth"][name]]+[x[name] for x in capture["truth"]])
            row=dict(receipt,contract_digest=c["digest"],controls=capture["cursor"],
                     replay_native_parity=True,camera_health_passed=True,window_schema=gate,
                     stable_demonstration_qualified=False,dataset_admitted=False,automatic_downstream=False)
            common.episode_unit(run,"captures",key,row=row,arrays=arrays)
            rows.append(row)
        return rows
    finally:
        if backend is not None: release_backend(backend)


def execute(c,*,resume=False):
    # All authorization/source checks precede run creation, resource admission and backend construction.
    config.validate(c,authorized=True)
    run=config.RUN
    if (run/"RESULT.json").exists(): raise ValueError("completed capture remains closed")
    if common.owner_alive(run): raise ValueError("existing owner retained")
    if resume and not (run/"MANIFEST.json").exists(): raise ValueError("resume requires exact existing run")
    manifest=dict(task="synchronized-visual-capture",contract_digest=c["digest"])
    with common.worker_session(run,stage="synchronized replay windows",device="cuda:0"):
        if resume:
            if common.read_json(run/"MANIFEST.json")!=manifest: raise ValueError("run manifest changed")
        else:
            import json
            with (run/"MANIFEST.json").open("x",encoding="utf-8") as f: json.dump(manifest,f)
        ledger=Ledger(run,c)
        try:
            common.write_json(run/"PIPELINE_STATE.json",dict(status="RUNNING",contract_digest=c["digest"]))
            rows=run_cases(run,c,ledger)
            config.validate(c,authorized=True)
            if ledger.state["used"]["controls"]!=166 or ledger.state["used"]["substeps"]!=8300:
                raise ValueError("fixed replay counters differ")
            ledger.save()
            from .audit import audit
            common.write_json(run/"RAW_WINDOW_AUDIT.json",audit(run,c))
            result=dict(status="COMPLETE",contract_digest=c["digest"],rows=rows,
                        synchronized_window_schema_qualified=True,full_demonstration_qualified=False,
                        dataset_admitted=False,student_learning_established=False,automatic_downstream=False,
                        budget_snapshot=copy.deepcopy(ledger.state),
                        scope="Two previously opened development cuts, fixed-action synchronized replay only; no new student learning or independent efficacy.")
            common.write_json(run/"RESULT.json",result)
            common.write_json(run/"PIPELINE_STATE.json",dict(status="COMPLETE",contract_digest=c["digest"]))
        except Paused as exc:
            common.write_json(run/"PAUSE_REQUEST.json",dict(reason=str(exc),contract_digest=c["digest"]))
            common.write_json(run/"PIPELINE_STATE.json",dict(status="PAUSED",contract_digest=c["digest"]))
        except Exhausted as exc:
            common.write_json(run/"PIPELINE_STATE.json",dict(status="BUDGET_EXHAUSTED",reason=str(exc),contract_digest=c["digest"]))
            common.write_json(run/"BUDGET_EXHAUSTED.json",dict(reason=str(exc)))
        except BaseException as exc:
            common.write_json(run/"PIPELINE_STATE.json",dict(status="FAILED_TECHNICAL",reason=str(exc),contract_digest=c["digest"]))
            raise
        finally:
            ledger.close()


if __name__=="__main__":
    raise SystemExit("Use the exact-run manual control entry.")
