"""Saved capture audit; no new rendering, physics, feature encoding or training."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.perception_lifecycle.probe import camera_stats
from . import storage
from .qualification import validate_saved_case


def audit(run,c):
    run=Path(run);ledger=common.read_json(run/"budget_ledger.json")
    if ledger["contract_digest"]!=c["digest"] or ledger["pending"] is not None:
        raise ValueError("unresolved or foreign ledger")
    rows=[]
    for case in c["cases"]:
        key=case["key"]
        saved=common.episode_unit(run,"captures",key)
        if saved is None:raise ValueError("missing committed capture")
        r,a=saved;packet,reference=storage.source(c,case)
        gate=validate_saved_case(r,a,action_low=[.075,-.17],action_high=[.39,.17])
        if r["contract_digest"]!=c["digest"] or not gate["observation_schema_qualified"]:
            raise ValueError("saved window schema/identity failed")
        n=case["controls"]
        if not np.array_equal(a["action_xy"],reference["action_xy"]):
            raise ValueError("saved actions differ")
        if not np.allclose(a["integration"],reference["integration"],atol=c["parity_atol"],rtol=0):
            raise ValueError("saved replay/native differs")
        for name in storage.PHYSICAL:
            if not np.allclose(a["physical__"+name],reference[name],atol=c["truth_atol"],rtol=0):
                raise ValueError("saved physical replay differs: "+name)
        for name in ("cam_top","cam_side"):
            original=np.stack([x[name] for x in packet["window"]])
            if not np.array_equal(a[name][:2],original):
                raise ValueError("genuine source entry visual history changed")
            if not all(camera_stats(x,c["camera_health"])["healthy"] for x in a[name]):
                raise ValueError("saved camera health failed")
        if not np.array_equal(a["joint_state"][2:],a["physical__joint_state"][1:].astype(np.float32)):
            raise ValueError("joint input encoding differs from physical observations")
        hits=np.flatnonzero((a["physical__dxy"]<=.015)&(a["physical__yaw_error_deg"]<=5))
        if hits.tolist()!=[n]:raise ValueError("saved first-hit task predicate changed")
        if r["dataset_admitted"] is not False or r["stable_demonstration_qualified"] is not False:
            raise ValueError("unearned demonstration admission")
        if ledger["case_controls"][key]!=n or ledger["committed"][key]!=n:
            raise ValueError("case charged/committed counters differ")
        rows.append(dict(case_key=key,controls=n,windows=n-5,first_success_absolute=case["cut_step"]+n))
    used=ledger["used"]
    if used["controls"]!=166 or used["substeps"]!=8300:
        raise ValueError("total replay differs")
    for name,limit in c["caps"].items():
        if not 0<=used[name]<=limit:raise ValueError("resource counter beyond cap")
    if not 168<=used["rendered_pairs"]<=170:
        raise ValueError("restore/step rendered observation accounting differs")
    return dict(status="PASS_SAVED_SYNCHRONIZED_WINDOW_AUDIT",contract_digest=c["digest"],
                rows=rows,used=used,full_demonstration_qualified=False,dataset_admitted=False,
                scope="Saved runtime data/schema/provenance audit; no independent physics or student learning.")
