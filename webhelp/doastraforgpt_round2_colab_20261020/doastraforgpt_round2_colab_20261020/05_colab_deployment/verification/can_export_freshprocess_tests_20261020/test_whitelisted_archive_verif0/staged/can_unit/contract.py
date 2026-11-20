"""Explicit PH identities, nested doses and legal observation requirements."""
import hashlib
import re
from portable_unit.manifest import digest

RAW_SHA="86961df85af1b9c6b9d4182a3755a8a4db6d0660cd550e45cca1f7accdb6d73d"
RAW_BYTES=64932974
SOURCE_REVISION="74fa018461f479cd9fd15b924a16103012096203"
SCHEMA="doastra.can.round2.data.v1"
SALT="doastra-can-round2-base45-v1"


def selection(train,valid,salt=SALT):
    train=list(train);valid=list(valid)
    if len(train)!=180 or len(set(train))!=180 or len(valid)!=20 or len(set(valid))!=20 or set(train)&set(valid):
        raise ValueError("Official180/20 unique disjoint masks required")
    if set(train+valid)!={"demo_"+str(i) for i in range(200)}:
        raise ValueError("Exact officialPH episode IDs required")
    if not isinstance(salt,str) or not salt:raise ValueError("Explicit frozen selection salt required")
    order=sorted(train,key=lambda name:(hashlib.sha256((salt+"\0"+name).encode()).hexdigest(),name))
    return dict(base45_ids=order[:45],large180_ids=order,validation_ids=list(valid),fit_ids=order[:45],
                selection_salt=salt,selection_rule="sha256(salt+NUL+source_episode_id) ascending; ID tie break")


def check(m,admitted=False):
    if m.get("schema")!=SCHEMA or m.get("contract_id")!=digest({k:v for k,v in m.items() if k!="contract_id"}):
        raise ValueError("Can data contract identity differs")
    source=m["source"]
    if (source["raw_sha256"],source["raw_bytes"],source["source_revision_sha"])!=(RAW_SHA,RAW_BYTES,SOURCE_REVISION):
        raise ValueError("Not the frozen official Can PH source")
    d=m["data"]
    expected=selection(d["large180_ids"],d["validation_ids"],d["selection_salt"])
    if any(d[k]!=v for k,v in expected.items()):raise ValueError("Nested dose, order or base45 fit_ids changed")
    episodes=m["episodes"];byid={r["id"]:r for r in episodes}
    if len(episodes)!=200 or set(byid)!=set(d["large180_ids"]+d["validation_ids"]):
        raise ValueError("Source episode denominator changed")
    for row in episodes:
        if row["source_episode_id"]!=row["id"] or row["raw_source_sha256"]!=RAW_SHA:
            raise ValueError("Derived episode must retain original raw lineage")
        if row["partition"]!=("train" if row["id"] in d["large180_ids"] else "validation"):
            raise ValueError("Official validation leakage")
        if type(row["actions"])is not int or not 82<=row["actions"]<=151:
            raise ValueError("Unexpected original episode length")
    if sum(r["actions"] for r in episodes)!=23207 or sum(byid[i]["actions"] for i in d["large180_ids"])!=20883:
        raise ValueError("Raw action denominator differs")
    if not admitted:return byid
    if m["status"]!="LEGAL_VISUAL_DATA_ADMITTED_NOT_TRAINING_QUALIFIED":
        raise ValueError("Can RGB/proprio/action semantics remain UNQUALIFIED")
    q=m.get("qualification") or {}
    if q.get("status")!="PASS_LEGAL_RGB_PROPRIO_ACTION_ALIGNMENT" or q.get("raw_source_sha256")!=RAW_SHA:
        raise ValueError("Actual source-bound native visual/action qualification required")
    required=("receipt_sha256","platform_id","environment_id","q_extraction_sha256","camera_semantics_sha256",
              "action_semantics_sha256","state_action_alignment_sha256","initial_state_split_audit_sha256")
    if any(not isinstance(q.get(k),str) or not q[k] for k in required):
        raise ValueError("Native qualification/split audit evidence is incomplete")
    obs=m["observations"]
    if obs["timing"]!="obs_t_before_action_t" or type(obs["includes_terminal_observation"])is not bool:
        raise ValueError("Explicit action/observation timing required")
    if type(obs["proprio_dim"])is not int or not 1<=obs["proprio_dim"]<71:
        raise ValueError("Legal proprio required;71Dsimulator state is not a deployable input")
    if obs["proprio_source"]!="robot_proprio" or not obs["cameras"] or len(set(obs["cameras"]))!=len(obs["cameras"]):
        raise ValueError("Explicit legal robot observations and actual cameras required")
    if any(not re.fullmatch(r"[A-Za-z0-9_]+",name) for name in obs["cameras"]):raise ValueError("Unsafe camera name")
    if len(obs["image_shape"])!=3 or obs["image_shape"][2]!=3 or any(type(v)is not int or v<1 for v in obs["image_shape"]):
        raise ValueError("Raw HWC RGB shape required")
    actions=m["action_semantics"]
    if actions["dim"]!=7 or actions["control_hz"]!=20 or actions["adapter_qualified"] is not True:
        raise ValueError("Can7D20Hzaction semantics not qualified")
    if len(actions["ordered_components"])!=7 or len(set(actions["ordered_components"]))!=7:
        raise ValueError("Freeze exact ordered7Daction interpretation")
    for key in ("reference_frame","scale","gripper_sign","delta_or_absolute"):
        if actions.get(key) in (None,"", "UNKNOWN"):raise ValueError("Unqualified action field: "+key)
    norm=m["normalization"]
    if norm["fit_ids"]!=d["fit_ids"] or norm["stats_sha256"]!=digest(norm["stats"]):
        raise ValueError("Normalization must use base45 and common immutable stats")
    for feature in ("proprio","action"):
        if norm["mode"].get(feature) not in ("NONE","MEAN_STD"):
            raise ValueError("Explicit normalization mode required; never inherit PushT defaults")
        if norm["mode"][feature]=="NONE" and norm["stats"].get(feature) is not None:
            raise ValueError("NONE normalization cannot silently carry fitted statistics")
    return byid
