"""Atomic capture/native checkpoint and saved-source validation."""
import copy
import hashlib
import zipfile
from pathlib import Path
import numpy as np

from research.skill_recovery import common
from research.privileged_native_cut import native
from .replay import materialize

PHYSICAL = ("block_xy","target_xy","joint_state","dxy","yaw_error_deg","mocap_xy")


def source(c, case):
    entry = common.episode_unit(common.ROOT/c["source_cut_run"], "cuts", case["key"])
    ref = common.episode_unit(common.ROOT/c["source_run"], "cases", case["key"])
    if entry is None or ref is None or ref[0]["contract_digest"] != c["source_contract_digest"]:
        raise ValueError("source entry/reference absent or foreign")
    a = ref[1]
    if (a["action_xy"].shape != (case["controls"], 2) or a["action_xy"].dtype != np.float32
        or not all(np.isfinite(v).all() for k,v in a.items() if k != "trial_key")
        or not np.array_equal(a["integration"][0],entry[1]["integration"])):
        raise ValueError("source native/sequence differs")
    return native.from_arrays(entry[1]), a


def pack(capture, packet, c, revision):
    row, data = materialize(capture, c["source_contract_digest"])
    row.update(contract_digest=c["digest"], cursor=capture["cursor"], revision=revision)
    data = {"capture__"+k:v for k,v in data.items()}
    data.update({"native__"+k:v for k,v in native.arrays(packet).items()})
    initial = capture["initial_truth"]
    for name in PHYSICAL:
        data["physical__"+name] = np.asarray([initial[name]]+[s[name] for s in capture["truth"]])
    return row, data


def unpack(row, data, c, case):
    if row["contract_digest"] != c["digest"] or row["case_key"] != case["key"] or row["cut_step"] != case["cut_step"]:
        raise ValueError("foreign capture checkpoint")
    cursor = row["cursor"]
    packet = native.from_arrays({k[8:]:v for k,v in data.items() if k.startswith("native__")})
    a = {k[9:]:v for k,v in data.items() if k.startswith("capture__")}
    physical = {k[10:]:v for k,v in data.items() if k.startswith("physical__")}
    if (not 0 <= cursor <= case["controls"] or packet["current_step"] != case["cut_step"] + cursor
        or a["action_xy"].shape != (cursor,2) or a["cam_top"].shape != (cursor+2,224,224,3)
        or a["cam_side"].shape != (cursor+2,224,224,3) or a["joint_state"].shape != (cursor+2,5)
        or a["integration"].shape != (cursor+1,130)
        or not np.array_equal(packet["integration"],a["integration"][-1])):
        raise ValueError("checkpoint lengths/native cursor differ")
    for key in ("cam_top","cam_side","joint_state"):
        if not np.array_equal(data["native__"+key],a[key][-2:]):
            raise ValueError("checkpoint current history differs")
    capture = dict(case_key=case["key"],cut_step=case["cut_step"],cursor=cursor,
                   observations=[{k:a[k][i].copy() for k in ("cam_top","cam_side","joint_state")} for i in range(cursor+2)],
                   actions=list(a["action_xy"]),integration=list(a["integration"]),
                   mocap_xy=list(a["mocap_xy"]),
                   initial_truth={k:v[0].copy() for k,v in physical.items()},
                   truth=[{k:v[i].copy() for k,v in physical.items()} for i in range(1,cursor+1)])
    return capture, packet


def save(run, c, case, capture, packet, revision):
    key = case["key"] + "|" + str(revision % 2)
    row, data = pack(capture, packet, c, revision)
    # Validate before the shared atomic NPZ/receipt protocol commits.
    unpack(row,data,c,case)
    common.episode_unit(run, "capture_checkpoints", key, row=row, arrays=data)


def load(run, c, case):
    valid, failures = [], []
    for slot in (0,1):
        try:
            record = common.episode_unit(run, "capture_checkpoints", case["key"]+"|"+str(slot))
            if record is None: continue
            row, data = record
            if row["revision"] % 2 != slot: raise ValueError("checkpoint slot differs")
            capture, packet = unpack(row,data,c,case)
            valid.append((row["revision"],capture,packet))
        except (ValueError,KeyError,OSError,EOFError,zipfile.BadZipFile) as exc:
            failures.append(str(exc))
    if not valid:
        if failures: raise ValueError("no complete capture checkpoint: " + "; ".join(failures))
        return None
    return max(valid,key=lambda item:item[0])


def validate_prefix(c, case, capture, reference):
    n=capture["cursor"]
    if not np.array_equal(np.asarray(capture["actions"],np.float32).reshape(-1,2),reference["action_xy"][:n]):
        raise ValueError("capture action prefix changed")
    if not np.allclose(np.asarray(capture["integration"]),reference["integration"][:n+1],atol=c["parity_atol"],rtol=0):
        raise ValueError("capture native prefix changed")
