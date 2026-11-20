"""Audit one fixed 120-control replay and its actual student handback."""
import argparse
import ast
import io
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

import entry

sys.path.insert(0, str(entry.HERE.parent/"motion_readout_cpu"))
import analyze_cpu as archives

require = archives.require


def notebook_check(folder, compute, spec, stage):
    prepared = entry.base.read(folder/"SHARD_PREPARED.json")
    intent = entry.base.read(folder/"SAVE_ATTEMPT.json")
    delivery = entry.base.read(folder/"drive_relay/TRANSFER_ATTEMPT.json")
    actual = entry.base.proof(folder/"notebook.ipynb")
    require(actual == prepared["notebook"] == intent["notebook"]
            and actual["sha256"] == delivery["notebook_sha256"] and delivery["compute"] == compute,
            "Prepared, submitted and published notebook identity differs")
    book = entry.base.read(folder/"notebook.ipynb")
    require(book["metadata"]["kernelspec"]["name"] == "python3", "Explicit kernel required")
    old = {k:v for k,v in spec.items() if k != "native_lock_function"}
    _, assets = entry.loaded()
    inherited, modules, native_lock, functions = assets
    text = "\n".join("".join(cell["source"]) for cell in book["cells"] if cell["cell_type"] == "code")
    tree = ast.parse(text)
    calls, bundles = [], []
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id == "cloud_job":
            calls.append((ast.literal_eval(node.args[0]),ast.literal_eval(node.args[1])))
        if isinstance(node,ast.For) and isinstance(node.iter,ast.Call) and isinstance(node.iter.func,ast.Attribute):
            if isinstance(node.iter.func.value,ast.Dict):
                bundles.append(ast.literal_eval(node.iter.func.value))
    require(len(calls) == 1 and calls[0][1] == 1, "Exact one-shard dispatch required")
    saved_runtime = calls[0][0]
    require(saved_runtime == dict(old,native_lock_function=native_lock,
                                  latest_compute_start_utc=prepared["latest_compute_start_utc"])
            and bundles == [inherited,modules],"Embedded runtime or sources differ")
    actual_functions = {n.name:ast.dump(n) for n in tree.body if isinstance(n,ast.FunctionDef)}
    require(actual_functions == {name:ast.dump(ast.parse(body).body[0]) for name,body in functions.items()},
            "Saved cloud wrapper differs")
    return spec["source_hashes"]


def valid_control(row):
    require(type(row["success"]) is bool and row["success"] == (row["dxy_m"] <= .015 and abs(row["yaw_deg"]) <= 5)
            and type(row["step"]) is int and 1 <= row["step"] <= 1000
            and type(row["truncated"]) is bool and (not row["truncated"] or row["step"] == 1000)
            and math.isfinite(row["dxy_m"]) and math.isfinite(row["yaw_deg"]),"Native control predicate or clock differs")
    for key in ("observation_sha256","integration_sha256"):
        require(len(row[key]) == 64 and all(ch in "0123456789abcdef" for ch in row[key]),"Control state hash differs")


def verify_long_prefix(row, root, original, trace, archived, bounds):
    cut = root["cut_after_executed_control"]
    live = [event for event in trace if event.get("phase") == "teacher_prefix"]
    expected = archived[1:141]
    require(len(expected) == 140 and len(live) == 141
            and live[0]["kind"] == "restore" and live[0]["step"] == cut
            and live[0]["cut_sha256"] == original["cut_sha256"]
            and live[0]["input_sha256"] == original["cut_input_sha256"]
            and live[0]["integration_sha256"] == row["cut_integration_sha256"]
            and live[0]["native_sha256"] == row["cut_native_sha256"] and live[0]["pending_lanes"] == 0,
            "Exact single long-prefix restore and 20 complete blocks required")
    control_fields = ("step","action","success","truncated","dxy_m","yaw_deg","observation_sha256","integration_sha256")
    query_fields = ("step","raw","raw_sha256","served_sha256","observation_sha256","eligible_lanes","seed")
    lo, hi = np.asarray(bounds)
    last = None
    for block in range(20):
        old = expected[block*7:(block+1)*7]
        actual = live[1+block*7:1+(block+1)*7]
        q = actual[0]
        raw = np.asarray(q["raw"],dtype=np.float32)
        actions = raw[1:7]
        require([x["kind"] for x in old] == ["query"]+["control"]*6
                and [x["kind"] for x in actual] == ["stored_teacher_query"]+["control"]*6
                and [x["step"] for x in old] == list(range(cut+block*6,cut+(block+1)*6+1))
                and all(q[k] == old[0][k] for k in query_fields)
                and raw.shape == (16,2) and np.isfinite(raw).all()
                and entry.sha256(raw.tobytes()).hexdigest() == q["raw_sha256"]
                and entry.sha256(actions.tobytes()).hexdigest() == q["served_sha256"]
                and q["eligible_lanes"] == 6 and np.all((actions>=lo)&(actions<=hi))
                and (last is None or q["observation_sha256"] == last["observation_sha256"]),
                "Stored long-prefix query/action/history differs")
        for action,a,b in zip(actions,actual[1:],old[1:],strict=True):
            require(all(a[k] == b[k] for k in control_fields)
                    and np.array_equal(np.asarray(a["action"],dtype=np.float32),action)
                    and not a["success"] and not a["truncated"],"Long-prefix native replay differs")
            valid_control(a)
            last = a
    require(last["step"] == cut+120 and row["prefix_control_count"] == 120
            and row["handback_control"] == cut+120 and row["handback"] == last,
            "Committed handback does not identify actual final teacher state")
    handbacks = [e for e in trace if e.get("phase") == "handback"]
    require(handbacks == [dict(kind="handback",phase="handback",step=cut+120,
            history_steps=[cut+119,cut+120],pending_lanes=0,
            **{k:last[k] for k in ("dxy_m","yaw_deg","observation_sha256","integration_sha256")})],
            "Actual adjacent-history or empty-queue handback differs")
    return last


def verify_row(row, root, original, trace, old_trace, bounds):
    """Compare both prefixes and independently check the live H6 suffix."""
    cut = root["cut_after_executed_control"]
    require(row["root_id"] == root["root_id"] and row["reset_seed"] == root["reset_seed"]
            and row["physical_root_sha256"] == root["physical_root_sha256"]
            and row["cut_after_executed_control"] == cut
            and all(row[k] == original[k] for k in ("cut_sha256","cut_input_sha256"))
            and row["archived_fte_status"] == "TIMEOUT" and row["archived_teacher_status"] == original["teacher_status"],
            "Original paired cut identity differs")
    require(row["fte_qualification_status"] == row["teacher_prefix_status"] == "PASS", "Both exact prefixes required")
    grouped = {}
    arm = None
    for event in old_trace:
        if event["kind"] == "branch":
            arm = event["arm"]
            grouped[arm] = [event]
        elif arm:
            grouped[arm].append(event)
    require(set(grouped) == {"fte6","ddim25"},"Original archived reference branches differ")
    reset = [x for x in trace if x["kind"] == "reset"]
    require(len(reset)==1 and {k:v for k,v in reset[0].items() if k!="phase"}==old_trace[0],
            "Actual old-root reset proof differs")
    control_fields = ("step","action","success","truncated","dxy_m","yaw_deg","observation_sha256","integration_sha256")
    query_fields = ("step","raw","raw_sha256","served_sha256","observation_sha256","eligible_lanes","seed")
    for phase, arm, expected_kind in (("fte_qualification","fte6","query"),):
        proposal = next(x for x in grouped[arm] if x["kind"] == "query")
        controls = [x for x in grouped[arm] if x["kind"] == "control"][:6]
        live = [x for x in trace if x.get("phase") == phase]
        restored = [x for x in live if x["kind"] == "restore"]
        selected = [x for x in live if x["kind"] == "control"]
        query = [x for x in live if x["kind"] == expected_kind]
        require(len(restored) == len(query) == 1 and restored[0]["step"] == cut
                and restored[0]["cut_sha256"] == original["cut_sha256"]
                and restored[0]["input_sha256"] == original["cut_input_sha256"]
                and restored[0]["integration_sha256"] == row["cut_integration_sha256"]
                and restored[0]["native_sha256"] == row["cut_native_sha256"] and restored[0]["pending_lanes"] == 0
                and [x["step"] for x in selected] == list(range(cut+1,cut+7)) and len(controls) == 6
                and all(query[0][k] == proposal[k] for k in query_fields)
                and all(all(a[k] == b[k] for k in control_fields) for a,b in zip(selected,controls,strict=True)),
                "Original policy or archived teacher-prefix replay differs")
        for control in selected:
            valid_control(control)
            require(not control["success"] and not control["truncated"], "Original six-step prefix is unexpectedly terminal")
    suffix = [x for x in trace if x.get("phase") == "fte_suffix"]
    prefix_last = verify_long_prefix(row,root,original,trace,grouped["ddim25"],bounds)
    last = prefix_last
    queue = []
    counts = dict(controls=126,fte_queries=1)
    refusal = None
    lo, hi = np.asarray(bounds)
    for event in suffix:
        kind = event["kind"]
        require(refusal is None and not last["success"] and not last["truncated"] and last["step"] < 1000,"Action after terminal state")
        if kind == "query":
            raw = np.asarray(event["raw"],dtype=np.float32)
            digest = entry.sha256(raw.tobytes()).hexdigest()
            require(not queue and raw.shape == (6,2) and np.isfinite(raw).all() and event["seed"] is None
                    and event["step"] == last["step"] and event["observation_sha256"] == last["observation_sha256"]
                    and event["eligible_lanes"] == min(6,1000-last["step"])
                    and event["raw_sha256"] == event["served_sha256"] == digest,
                    "Live student H6 query, raw action or handback identity differs")
            queue = list(raw[:event["eligible_lanes"]])
            counts["fte_queries"] += 1
            continue
        require(queue and event["step"] == last["step"]+1, "Student control does not follow its queued block")
        action = queue.pop(0)
        legal = bool(np.all((action>=lo)&(action<=hi)))
        if kind == "envelope_refusal":
            require(not legal and np.array_equal(np.asarray(event["physical_xy_m"],dtype=np.float32),action),"Refusal differs")
            refusal = event
        else:
            require(kind == "control" and legal and np.array_equal(np.asarray(event["action"],dtype=np.float32),action),
                    "Actual absolute target differs from emitted H6 lane")
            valid_control(event)
            last = event
            counts["controls"] += 1
    status = "SUCCESS" if last["success"] else "TIMEOUT" if last["step"] == 1000 else "ACTION_OUT_OF_ENVELOPE" if refusal else "TECHNICAL_UNKNOWN"
    require(status != "TIMEOUT" or last["truncated"], "Timeout lacks its native truncation flag")
    terminals = [x for x in trace if x["kind"] == "terminal"]
    expected_terminal = dict(step=last["step"],status=status,last_control=last,refusal=refusal)
    require(terminals==[dict(kind="terminal",phase="terminal",**expected_terminal)] and trace[-1]==terminals[0]
            and row["terminal"]==expected_terminal and row["status"]==status,"Final student outcome differs from native controls")
    return status, counts


def analyze(runtime, remote):
    spec, _ = entry.loaded()
    require(Path(runtime).resolve() == entry.RUNTIME.resolve(),"Use the exact correction runtime")
    stage = spec["shards"][0]
    compact, members, publication = archives.native.accepted_archive(runtime,spec,stage,remote,notebook_check)
    receipt = entry.base.read(entry.OLD/"shard_01/ARCHIVE_ACCEPTANCE.json")
    source = archives.stream_archive(spec["recovery_source"]["archive"],receipt["uploaded"],remote,64*1024**2)
    require(compact["teacher_prefix_controls"] == spec["teacher_prefix_controls"] == 120,"Fixed duration differs")
    rows = compact["correction_rows"]
    ledger = json.loads(members["LEDGER.json"]) if "LEDGER.json" in members else None
    require([r["root_id"] for r in rows] == list(entry.SLOTS),"Full correction denominator differs")
    counts = compact["counts"]
    require(all(k in stage["limits"] and type(v) is int and 0 <= v <= stage["limits"][k] for k,v in counts.items())
            and (ledger is None or ledger["counts"] == counts and ledger["pending"] == compact["pending"]),"Correction ledger differs")
    observed = []
    for row,root,original in zip(rows,spec["roots"],spec["original_cells"],strict=True):
        if row["status"] not in {"SUCCESS","TIMEOUT","ACTION_OUT_OF_ENVELOPE"}:
            continue
        old_trace = source[f"{root['root_id']}_DIAGNOSTIC_TRACE.jsonl"]
        packet = source[f"{root['root_id']}_CUT.npz"]
        require(entry.sha256(packet).hexdigest() == original["cut_sha256"],"Original snapshot digest differs")
        with np.load(io.BytesIO(packet),allow_pickle=False) as saved_cut:
            metadata = json.loads(saved_cut["metadata"].item())
            require(metadata["native_sha256"] == row["cut_native_sha256"]
                    and entry.sha256(saved_cut["mjdata"].tobytes()).hexdigest() == row["cut_native_sha256"]
                    and entry.sha256(saved_cut["integration"].tobytes()).hexdigest() == row["cut_integration_sha256"]
                    and metadata["input_sha256"] == row["cut_input_sha256"]
                    and metadata["step"] == root["cut_after_executed_control"],"Original restored data pins differ")
        trace = members[row["trace_path"]]
        require(entry.sha256(old_trace).hexdigest()==original["trace_sha256"]
                and entry.sha256(trace).hexdigest()==row["trace_sha256"] and len(trace)==row["trace_bytes"],
                "Original or correction trace proof differs")
        actual,work=verify_row(row,root,original,[json.loads(line) for line in trace.splitlines()],
                               [json.loads(line) for line in old_trace.splitlines()],spec["action_bounds_m"])
        require(row["pending"] is row["failure"] is None
                and row["archived_teacher_last_control"] == original["teacher_last_control"]
                and all(row["counts_after"][k]-row["counts_before"][k] == value for k,value in
                        dict(**work,physics_steps=50*work["controls"],resets=1,restores=2).items()),
                "Committed root ledger or original teacher reference differs")
        observed.append(dict(root_id=root["root_id"],status=actual,work=work))
    wins = sum(row["status"]=="SUCCESS" for row in observed)
    decision = "INCONCLUSIVE"
    if compact["status"] == "COMPLETE" and compact["failure"] is compact["pending"] is None and len(observed)==4:
        require(ledger is not None and 0 <= compact["elapsed_seconds"] <= stage["active_seconds"],"Complete run budget differs")
        total_controls=sum(x["work"]["controls"] for x in observed)
        require(counts["controls"]==total_controls and counts["physics_steps"]==50*total_controls
                and counts["fte_queries"]==sum(x["work"]["fte_queries"] for x in observed)
                and counts["resets"]==4 and counts["restores"]==8
                and all(counts[k]==0 for k in ("teacher_queries","teacher_nfe","teacher_preparation_nfe","optimizer_updates")),
                "Native attempted counters and traced operations differ")
        rule = spec["decision_rule"]
        statuses = {x["root_id"]:x["status"] for x in observed}
        signal = statuses["b02ag-r19"] == "SUCCESS" and any(statuses[k] == "SUCCESS" for k in ("b02ag-r02","b02ag-r20"))
        decision = rule["retain_r19_and_rescue_r02_or_r20"] if signal else rule["otherwise"]
    return dict(status="LONG_CORRECTION_ARCHIVE_AUDITED",contract_id=spec["contract_id"],decision=decision,
        wins=wins,observed=observed,planned=4,rows=rows,counts=counts,elapsed_seconds=compact["elapsed_seconds"],archive=publication)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--remote-dir",default="gdrive:doastra-ab-b-20261110")
    args=parser.parse_args()
    proxy=os.environ.get("AB_B_KAGGLE_PROXY","http://127.0.0.1:1089")
    for key in ("HTTPS_PROXY","HTTP_PROXY"):
        os.environ.setdefault(key,proxy)
    result=analyze(entry.RUNTIME,args.remote_dir)
    with args.output.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps({k:result[k] for k in ("status","decision","wins","contract_id")}))
