"""RAM-stream audit; independently reconstruct action strata and all paired errors."""
import argparse
import ast
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import analyze_formal as audit
sys.path.insert(0,str(HERE.parent/"native_calibration"))
import analyze_native as native

require = audit.require
read = native.read


def notebook_check(folder,compute,spec,stage):
    body = (folder/"notebook.ipynb").read_bytes()
    prep = read(folder/"SHARD_PREPARED.json")
    transfer = read(folder/"drive_relay/TRANSFER_ATTEMPT.json")
    require(audit.pinned(body,prep["notebook"]) and transfer["notebook_sha256"] == prep["notebook"]["sha256"]
            and transfer["compute"] == compute,"CPU source/transfer proof differs")
    book = json.loads(body)
    require(book["metadata"]["kernelspec"]["name"] == "python3","explicit CPU kernel required")
    tree = ast.parse("\n".join("".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"))
    calls = [n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id == "cloud_job"]
    require(len(calls) == 1,"CPU frozen cloud dispatch ambiguous")
    actual = ast.literal_eval(calls[0].args[0])
    require(all(actual[k] == v for k,v in spec.items()) and actual["active_shard"] == 1,"CPU frozen spec differs")
    assignments = [n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id == "SOURCES" for t in n.targets)]
    require(len(assignments) == 1,"CPU source assignment ambiguous")
    sources = ast.literal_eval(assignments[0].value)
    pins = {k:sha256(v.encode()).hexdigest() for k,v in sources.items()}
    require(pins == spec["sources_sha256"],"frozen CPU scientific source differs")
    return pins


def stream_archive(archive,upload,remote_dir,cap):
    require(all(archive[k] == upload[k] for k in ("bytes","sha256")),"source published archive bytes differ")
    with subprocess.Popen(["rclone","cat","--contimeout","15s","--timeout","60s","--retries","1",
                           remote_dir.rstrip('/')+'/'+upload["name"]],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as process:
        try:
            members = audit.archive_members(process.stdout,archive,cap)
            require(process.wait() == 0,"source Drive archive stream failed")
        finally:
            if process.poll() is None:
                process.kill()
    return members


def source_predictions(spec,root,remote_dir):
    rows = []
    for source in spec["prediction_sources"]:
        name = "learning_rate_probe_001" if "lr-probe" in source["kernel_source"] else "dose_probe_001"
        runtime = root/".runtime/ab_b_local_20261110"/name
        paths = [runtime/p for p in ("CONTRACT_FROZEN.json","shard_01/ARCHIVE_ACCEPTANCE.json","shard_01/drive_relay/AB_B_B02A_RESULT.json")]
        for path,key in zip(paths,("frozen","acceptance","compact")):
            require(audit.pinned(path.read_bytes(),source[key]),"actual source "+key+" bytes differ")
        accepted,compact = read(paths[1]),read(paths[2])
        require(accepted["contract_id"] == compact["contract_id"] == source["source_contract_id"]
                and accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS" and compact["status"] == "COMPLETE"
                and accepted["compact_result"] == source["compact"] and source["archive"] == compact["archive"],"actual accepted source identity differs")
        members = stream_archive(source["archive"],accepted["uploaded"],remote_dir,16*1024**2)
        actual_rows = {r["id"]:r for r in compact["endpoint_doses"]}
        for endpoint in source["readouts"]:
            eid = endpoint["id"].split('-parent1000')[0].split('-constant1500')[0].split('-lower_rate1500')[0]
            row = actual_rows[eid]
            step = 1000 if endpoint["recipe"] == "parent1000" else 1500
            point, = [p for p in row["dose_points"] if p["cumulative_updates"] == step]
            require(point["raw_arrays"] == endpoint["raw_arrays"] and point["fit"] == endpoint["fit"]
                    and row["seed"] == endpoint["seed"],"fixed historical readout point changed")
            body = members[endpoint["raw_arrays"]["path"]]
            require(audit.pinned(body,endpoint["raw_arrays"]),"actual source NPZ bytes differ")
            with np.load(io.BytesIO(body),allow_pickle=False) as source_npz:
                values = {k:source_npz[k] for k in source_npz.files}
            rows.append((endpoint,values))
    return rows


def check_arrays(compact,body,sources):
    require(audit.pinned(body,compact["raw_arrays"]),"CPU raw motion output differs")
    with np.load(io.BytesIO(body),allow_pickle=False) as archive:
        values = {k:archive[k] for k in archive.files}
    labels = values["physical_labels_m"]
    require(labels.shape == (1168,6,2) and labels.dtype == np.float32
            and values["physical_predictions_m"].shape == values["absolute_xy_error_mm"].shape == (6,1168,6,2),
            "complete six-readout arrays required")
    identifiers = values["endpoint_id"].tolist()
    require(identifiers == [e["id"] for e,_ in sources] and len(set(identifiers)) == 6,"raw endpoint roster differs")
    for i,(endpoint,raw) in enumerate(sources):
        order = raw["window_indices"]
        require(set(order.tolist()) == set(range(1168)) and len(order) == 1168,"all original window indices required")
        reverse = np.argsort(order)
        for key in ("ancestor","anchor","partition"):
            require(np.array_equal(values[key],raw[key][reverse]),"raw source window identity differs: "+key)
        require(np.array_equal(labels,raw["physical_labels_m"][reverse])
                and np.array_equal(values["physical_predictions_m"][i],raw["physical_predictions_m"][reverse]),
                "CPU readout predictions or actual executed labels differ from accepted source")
        errors = np.abs(raw["physical_predictions_m"]-raw["physical_labels_m"]).astype(np.float64)*1000.
        require(np.array_equal(values["absolute_xy_error_mm"][i],errors[reverse]),"physical residual operation differs")
        for part in ("train","validation"):
            mask = raw["partition"] == part
            require(sha256(raw["normalized_predictions"][mask].astype(np.float32).tobytes()).hexdigest() ==
                    endpoint["fit"]["partitions"][part]["normalized_predictions_sha256"],"accepted normalized prediction hash differs")
    exact = labels.astype(np.float64)
    excursion = np.sqrt(np.square(exact-exact[:,:1]).sum(axis=2)).max(axis=1)*1000.
    strata = np.select((excursion <= 2.,excursion <= 10.),(0,1),default=2)
    require(np.array_equal(strata,values["stratum"]) and np.array_equal(excursion,values["excursion_mm"]),
            "fixed double-precision action excursion strata differ")
    previous = np.zeros((1168,2),dtype=np.float32)
    valid = values["anchor"] > 0
    lookup = {(root,int(anchor)):i for i,(root,anchor) in enumerate(zip(values["ancestor"],values["anchor"]))}
    require(len(lookup) == 1168,"duplicate ancestor/anchor window")
    for i in np.flatnonzero(valid):
        prior = lookup[values["ancestor"][i],int(values["anchor"][i])-6]
        previous[i] = labels[prior,-1]
    require(np.array_equal(previous,values["previous_teacher_target_m"]) and np.array_equal(valid,values["baseline_valid"])
            and int(valid.sum()) == 1140 and int((~valid).sum()) == 28,"teacher-forced previous-target baseline/missingness differs")
    summaries = []
    baseline_errors = np.abs(labels-previous[:,None]).astype(np.float64)*1000.
    for i,(endpoint,_) in enumerate(sources):
        errors = values["absolute_xy_error_mm"][i]
        cells = []
        for part in ("train","validation"):
            for level,name in enumerate(("excursion_le_2mm","excursion_gt_2_le_10mm","excursion_gt_10mm")):
                mask = (values["partition"] == part) & (strata == level)
                usable = mask & valid
                cells.append(dict(partition=part,stratum=name,windows=int(mask.sum()),ancestors=len(set(values["ancestor"][mask].tolist())),
                    physical_xy_mae_mm=float(errors[mask].mean()) if mask.any() else None,
                    held_previous_teacher_target_windows=int(usable.sum()),
                    held_previous_teacher_target_mae_mm=float(baseline_errors[usable].mean()) if usable.any() else None,
                    model_mae_on_same_baseline_subset_mm=float(errors[usable].mean()) if usable.any() else None))
        summary = dict(id=endpoint["id"],seed=endpoint["seed"],recipe=endpoint["recipe"],cells=cells,
            per_ancestor={root:dict(windows=int((values["ancestor"]==root).sum()),physical_xy_mae_mm=float(errors[values["ancestor"]==root].mean()))
                          for root in sorted(set(values["ancestor"].tolist()))})
        summaries.append(summary)
    require(compact["readouts"] == summaries,"CPU summary differs from independently recomputed raw values")
    comparisons = []
    for seed in (954111001,954111002):
        by_recipe = {r["recipe"]:r for r in summaries if r["seed"] == seed}
        for cell in range(6):
            first = by_recipe["parent1000"]["cells"][cell]
            comparisons.append(dict(seed=seed,partition=first["partition"],stratum=first["stratum"],windows=first["windows"],
                parent_mae_mm=first["physical_xy_mae_mm"],constant_mae_mm=by_recipe["constant1500"]["cells"][cell]["physical_xy_mae_mm"],
                lower_rate_mae_mm=by_recipe["lower_rate1500"]["cells"][cell]["physical_xy_mae_mm"],
                held_previous_teacher_target_mae_mm=first["held_previous_teacher_target_mae_mm"],
                baseline_subset_windows=first["held_previous_teacher_target_windows"]))
    return dict(unique_windows=1168,cached_readout_windows=7008,baseline_available=1140,baseline_unavailable=28,
                comparisons=comparisons,all_summary_rows_recomputed=True)


def run(runtime,root,remote_dir):
    spec = read(runtime/"CONTRACT_FROZEN.json")
    stage, = spec["shards"]
    compact,members,provenance = native.accepted_archive(runtime,spec,stage,remote_dir,notebook_check)
    require(compact["status"] == "COMPLETE" and compact["pending"] is compact["failure"] is None
            and compact["gpu_enabled"] is False and compact["model_forward_calls"] == 0
            and all(type(v) is int and v == 0 for v in compact["counts"].values())
            and 0 <= compact["elapsed_seconds"] <= stage["active_seconds"],"CPU scientific scope or active cap differs")
    sources = source_predictions(spec,root,remote_dir)
    result = check_arrays(compact,members[compact["raw_arrays"]["path"]],sources)
    return dict(status="CPU_MOTION_ARCHIVE_AUDIT_PASS",contract_id=spec["contract_id"],elapsed_seconds=compact["elapsed_seconds"],
        counts=compact["counts"],archive=provenance,analysis=result,
        audit_execution="Root separately recomputed all strata, prior-target labels and metrics from actual accepted archive bytes; no independent department execution claimed.",
        limitation="Historical action-label strata and teacher-forced comparator only. No native-policy, online-coverage, causal-rate or new-method conclusion.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime",type=Path)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--remote-dir",default="gdrive:doastra-ab-b-20261110")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    result = run(args.runtime,args.root,args.remote_dir)
    with args.output.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps(dict(status=result["status"],elapsed_seconds=result["elapsed_seconds"],analysis=result["analysis"]),indent=2))
