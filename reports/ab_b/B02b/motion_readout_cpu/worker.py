"""CPU-only descriptive audit of already archived predictions and executed labels."""
from hashlib import sha256
from datetime import datetime,timezone
import io
import json
from pathlib import Path
import signal
import tarfile
import time

import numpy as np


def require(condition,message):
    if not condition:
        raise ValueError(message)


def proof(body):
    return dict(bytes=len(body),sha256=sha256(body).hexdigest())


def write(path,value):
    with path.open("x",encoding="utf8") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write("\n")


def stratify(labels):
    """Fixed future-label diagnostic, never a learner feature or policy."""
    exact = labels.astype(np.float64)
    excursion = np.linalg.norm(exact-exact[:,:1],axis=2).max(axis=1)*1000.
    bins = np.where(excursion <= 2.,0,np.where(excursion <= 10.,1,2)).astype(np.int64)
    return excursion,bins


def source_arrays(spec,guard):
    paths = list(Path("/kaggle/input").rglob("AB_B_BOTTLENECK_INPUT.json"))
    paths = [p for p in paths if sha256(p.read_bytes()).hexdigest() == spec["input_manifest_sha256"]]
    require(len(paths) == 1,"historical action manifest missing or ambiguous")
    path, = paths
    manifest = json.loads(path.read_bytes())
    labels,previous,valid,ancestors,anchors,partitions = [],[],[],[],[],[]
    for row in manifest["episodes"]:
        guard()
        # Only actions are read: no RGB, encoder feature or model execution.
        with np.load(path.parent/row["file"],allow_pickle=False) as archive:
            actions = np.asarray(archive["action_xy"],dtype=np.float32)
        target = actions[:row["h6_windows"]*6].reshape(-1,6,2)
        require(sha256(target.tobytes()).hexdigest() == row["executed_h6_label_sha256"],"actual executed H6 labels differ")
        for i,anchor in enumerate(range(0,row["h6_windows"]*6,6)):
            labels.append(target[i]);previous.append(actions[anchor-1] if anchor else np.zeros(2,dtype=np.float32))
            valid.append(anchor > 0);ancestors.append(row["ancestor"]);anchors.append(anchor);partitions.append(row["partition"])
    labels = np.stack(labels)
    require(labels.shape == (1168,6,2) and partitions.count("train") == 945 and partitions.count("validation") == 223,
            "all945/223 action windows required")
    return dict(labels=labels,previous=np.stack(previous),baseline_valid=np.asarray(valid),ancestor=np.asarray(ancestors),
                anchor=np.asarray(anchors,dtype=np.int64),partition=np.asarray(partitions))


def pinned_members(source,guard):
    archive = source["archive"]
    matches = []
    for path in Path("/kaggle/input").rglob(archive["name"]):
        guard()
        if path.stat().st_size == archive["bytes"]:
            with path.open("rb") as stream:
                digest = sha256()
                for chunk in iter(lambda:stream.read(1024**2),b""):
                    guard();digest.update(chunk)
            if digest.hexdigest() == archive["sha256"]:
                matches.append(path)
    require(len(matches) == 1,"exact prior prediction archive missing or ambiguous")
    expected = {r["path"]:r for r in archive["members"]}
    require(len(expected) == len(archive["members"]),"duplicate source member inventory")
    wanted = {r["raw_arrays"]["path"] for r in source["readouts"]}
    selected,found = {},set()
    with tarfile.open(matches[0],"r:") as tar:
        for member in tar:
            guard()
            require(member.isfile() and member.name in expected and member.name not in found,"unexpected source member")
            body = tar.extractfile(member).read()
            require(proof(body) == {k:expected[member.name][k] for k in ("bytes","sha256")},"prior source member bytes differ")
            found.add(member.name)
            if member.name in wanted:
                selected[member.name] = body
    require(found == set(expected) and set(selected) == wanted,"source inventory or selected predictions incomplete")
    return selected


def cells(errors,data,bins):
    result = []
    for part in ("train","validation"):
        for level,name in enumerate(("excursion_le_2mm","excursion_gt_2_le_10mm","excursion_gt_10mm")):
            mask = (data["partition"] == part) & (bins == level)
            n = int(mask.sum())
            usable = mask & data["baseline_valid"]
            baseline = np.abs(data["labels"]-data["previous"][:,None]).astype(np.float64)*1000.
            result.append(dict(partition=part,stratum=name,windows=n,ancestors=len(set(data["ancestor"][mask].tolist())),
                physical_xy_mae_mm=float(errors[mask].mean()) if n else None,
                held_previous_teacher_target_windows=int(usable.sum()),
                held_previous_teacher_target_mae_mm=float(baseline[usable].mean()) if usable.any() else None,
                model_mae_on_same_baseline_subset_mm=float(errors[usable].mean()) if usable.any() else None))
    return result


def run(spec,output,deadline):
    def guard():
        if time.monotonic() >= deadline or (output/"STOP.json").exists():
            raise TimeoutError("CPU motion readout finite boundary")
    data = source_arrays(spec,guard)
    excursion,bins = stratify(data["labels"])
    rows,all_errors,all_predictions = [],[],[]
    for source in spec["prediction_sources"]:
        members = pinned_members(source,guard)
        for endpoint in source["readouts"]:
            guard()
            body = members[endpoint["raw_arrays"]["path"]]
            require(proof(body) == {k:endpoint["raw_arrays"][k] for k in ("bytes","sha256")},"fixed NPZ proof differs")
            with np.load(io.BytesIO(body),allow_pickle=False) as archive:
                values = {k:archive[k] for k in archive.files}
            order = values["window_indices"]
            require(order.shape == (1168,) and len(set(order.tolist())) == 1168 and set(order.tolist()) == set(range(1168)),
                    "all cached window indices required")
            require(np.array_equal(values["ancestor"],data["ancestor"][order]) and np.array_equal(values["anchor"],data["anchor"][order])
                    and np.array_equal(values["partition"],data["partition"][order])
                    and np.array_equal(values["physical_labels_m"],data["labels"][order]),"cached windows differ from actual executed labels")
            errors = np.abs(values["physical_predictions_m"]-values["physical_labels_m"]).astype(np.float64)*1000.
            require(np.array_equal(errors,values["absolute_xy_error_mm"]),"raw physical residuals differ")
            for part in ("train","validation"):
                mask = values["partition"] == part
                expected = endpoint["fit"]["partitions"][part]
                predictions = np.asarray(values["normalized_predictions"][mask],dtype=np.float32)
                require(sha256(predictions.tobytes()).hexdigest() == expected["normalized_predictions_sha256"]
                        and np.isclose(errors[mask].sum(),expected["physical_abs_xy_error_sum_mm"],rtol=0,atol=1e-9),
                        "original fixed prediction or physical sum differs")
            inverse = np.argsort(order)
            errors = errors[inverse]
            rows.append(dict(id=endpoint["id"],seed=endpoint["seed"],recipe=endpoint["recipe"],
                             cells=cells(errors,data,bins),
                             per_ancestor={root:dict(windows=int((data["ancestor"]==root).sum()),
                                 physical_xy_mae_mm=float(errors[data["ancestor"]==root].mean())) for root in sorted(set(data["ancestor"].tolist()))}))
            write(output/(endpoint["id"]+"_READOUT.json"),rows[-1])
            all_errors.append(errors)
            all_predictions.append(values["physical_predictions_m"][inverse])
    require(len(rows) == 6 and {(r["seed"],r["recipe"]) for r in rows} ==
            {(s,p) for s in (954111001,954111002) for p in ("parent1000","constant1500","lower_rate1500")},
            "six fixed two-seed readouts required")
    raw = output/"MOTION_READOUT.npz"
    with raw.open("xb") as stream:
        np.savez_compressed(stream,endpoint_id=np.asarray([r["id"] for r in rows]),physical_predictions_m=np.stack(all_predictions),
            absolute_xy_error_mm=np.stack(all_errors),physical_labels_m=data["labels"],previous_teacher_target_m=data["previous"],
            baseline_valid=data["baseline_valid"],excursion_mm=excursion,stratum=bins,ancestor=data["ancestor"],
            anchor=data["anchor"],partition=data["partition"])
    return dict(status="COMPLETE",readouts=rows,raw_arrays=dict(path=raw.name,**proof(raw.read_bytes())),
                unique_windows=1168,cached_readout_windows=7008,baseline_available_windows=int(data["baseline_valid"].sum()),
                baseline_unavailable_anchor0_windows=int((~data["baseline_valid"]).sum()),
                interpretation="Descriptive historical action-label motion strata. Previous teacher target is a teacher-forced comparator, not an admitted online policy. No online coverage, causal learning-rate effect or native improvement claim.")


def cloud_job(spec):
    started = time.monotonic()
    output = Path("/kaggle/working/MOTION_READOUT_EVIDENCE")
    output.mkdir(exist_ok=False)
    counts = dict(controls=0,physics_steps=0,teacher_queries=0,teacher_nfe=0,fte_queries=0,resets=0,optimizer_updates=0)
    def timeout(*_):
        raise TimeoutError("CPU motion readout wall cap")
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(spec["shards"][0]["active_seconds"])
    failure = None
    try:
        require(datetime.now(timezone.utc) < datetime.fromisoformat(spec["latest_compute_start_utc"]),"CPU start window expired")
        result = run(spec,output,started+spec["shards"][0]["active_seconds"])
    except Exception as error:
        failure = dict(type=type(error).__name__,message=str(error))
        result = dict(status="INCOMPLETE",readouts=[json.loads(p.read_bytes()) for p in sorted(output.glob("*_READOUT.json"))])
    finally:
        signal.alarm(60)
    result.update(contract_id=spec["contract_id"],shard=1,diagnostic_type="historical_action_motion_readout",counts=counts,
                  episodes=[],samples=[],pending=None,failure=failure,automatic_replay=False,
                  elapsed_seconds=time.monotonic()-started,numpy_version=np.__version__,gpu_enabled=False,model_forward_calls=0)
    write(output/"TERMINAL.json",result)
    files = sorted(p for p in output.iterdir() if p.is_file())
    members = [dict(path=p.name,**proof(p.read_bytes())) for p in files]
    require(sum(512+((m["bytes"]+511)//512)*512 for m in members)+10240 <= spec["shards"][0]["archive_cap_bytes"],"CPU output cap exceeded")
    archive = Path("/kaggle/working/AB_B_B02A_NATIVE.tar")
    with tarfile.open(archive,"x",format=tarfile.USTAR_FORMAT) as tar:
        for path in files:
            tar.add(path,arcname=path.name,recursive=False)
    result["archive"] = dict(name=archive.name,**proof(archive.read_bytes()),members=members)
    write(Path("/kaggle/working/AB_B_B02A_RESULT.json"),result)
    signal.alarm(0)
