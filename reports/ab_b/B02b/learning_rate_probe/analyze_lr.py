"""Independent, bounded RAM-only Drive audit of the frozen matched lower-learning-rate probe."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "supervision_readout"))
import analyze_readout as prior

audit = prior.audit
require = audit.require
read = prior.read
CONTRACT = "107f4c9db5258cdd62e6e3b09bb4beeaf44db7f058dbe79be3636d0afca778ca"


def contract_digest(spec):
    body = json.dumps({k:v for k,v in spec.items() if k != "contract_id"}, sort_keys=True,
                      separators=(",", ":")).encode()
    require(sha256(body).hexdigest() == spec["contract_id"], "frozen contract digest differs")


def parents(spec, runtime):
    """Validate actual matrix and prior accepted audit bytes, then exact subset."""
    contract_path = runtime.parent / "supervision_readout_001/CONTRACT_FROZEN.json"
    audit_path = HERE.parent / "supervision_readout/READOUT_INDEPENDENT_001.json"
    binding_path = HERE.parent / "supervision_readout/READOUT_PARENT_BINDING_001.json"
    for path, key in ((contract_path,"contract"), (audit_path,"audit"), (binding_path,"binding")):
        require(audit.pinned(path.read_bytes(), spec["parent_readout"][key]), "prior readout bytes differ: "+key)
    old, accepted, binding = read(contract_path), read(audit_path), read(binding_path)
    contract_digest(old)
    require(old["contract_id"] == accepted["contract_id"] == binding["contract_id"] == spec["parent_readout"]["contract_id"]
            and accepted["status"] == "HISTORICAL_SUPERVISION_READOUT_INDEPENDENT_PASS"
            and binding["status"] == "PARENT_BINDING_PASS"
            and binding["spec_proof"] == spec["parent_readout"]["contract"]
            and binding["prior_drive_audit_proof"] == spec["parent_readout"]["audit"], "prior acceptance binding differs")
    parent_check = prior.check_parent(old)
    require(spec["parent_matrix_proof"] == old["parent_matrix_proof"] == parent_check["parent_matrix_proof"],
            "actual parent matrix pin differs")
    expected = [dict(source, endpoints=[e for e in source["endpoints"] if e["arm"] == "FTE256"])
                for source in old["readout_sources"] if any(e["arm"] == "FTE256" for e in source["endpoints"])]
    require(spec["readout_sources"] == expected and len(expected) == 2
            and [(e["id"],e["seed"]) for s in expected for e in s["endpoints"]]
            == [("fte256-s1",954111001),("fte256-s2",954111002)], "two exact original parents differ")
    matrix = read(HERE.parent / "FULL_MATRIX_001.json")
    rngs = {e["id"]:e["checkpoint_rng"] for s in matrix["matrix_shards"] for e in s["endpoints"]}
    return parent_check, rngs


def matched_control(spec, runtime):
    """Reuse only the actual accepted fixed1500 control, bound by four byte pins."""
    folder = runtime.parent / "dose_probe_001"
    documents = {"contract":folder / "CONTRACT_FROZEN.json",
        "audit":HERE.parent / "dose_probe/DOSE_INDEPENDENT_001.json",
        "acceptance":folder / "shard_01/ARCHIVE_ACCEPTANCE.json",
        "compact":folder / "shard_01/drive_relay/AB_B_B02A_RESULT.json"}
    binding = spec["matched_constant_control"]
    for name,path in documents.items():
        require(audit.pinned(path.read_bytes(),binding[name]),"actual constant control bytes differ: "+name)
    old,verified,accepted,compact = (read(documents[k]) for k in ("contract","audit","acceptance","compact"))
    contract_digest(old)
    require(binding["contract_id"] == "d362a393daa38a04bb5d1bba0a1e491215512a856c6de2e34e93f02c5886b791"
            and all(d["contract_id"] == binding["contract_id"] for d in (old,verified,accepted,compact))
            and verified["status"] == "DESCENDANT_DOSE_INDEPENDENT_PASS"
            and verified["contract_proof"] == binding["contract"]
            and verified["compact_proof"] == accepted["compact_result"] == binding["compact"]
            and accepted["status"] == "B02A_SHARD_ARCHIVED" and accepted["shard"] == compact["shard"] == 1
            and accepted["provider_readback"] == accepted["uploaded"]["provider_readback"] == "FULL_BYTE_SHA256_PASS"
            and verified["compute"] == accepted["compute"]
            and verified["drive_file_id"] == accepted["uploaded"]["file_id"]
            and all(verified["archive"][k] == compact["archive"][k] == accepted["uploaded"][k] for k in ("bytes","sha256")),
            "constant control archive/audit acceptance chain differs")
    require(spec["readout_sources"] == old["readout_sources"]
            and spec["parent_readout"] == old["parent_readout"]
            and spec["input_manifest_sha256"] == old["input_manifest_sha256"]
            and spec["expected_feature_extraction"] == old["expected_feature_extraction"]
            and spec["limits"] == old["limits"] and spec["dose"] == dict(old["dose"],parent_learning_rate=3e-4,child_learning_rate=3e-5),
            "candidate/control original parents, ordered input or dose differ")
    shared = set(old["sources_sha256"]) - {"dose_training.py","dose_cloud.py"}
    require(set(spec["sources_sha256"]) == shared | {"lr_training.py","lr_cloud.py"}
            and all(spec["sources_sha256"][k] == old["sources_sha256"][k] for k in shared),
            "matched production/model/feature source differs")
    require(compact["status"] == "COMPLETE" and compact["counts"] == old["limits"]
            and compact["committed_optimizer_updates"] == verified["committed_optimizer_updates"] == 1000
            and compact["additional_presentations"] == verified["additional_presentations"] == 16000
            and compact["unknown_endpoints"] == [] and compact["pending"] is compact["failure"] is None,
            "constant control complete dose differs")
    raw = {r["id"]:r for r in compact["endpoint_doses"]}
    require(len(raw) == len(compact["endpoint_doses"]) == len(verified["endpoint_doses"]) == 2,
            "constant control endpoint inventory differs")
    endpoints = []
    for row in verified["endpoint_doses"]:
        other = raw[row["id"]]
        require(row["status"] == other["status"] == "COMPLETE" and row["arm"] == other["arm"] == "FTE256"
                and row["seed"] == other["seed"] and [p["cumulative_updates"] for p in row["dose_points"]] == [1000,1250,1500]
                and [p["cumulative_updates"] for p in other["dose_points"]] == [1000,1250,1500]
                and all(a["fit"] == b["fit"] for a,b in zip(row["dose_points"],other["dose_points"])),
                "constant control must use fixed1500, not a selected intermediate")
        checkpoint = row["child_checkpoints"][-1]["checkpoint"]
        require(checkpoint == other["dose_points"][-1]["checkpoint"]
                and checkpoint["child_step"] == 500 and checkpoint["cumulative_step"] == 1500,
                "constant control final checkpoint differs")
        endpoints.append(dict(id=row["id"],arm=row["arm"],seed=row["seed"],parent_checkpoint=row["parent_checkpoint"],
                              final_fit=row["dose_points"][-1]["fit"],checkpoint=checkpoint))
    require(binding["endpoints"] == endpoints
            and binding["selection"] == "Accepted fixed1500 endpoint, never a best intermediate",
            "frozen matched constant endpoint values differ from actual accepted bytes")
    rngs = {row["id"]:{checkpoint["verification"]["child_step"]:checkpoint["verification"]["rng"]
                       for checkpoint in row["child_checkpoints"]} for row in verified["endpoint_doses"]}
    require(all(set(states) == {250,500} for states in rngs.values()),"matched control RNG boundary inventory differs")
    return binding,rngs


def parent_binding(spec, source, endpoint, train):
    return dict(identity=dict(contract_id=source["source_contract_id"], input_sha256=spec["input_manifest_sha256"],
                             arm=endpoint["arm"],seed=endpoint["seed"]), total_updates=1000,batch_size=16,
                indices_sha256=sha256(train.tobytes()).hexdigest(), optimizer="AdamW",lr=3e-4,
                weight_decay=0.,smooth_l1_beta=.02,grad_clip=10.)


def child_binding(spec, source, endpoint, train):
    return dict(identity=dict(contract_id=spec["contract_id"],parent_source_contract_id=source["source_contract_id"],
        input_sha256=spec["input_manifest_sha256"],arm=endpoint["arm"],seed=endpoint["seed"],
        parent_checkpoint_proof=endpoint["checkpoint"]),parent_binding=parent_binding(spec,source,endpoint,train),
        parent_step=1000,total_additional_updates=500,batch_size=16,checkpoint_every=250,
        indices_sha256=sha256(train.tobytes()).hexdigest(),optimizer="AdamW",lr=3e-5,weight_decay=0.,
        smooth_l1_beta=.02,grad_clip=10.)


def load_checkpoint(body):
    import torch
    numpy_core = getattr(np, "_core", None) or np.core
    reconstruct = numpy_core.multiarray._reconstruct
    allowed = [np.ndarray,np.dtype,type(np.dtype("int64")),reconstruct,
               (reconstruct,"numpy.core.multiarray._reconstruct"),(reconstruct,"numpy._core.multiarray._reconstruct")]
    with torch.serialization.safe_globals(allowed):
        return torch.load(io.BytesIO(body),map_location="cpu",weights_only=True)


def check_child(payload, spec, source, endpoint, train, step, parent_rng):
    import torch
    require(payload["schema"] == "ab-b-lr-child-training-v1"
            and payload["binding"] == child_binding(spec,source,endpoint,train), "explicit child or immutable parent binding differs")
    cumulative = 1000+step
    require(step in (250,500) and payload["step"] == payload["child_step"] == step
            and payload["cumulative_step"] == cumulative and payload["additional_presentations"] == step*16
            and payload["presentations"] == cumulative*16
            and np.isfinite(payload["loss"]) and payload["frozen_fingerprint"] == endpoint["frozen_fingerprint"],
            "child dose or frozen fingerprint differs")
    rng = np.random.default_rng(endpoint["seed"])
    permutation = rng.permutation(train)
    epochs,cursor = divmod(cumulative*16,len(train))
    for _ in range(epochs):
        permutation = rng.permutation(train)
    require(payload["sampler_permutation"].dtype == np.int64
            and np.array_equal(payload["sampler_permutation"],permutation)
            and payload["sampler_cursor"] == cursor and payload["numpy_rng"] == rng.bit_generator.state,
            "child sampler permutation/cursor/numpy RNG differs")
    metadata = audit.rng_metadata(payload)
    require(metadata["cpu"]["shape"] == parent_rng["cpu"]["shape"]
            and [v["shape"] for v in metadata["cuda"]] == [v["shape"] for v in parent_rng["cuda"]],
            "child CPU/all-CUDA RNG topology differs from parent")
    shapes = {f"head.{layer}.{part}":shape for layer,weight,bias in (
        (0,(256,266),(256,)),(1,(256,),(256,)),(3,(256,256),(256,)),
        (4,(256,),(256,)),(6,(12,256),(12,))) for part,shape in (("weight",weight),("bias",bias))}
    parameters = payload["trainable"]
    require(list(parameters) == list(shapes) and all(t.dtype == torch.float32 and tuple(t.shape) == shapes[name]
            and torch.isfinite(t).all().item() for name,t in parameters.items()), "original head parameter inventory differs")
    optimizer = payload["optimizer"]
    require(len(optimizer["param_groups"]) == 1, "child AdamW group inventory differs")
    group, = optimizer["param_groups"]
    ids = group["params"]
    require(len(ids) == len(parameters) == len(set(ids)) and set(optimizer["state"]) == set(ids)
            and group["lr"] == 3e-5 and group["weight_decay"] == 0.
            and group["betas"] == (.9,.999) and group["eps"] == 1e-8
            and group["amsgrad"] is False and group["maximize"] is False, "child AdamW recipe differs")
    for identifier,value in zip(ids,parameters.values()):
        state = optimizer["state"][identifier]
        require(set(state) == {"step","exp_avg","exp_avg_sq"}
                and torch.is_tensor(state["step"]) and state["step"].numel() == 1
                and state["step"].item() == cumulative
                and all(state[k].shape == value.shape and state[k].dtype == value.dtype
                        and torch.isfinite(state[k]).all().item() for k in ("exp_avg","exp_avg_sq"))
                and (state["exp_avg_sq"] >= 0).all().item(), "child AdamW moments/step differ")
    return dict(child_step=step,cumulative_step=cumulative,presentations=cumulative*16,rng=metadata,
                frozen_fingerprint=payload["frozen_fingerprint"],parameters_verified=len(parameters),optimizer="AdamW")


def arrays(body, point, endpoint, manifest, statistics):
    fit = point["fit"]
    order,_,_,_ = prior.window_metadata(manifest)
    indices = dict(train=order[:945],validation=order[945:])
    audit.check_fit(fit,indices)
    if point["cumulative_updates"] == 1000:
        require(prior.no_elapsed(fit) == prior.no_elapsed(endpoint["final_fit"]), "1000 fit differs from immutable parent")
    # Reuse exact label, metadata, normalization, prediction SHA and MAE-sum
    # checks without editing the strict original-parent audit.
    with np.load(io.BytesIO(body),allow_pickle=False) as archive:
        residual = prior.summary(archive["absolute_xy_error_mm"],archive["ancestor"])
    return prior.audit_arrays(body,dict(final_fit=fit),
        dict(final_fit_verified=True,final_fit=fit,residuals=residual),manifest,statistics)


def decide(rows, rule, controls):
    require(rule == dict(primary_cumulative_updates=1500,each_seed_validation_control_ratio_max=.95,
        each_seed_validation_parent_ratio_max=1.,each_seed_train_parent_ratio_max=1.,
        positive="LOWER_RATE_FIT_DEVELOPMENT_SIGNAL_ONLY",otherwise="STOP_SAME_DATA_OPTIMIZER_CALIBRATION",
        unknown="INCOMPLETE_OR_INELIGIBLE",selection="1250 descriptive only; one smaller rate; no best checkpoint or rate search"),
        "frozen lower-rate decision rule differs")
    identities = {("fte256-s1",954111001),("fte256-s2",954111002)}
    if len(rows) != 2 or {(r["id"],r["seed"]) for r in rows} != identities:
        return dict(decision=rule["unknown"],ratios={})
    require(len(controls) == 2 and {(r["id"],r["seed"]) for r in controls} == identities,"matched control roster differs")
    control_map = {r["id"]:r for r in controls}
    ratios = {}
    for row in rows:
        if row["status"] != "COMPLETE" or [p["cumulative_updates"] for p in row["dose_points"]] != [1000,1250,1500]:
            return dict(decision=rule["unknown"],ratios={})
        baseline,_,final = row["dose_points"]
        def mae(fit,partition):
            result = fit["partitions"][partition]["physical_xy_mae_mm"]
            require(np.isfinite(result) and result >= 0,"invalid decision MAE")
            return result
        parent_train,parent_validation = (mae(baseline["fit"],p) for p in ("train","validation"))
        control_validation = mae(control_map[row["id"]]["final_fit"],"validation")
        require(min(parent_train,parent_validation,control_validation) > 0,"nonpositive reference MAE")
        final_validation = mae(final["fit"],"validation")
        ratios[row["id"]] = dict(validation_to_constant1500=final_validation/control_validation,
            validation_to_parent1000=final_validation/parent_validation,
            train_to_parent1000=mae(final["fit"],"train")/parent_train)
    passed = all(v["validation_to_constant1500"] <= .95 and v["validation_to_parent1000"] <= 1.
                 and v["train_to_parent1000"] <= 1. for v in ratios.values())
    return dict(decision=rule["positive"] if passed else rule["otherwise"],ratios=ratios,
        decision_dose=1500,intermediate_dose="1250 descriptive only",
        limitation="Historical fit control only. No native behavior, coverage sufficiency, generalization or new-method claim.")


def accepted_stream(runtime,spec,remote_dir):
    stage, = spec["shards"]
    folder = runtime / "shard_01"
    acceptance = read(folder / "ARCHIVE_ACCEPTANCE.json")
    receipt_body = (folder / "drive_relay/TRANSFER_RECEIPT.json").read_bytes()
    receipt = json.loads(receipt_body)
    compact_body = (folder / "drive_relay/AB_B_B02A_RESULT.json").read_bytes()
    compact = json.loads(compact_body)
    upload,compute,archive = acceptance["uploaded"],acceptance["compute"],compact["archive"]
    require(acceptance["status"] == "B02A_SHARD_ARCHIVED"
            and acceptance["contract_id"] == compact["contract_id"] == spec["contract_id"]
            and acceptance["shard"] == compact["shard"] == 1
            and acceptance["provider_readback"] == receipt["status"] == upload["provider_readback"] == "FULL_BYTE_SHA256_PASS"
            and audit.pinned(receipt_body,acceptance["publication"])
            and audit.pinned(compact_body,acceptance["compact_result"])
            and receipt["compute"] == compute and receipt["uploaded"] == upload
            and all(upload[k] == archive[k] for k in ("bytes","sha256"))
            and PurePosixPath(upload["name"]).name == upload["name"] and "\\" not in upload["name"], "accepted archive chain differs")
    saved = read(folder / "SAVE_RESPONSE.json")
    require(compute["ref"] == spec["cloud_ref"] and compute["kernel_id"] == saved["kernelId"] == 144699046
            and compute["version"] == saved["versionNumber"] == 1
            and saved["ref"] == "/code/"+spec["cloud_ref"]
            and compute["provider_status"] == "COMPLETE" and compute["automatic_replay"] is False
            and compute["run_id"] == f"ab-b-b02a-{spec['contract_id'][:12]}-s01", "unique provider Save differs")
    pins = prior.notebook_proof(folder,compute,spec,stage)
    require(len(pins) == 12 and sha256((folder / "notebook.ipynb").read_bytes()).hexdigest()
            == "4fe2b0b8616132f227466aeeed1a52aaffc0ddf91ee2ed565e8af911603bd5cc",
            "twelve embedded module sources and exact submitted notebook required")
    with subprocess.Popen(["rclone","cat","--contimeout","15s","--timeout","60s","--retries","1",
                           f"{remote_dir.rstrip('/')}/{upload['name']}"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as process:
        try:
            members = audit.archive_members(process.stdout,archive,stage["archive_cap_bytes"])
            require(process.wait() == 0,"Drive RAM byte stream failed")
        finally:
            if process.poll() is None:
                process.kill()
    return compact,compact_body,members,compute,upload,pins


def member(members,pin):
    name = "__".join(PurePosixPath(pin["path"]).parts)
    require(name in members and audit.pinned(members[name],pin),"checkpoint/receipt second pin differs: "+name)
    return members[name]


def reconcile(spec,compact,members,manifest,statistics,parent_rngs,control_rngs):
    terminal = {k:v for k,v in compact.items() if k != "archive"}
    require(json.loads(members["TERMINAL.json"]) == terminal,"archived terminal differs from compact")
    detail_pin = terminal["matrix_detail"]
    require(detail_pin["path"] == "SHARD_RESULT.json" and audit.pinned(members["SHARD_RESULT.json"],detail_pin),"detail second pin differs")
    detail = json.loads(members["SHARD_RESULT.json"])
    require({k:v for k,v in terminal.items() if k not in ("elapsed_seconds","matrix_detail")}
            == {k:v for k,v in detail.items() if k != "elapsed_seconds"},"detail/terminal differ")
    require(terminal["status"] == "COMPLETE" and terminal["diagnostic_type"] == "historical_learning_rate_probe"
            and terminal["contract_id"] == spec["contract_id"] and terminal["shard"] == 1
            and terminal["failure"] is terminal["pending"] is None and terminal["automatic_replay"] is False
            and terminal["unknown_endpoints"] == [] and terminal["episodes"] == terminal["samples"] == []
            and terminal["fixed_readouts"] == [1000,1250,1500] and terminal["decision_dose"] == 1500
            and terminal["counts"] == spec["limits"] and all(type(v) is int for v in terminal["counts"].values())
            and terminal["committed_optimizer_updates"] == 1000 and terminal["additional_presentations"] == 16000
            and 0 <= detail["elapsed_seconds"] <= terminal["elapsed_seconds"] <= 400,"complete bounded dose ledger differs")
    ledger = json.loads(members["LEDGER.json"])
    require(ledger["contract_id"] == spec["contract_id"] and ledger["counts"] == terminal["counts"]
            and ledger["pending"] is None and ledger["committed_optimizer_updates"] == 1000,"attempt/committed ledger differs")
    extracted = json.loads(members["FEATURE_EXTRACTION.json"])
    expected = spec["expected_feature_extraction"]
    require(all(extracted[k] == v for k,v in expected.items() if k != "roots_anchors_sha256")
            and sha256(json.dumps(list(zip(extracted["roots"],extracted["anchors"])),separators=(",",":")).encode()).hexdigest()
            == expected["roots_anchors_sha256"],"qualified feature tensor identity differs")
    order,ancestors,anchors,_ = prior.window_metadata(manifest)
    require(extracted["roots"] == ancestors.tolist() and extracted["anchors"] == anchors.tolist(),"manifest feature metadata differs")
    planned = {e["id"]:(s,e) for s in spec["readout_sources"] for e in s["endpoints"]}
    require(terminal["learning_rate"] == 3e-5 and terminal["matched_constant_control"] == spec["matched_constant_control"],
            "terminal intervention/control binding differs")
    rows = terminal["endpoint_doses"]
    require(len(rows) == len(planned) == 2 and {r["id"] for r in rows} == set(planned),"dose endpoint roster differs")
    expected_npz = {f"{eid}_DOSE_{dose:04d}.npz" for eid in planned for dose in (1000,1250,1500)}
    require({n for n in members if n.endswith(".npz")} == expected_npz,"extra/missing/duplicate dose window readout")
    audited = []
    checkpoint_inventory = set()
    for row in rows:
        source,endpoint = planned[row["id"]]
        require(row["status"] == "COMPLETE" and all(row[k] == endpoint[k] for k in ("arm","seed"))
                and row["source_contract_id"] == source["source_contract_id"]
                and [p["cumulative_updates"] for p in row["dose_points"]] == [1000,1250,1500],"endpoint/fixed dose identity differs")
        expected_parent = dict(path=endpoint["training"]["checkpoint_path"],**endpoint["checkpoint"],
                               schema="ab-b-bottleneck-training-v1",source_contract_id=source["source_contract_id"])
        binding = child_binding(spec,source,endpoint,order[:945])
        points,checkpoints = [],[]
        for point in row["dose_points"]:
            cumulative = point["cumulative_updates"]
            step = cumulative-1000
            require(point["child_updates"] == step,"readout child step differs")
            raw = point["raw_arrays"]
            require(raw["path"] == f"{endpoint['id']}_DOSE_{cumulative:04d}.npz","raw-array dose name differs")
            residual = arrays(member(members,raw),point,endpoint,manifest,statistics)
            checkpoint = point["checkpoint"]
            if step == 0:
                require(checkpoint == expected_parent,"1000 original checkpoint identity differs")
            else:
                path = PurePosixPath(checkpoint["path"])
                require(path.parts[:2] == ("child_checkpoints",endpoint["id"]) and len(path.parts) == 3
                        and path.name.startswith(f"step_{step:06d}_") and path.suffix == ".pt"
                        and checkpoint["schema"] == "ab-b-lr-child-training-v1"
                        and checkpoint["child_step"] == step and checkpoint["cumulative_step"] == cumulative,
                        "child checkpoint path/dose identity differs")
                checkpoint_inventory.add("__".join(path.parts))
                snapshot = load_checkpoint(member(members,checkpoint))
                check = check_child(snapshot,spec,source,endpoint,order[:945],step,parent_rngs[endpoint["id"]])
                require(check["rng"] == control_rngs[endpoint["id"]][step],
                        "candidate/control CPU or all-CUDA RNG stream differs at matched dose")
                transition_pin = row["boundary_transitions"][step//250-1]
                require(transition_pin["path"] == f"{endpoint['id']}_TRANSITION_{cumulative}.json","boundary receipt name differs")
                transition = json.loads(member(members,transition_pin))
                require(transition == dict(schema="ab-b-lr-child-transition-v1",learning_rate=3e-5,parent_checkpoint=expected_parent,child_binding=binding,checkpoint=checkpoint,
                    child_step=step,cumulative_step=cumulative,additional_presentations=step*16,
                    status="CHECKPOINT_COMMITTED_READOUT_PENDING"),"boundary receipt binding differs")
                checkpoints.append(dict(checkpoint=checkpoint,verification=check))
            points.append(dict(cumulative_updates=cumulative,child_updates=step,fit=point["fit"],raw_arrays=raw,residuals=residual))
        require(len(row["boundary_transitions"]) == 2,"boundary receipt roster differs")
        final_checkpoint = row["dose_points"][-1]["checkpoint"]
        require(row["latest_child_checkpoint"] == final_checkpoint,"latest child checkpoint differs")
        training = row["training"]
        require(training == dict(status="COMPLETE",child_step=500,cumulative_step=1500,additional_presentations=8000,
            checkpoint_path=final_checkpoint["path"],parent_checkpoint_proof=endpoint["checkpoint"],child_binding=binding,learning_rate=3e-5),
            "training completion/parent proof differs")
        require(row["transition_receipt"]["path"] == endpoint["id"]+"_TRANSITION.json","final transition name differs")
        require(json.loads(member(members,row["transition_receipt"])) == dict(schema="ab-b-lr-child-transition-v1",learning_rate=3e-5,parent_checkpoint=expected_parent,
            child_binding=binding,child_step=500,cumulative_step=1500,additional_presentations=8000,status="COMPLETE"),
            "final transition receipt differs")
        for pointer,step in (("PREVIOUS",250),("LATEST",500)):
            checkpoint = row["dose_points"][step//250]["checkpoint"]
            name = f"child_checkpoints__{endpoint['id']}__{pointer}.json"
            require(json.loads(members[name]) == dict(path=PurePosixPath(checkpoint["path"]).name,step=step,
                sha256=checkpoint["sha256"]),"child checkpoint pointer differs")
        audited.append(dict(id=row["id"],seed=row["seed"],arm=row["arm"],status="COMPLETE",dose_points=points,
                            child_checkpoints=checkpoints,parent_checkpoint=expected_parent))
    require({n for n in members if n.endswith(".pt")} == checkpoint_inventory,"unexpected child checkpoint inventory")
    return audited,decide(audited,spec["decision_rule"],spec["matched_constant_control"]["endpoints"]),terminal


def run(runtime,manifest_path,remote_dir):
    spec = read(runtime / "CONTRACT_FROZEN.json")
    contract_digest(spec)
    require(spec["contract_id"] == CONTRACT and spec["schema"] == "ab-b-learning-rate-probe-frozen-v1"
            and spec["execution_enabled"] is True and spec["continuation_learning_rate"] == 3e-5 and len(spec["shards"]) == 1
            and spec["shards"][0]["active_seconds"] == 400 and spec["shards"][0]["lease_seconds"] == 460,
            "exact enabled independent dose contract required")
    parent_check,rngs = parents(spec,runtime)
    control_check,control_rngs = matched_control(spec,runtime)
    manifest_body = manifest_path.read_bytes()
    require(sha256(manifest_body).hexdigest() == spec["input_manifest_sha256"],"historical input manifest differs")
    manifest = json.loads(manifest_body)
    stats_body = (manifest_path.parent / "ACTION_STATS.json").read_bytes()
    require(audit.pinned(stats_body,manifest["action_stats"]),"training-only statistics pin differs")
    compact,compact_body,members,compute,upload,pins = accepted_stream(runtime,spec,remote_dir)
    rows,decision,terminal = reconcile(spec,compact,members,manifest,json.loads(stats_body),rngs,control_rngs)
    return dict(status="LOWER_RATE_INDEPENDENT_PASS",contract_id=spec["contract_id"],
        contract_proof=audit.proof((runtime / "CONTRACT_FROZEN.json").read_bytes()),compact_proof=audit.proof(compact_body),
        archive=audit.proof_summary(compact["archive"]),drive_file_id=upload["file_id"],compute=compute,
        embedded_sources_sha256=pins,parent_binding=parent_check,parent_readout=spec["parent_readout"],
        matched_control=control_check,learning_rate=3e-5,
        counts=terminal["counts"],committed_optimizer_updates=1000,additional_presentations=16000,
        elapsed_seconds=terminal["elapsed_seconds"],endpoint_doses=rows,interpretation=decision,
        smooth_l1_verification="GPU receipt bound by prediction SHA; strict physical MAE recomputed. No CPU-tolerance SmoothL1 substitution.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runtime",type=Path)
    cli.add_argument("manifest",type=Path)
    cli.add_argument("--remote-dir",default="gdrive:doastra-ab-b-20261110")
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    failure = None
    try:
        result = run(args.runtime,args.manifest,args.remote_dir)
    except (ValueError,KeyError,FileNotFoundError,IndexError,TypeError) as error:
        failure = error
        result = dict(status="LR_INDEPENDENT_INELIGIBLE",contract_id=CONTRACT,
            interpretation=dict(decision="INCOMPLETE_OR_INELIGIBLE"),
            failure=dict(type=type(error).__name__,message=str(error)),
            limitation="No valid dose conclusion: missing or inconsistent evidence invalidates the decision.")
    with args.output.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    if failure is not None:
        raise SystemExit("Independent learning-rate audit failed: "+str(failure))
