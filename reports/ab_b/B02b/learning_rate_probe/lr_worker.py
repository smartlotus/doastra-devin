"""Two-seed, fixed lower-learning-rate control with no native execution or new data."""
from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import time

import numpy as np


def require(ok,message):
    if not ok:
        raise ValueError(message)


def run(spec,output,env_source,scene,teacher_root,heads_root,deadline):
    import torch
    from .bottleneck_cloud import extract_data,resident_formal_cache,offline_fit,file_proof
    from .bottleneck_model import BottleneckModel
    from .bottleneck_training import restore_trainable
    from .lr_training import continue_endpoint
    from .native_policy import FTE6
    from .qualification import commit,read
    from .supervision_cloud import checkpoint_bytes,validate_payload,check_fit

    started=time.monotonic()
    counts=dict(controls=0,physics_steps=0,teacher_queries=0,teacher_nfe=0,fte_queries=0,
                native_policy_queries=0,resets=0,optimizer_updates=0)
    committed_updates=0
    pending=None
    status,failure="TECHNICAL_UNKNOWN",None
    sources=spec["readout_sources"]
    planned=[(source,endpoint) for source in sources for endpoint in source["endpoints"]]
    require(spec["continuation_learning_rate"] == 3e-5 and bool(spec["matched_constant_control"]),
            "fixed lower rate and immutable matched constant-rate control required")
    require(len(sources)==len(planned)==2 and {endpoint["id"] for _,endpoint in planned}=={"fte256-s1","fte256-s2"}
            and all(endpoint["arm"]=="FTE256" for _,endpoint in planned)
            and {endpoint["seed"] for _,endpoint in planned}=={954111001,954111002},"fixed two-reference-seed roster required")
    require(spec["limits"]==dict(counts,optimizer_updates=1000),"fixed zero-native/1000-new-update budget required")
    endpoint_doses=[]

    def guard():
        if time.monotonic()>=deadline or (output/"STOP.json").exists():
            raise TimeoutError("learning-rate probe STOP/deadline")

    def ledger():
        commit(output/"LEDGER.json",dict(contract_id=spec["contract_id"],counts=counts.copy(),pending=pending,
            committed_optimizer_updates=committed_updates,
            semantics="optimizer_updates counts attempts reserved before forward; committed counts completed optimizer steps; checkpoints mark durable state"))

    def persist():
        completed={row["id"] for row in endpoint_doses if row["status"]=="COMPLETE"}
        result=dict(contract_id=spec["contract_id"],shard=spec.get("active_shard",1),diagnostic_type="historical_learning_rate_probe",
            status=status,counts=counts.copy(),committed_optimizer_updates=committed_updates,
            learning_rate=3e-5,matched_constant_control=spec["matched_constant_control"],
            additional_presentations=committed_updates*16,endpoint_doses=endpoint_doses,
            unknown_endpoints=[dict(id=endpoint["id"],status="UNKNOWN") for _,endpoint in planned if endpoint["id"] not in completed],
            episodes=[],samples=[],pending=pending,automatic_replay=False,failure=failure,
            elapsed_seconds=time.monotonic()-started,
            fixed_readouts=[1000,1250,1500],decision_dose=1500,
            scientific_scope="Two-seed lower-learning-rate control at matched additional dose; no new closed-loop outcome, online coverage or generalization claim.")
        ledger()
        commit(output/"SHARD_RESULT.json",result)
        return result

    persist()
    try:
        guard()
        require(torch.cuda.is_available() and torch.cuda.get_device_name(0)=="Tesla T4","exact accepted T4 required")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        reference=FTE6(teacher_root,heads_root,spec["teacher_files"],spec["head_files"],6101,"cuda:0",
            teacher_encoder_tensor_sha=spec["encoder_tensor_sha256"])
        manifests=[path for path in Path("/kaggle/input").rglob("AB_B_BOTTLENECK_INPUT.json")
                   if file_proof(path)["sha256"]==spec["input_manifest_sha256"]]
        require(len(manifests)==1,"exact historical manifest missing or ambiguous")
        manifest_path,=manifests
        manifest=read(manifest_path)
        statistics_path=manifest_path.parent/"ACTION_STATS.json"
        require(file_proof(statistics_path)==manifest["action_stats"],"training-only statistics pin differs")
        statistics=read(statistics_path)["action"]
        minimum=np.asarray(statistics["min"],dtype=np.float32)
        span=np.asarray(statistics["max"],dtype=np.float32)-minimum
        require(np.array_equal(minimum,reference.minimum) and np.array_equal(span,reference.span),"normalization differs")
        hook=reference.model.rgb_encoder.backbone.register_forward_pre_hook(lambda *_:guard())
        try:
            data,train,diagnostic,_,extracted=extract_data(reference,manifest,manifest_path.parent,output,deadline)
        finally:
            hook.remove()
        expected=spec["expected_feature_extraction"]
        require(all(extracted[key]==value for key,value in expected.items() if key!="roots_anchors_sha256")
                and sha256(json.dumps(list(zip(extracted["roots"],extracted["anchors"])),separators=(",",":")).encode()).hexdigest()
                ==expected["roots_anchors_sha256"],"qualified feature receipt differs")
        data=resident_formal_cache(data,reference.device,output,deadline)
        archives=list(Path("/kaggle/input").rglob("AB_B_B02A_NATIVE.tar"))
        order=np.asarray(train+diagnostic,dtype=np.int64)

        def readout(model,endpoint,cumulative,checkpoint):
            captured,physical_predictions=[],[]
            original=model.forward_cached
            def capture(features,states):
                predictions=original(features,states)
                physical=(predictions+1)/2*model.span+model.minimum
                captured.append(predictions.detach().float().cpu().contiguous().numpy())
                physical_predictions.append(physical.detach().float().cpu().contiguous().numpy())
                return predictions
            model.forward_cached=capture
            try:
                fit=offline_fit(model,data,train,guard,batch_size=16)
            finally:
                model.forward_cached=original
            if cumulative==1000:
                check_fit(fit,endpoint["final_fit"])
            predictions=np.concatenate(captured)
            physical=np.concatenate(physical_predictions)
            labels=data["labels"].index_select(0,torch.as_tensor(order,device=data["labels"].device)).cpu().numpy()
            require(predictions.shape==physical.shape==labels.shape==(1168,6,2),"dose readout shape differs")
            signed=physical-labels
            destination=output/f"{endpoint['id']}_DOSE_{cumulative:04d}.npz"
            guard()
            with destination.open("xb") as stream:
                np.savez_compressed(stream,window_indices=order,ancestor=np.asarray(extracted["roots"])[order],
                    anchor=np.asarray(extracted["anchors"],dtype=np.int64)[order],
                    partition=np.asarray(["train"]*len(train)+["validation"]*len(diagnostic)),
                    normalized_predictions=predictions,physical_predictions_m=physical,physical_labels_m=labels,
                    signed_xy_error_m=signed,absolute_xy_error_mm=np.abs(signed).astype(np.float64)*1000)
            return dict(cumulative_updates=cumulative,child_updates=cumulative-1000,fit=fit,
                        checkpoint=checkpoint,raw_arrays=dict(path=destination.name,**file_proof(destination)))

        for source,endpoint in planned:
            guard()
            parent_archive=source["archive"]
            matches=[]
            for path in archives:
                guard()
                if path.stat().st_size==parent_archive["bytes"] and file_proof(path)=={key:parent_archive[key] for key in ("bytes","sha256")}:
                    matches.append(path)
            require(len(matches)==1,"exact parent archive missing or ambiguous")
            body=checkpoint_bytes(matches[0],parent_archive,endpoint)
            payload=torch.load(io.BytesIO(body),map_location="cpu",weights_only=False)
            validate_payload(payload,source["source_contract_id"],spec["input_manifest_sha256"],endpoint,train)
            model=BottleneckModel(reference,endpoint["arm"],endpoint["seed"])
            restore_trainable(model,payload)
            row=dict(id=endpoint["id"],arm=endpoint["arm"],seed=endpoint["seed"],source_contract_id=source["source_contract_id"],
                     status="UNKNOWN",dose_points=[],training=None)
            endpoint_doses.append(row)
            parent_checkpoint=dict(path=endpoint["training"]["checkpoint_path"],**endpoint["checkpoint"],
                                   schema="ab-b-bottleneck-training-v1",source_contract_id=source["source_contract_id"])
            row["dose_points"].append(readout(model,endpoint,1000,parent_checkpoint))
            persist()
            identity=dict(contract_id=spec["contract_id"],parent_source_contract_id=source["source_contract_id"],
                          input_sha256=spec["input_manifest_sha256"],arm=endpoint["arm"],seed=endpoint["seed"],
                          parent_checkpoint_proof={key:endpoint["checkpoint"][key] for key in ("bytes","sha256")})

            def attempt(next_step):
                nonlocal pending
                require(pending is None and counts["optimizer_updates"]<1000,"dose reservation exceeds fixed budget or pending attempt")
                counts["optimizer_updates"]+=1
                pending=dict(endpoint_id=endpoint["id"],child_step=next_step,operation="optimizer_attempt")
                ledger()

            def update(step):
                nonlocal pending,committed_updates
                require(pending==dict(endpoint_id=endpoint["id"],child_step=step,operation="optimizer_attempt"),"child completed attempt identity differs")
                committed_updates+=1
                pending=None
                ledger()

            def boundary(step,path):
                require(step in (250,500),"unplanned dose boundary")
                checkpoint_path=Path(path)
                checkpoint=dict(path=checkpoint_path.relative_to(output).as_posix(),**file_proof(checkpoint_path),
                                schema="ab-b-lr-child-training-v1",child_step=step,cumulative_step=1000+step)
                row["latest_child_checkpoint"]=checkpoint
                snapshot=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
                transition=output/f"{endpoint['id']}_TRANSITION_{1000+step}.json"
                commit(transition,dict(schema="ab-b-lr-child-transition-v1",learning_rate=3e-5,
                    parent_checkpoint=parent_checkpoint,child_binding=snapshot["binding"],
                    checkpoint=checkpoint,child_step=step,cumulative_step=1000+step,
                    additional_presentations=step*16,status="CHECKPOINT_COMMITTED_READOUT_PENDING"))
                row.setdefault("boundary_transitions",[]).append(dict(path=transition.name,**file_proof(transition)))
                del snapshot
                persist()
                row["dose_points"].append(readout(model,endpoint,1000+step,checkpoint))
                persist()
                print(json.dumps(dict(event="training_boundary",endpoint=endpoint["id"],child_updates=step,
                                      cumulative_updates=1000+step,optimizer_attempts=counts["optimizer_updates"],
                                      committed_updates=committed_updates)),flush=True)

            training=continue_endpoint(model,data,train,body,identity,output/"child_checkpoints"/endpoint["id"],
                expected_parent_updates=1000,total_additional_updates=500,checkpoint_every=250,
                stop_path=output/"STOP.json",deadline=deadline,on_attempt=attempt,on_update=update,on_boundary=boundary)
            if training["checkpoint_path"]:
                training["checkpoint_path"]=Path(training["checkpoint_path"]).relative_to(output).as_posix()
            row["training"]=training
            transition=output/f"{endpoint['id']}_TRANSITION.json"
            commit(transition,dict(schema="ab-b-lr-child-transition-v1",learning_rate=3e-5,
                                  parent_checkpoint=parent_checkpoint,child_binding=training["child_binding"],
                                  child_step=training["child_step"],cumulative_step=training["cumulative_step"],
                                  additional_presentations=training["additional_presentations"],status=training["status"]))
            row["transition_receipt"]=dict(path=transition.name,**file_proof(transition))
            if training["status"]!="COMPLETE":
                status="PAUSED"
                break
            require([point["cumulative_updates"] for point in row["dose_points"]]==[1000,1250,1500],"fixed dose point inventory differs")
            row["status"]="COMPLETE"
            persist()
            del model,payload,body
            torch.cuda.empty_cache()
        else:
            guard()
            require(counts["optimizer_updates"]==committed_updates==1000 and pending is None,"complete dose budget mismatch")
            status="COMPLETE"
    except Exception as error:
        status="PAUSED" if isinstance(error,TimeoutError) else "TECHNICAL_UNKNOWN"
        failure=dict(type=type(error).__name__,message=str(error))
    return persist()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("spec","output","env_source","scene","teacher","heads"):
        cli.add_argument(name,type=Path)
    cli.add_argument("deadline",type=float)
    args=cli.parse_args()
    spec=json.loads(args.spec.read_bytes())
    require(spec["execution_enabled"] is True,"frozen enabled dose contract required")
    args.output.mkdir(exist_ok=False)
    result=run(spec,args.output,args.env_source,args.scene,args.teacher,args.heads,args.deadline)
    print(json.dumps(dict(status=result["status"],counts=result["counts"])),flush=True)
