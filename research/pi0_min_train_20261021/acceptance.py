"""Original-owner acceptance/count interface for E; no model imports or VM calls."""
import argparse
from collections import Counter
import json
from pathlib import Path
from .core import read,sha,write

EXPECTED={"model_construction_entered":2,"model_construction_returned":2,
    "strict_pretrained_loading_entered":2,"strict_pretrained_loading_returned":2,
    "training_forward_entered":4,"training_forward_returned":4,
    "backward_entered":4,"backward_returned":4,
    "optimizer_step_entered":4,"optimizer_step_returned":4}


def counts(root):
    root=Path(root);values=Counter();malformed=[]
    for phase in ("main","replay"):
        path=root/(phase+"_CALLS.jsonl")
        if not path.exists():continue
        for index,line in enumerate(path.read_text().splitlines()):
            try:
                row=json.loads(line)
                if row["phase"]!=phase:raise ValueError("phase mismatch")
                values[row["event"]]+=1
            except (ValueError,KeyError,TypeError):malformed.append(dict(file=path.name,line=index+1))
    result={key:values[key] for key in EXPECTED}
    result["malformed_journal_lines"]=malformed
    return result


def accept(root):
    root=Path(root);actual=counts(root)
    if actual["malformed_journal_lines"] or any(actual[k]!=n for k,n in EXPECTED.items()):
        raise ValueError({"actual_call_counts":actual,"expected":EXPECTED})
    for phase,n,status in (("main",3,"MAIN_3_UPDATES_COMPLETE"),("replay",1,"REPLAY_1_UPDATE_COMPLETE")):
        if read(root/(phase+"_EXIT.json"))!={"exit_code":0,"process_exited":True}:
            raise ValueError("Exact scientific child did not exit successfully: "+phase)
        result=read(root/("RESULT_"+phase+".json"))
        if result["status"]!=status or result["actual_optimizer_updates"]!=n or result["actual_training_forwards"]!=n:
            raise ValueError("Actual phase work differs: "+phase)
        loaded=read(root/("LOADING_"+phase+".json"))
        if loaded["strict"] is not True or loaded["all_values_checked"] is not True or loaded["pretrained_source_key_count"]!=777:
            raise ValueError("Actual full pi0 loading proof missing")
        if loaded["weight_sha256"]!=read(root/"ASSET_REVISIONS.json")["weight_sha256"]:
            raise ValueError("Official pretrained identity differs")
    loop=read(root/"LOOP_RESULT.json")
    if (loop["status"]!="SAME_VM_3_PLUS_1_REPLAY_PASS_PENDING_FINAL_PERSISTENCE_AND_RELEASE"
            or loop["optimizer_updates"]!=4 or loop["training_forwards"]!=4 or loop["model_loads"]!=2
            or loop["same_vm_new_process_restore"] is not True):
        raise ValueError("Original complete-state replay comparison did not pass")
    receipts={}
    for name in ("step0","step2","step3","replay_step3"):
        path=root/"checkpoints"/(name+".pt");r=read(root/"receipts"/(name+".json"));p=r["provider"]
        if (not r["safe_optimizer_boundary"] or path.stat().st_size!=r["bytes"] or sha(path)!=r["sha256"]
                or p["sha256"]!=r["sha256"] or p["bytes"]!=r["bytes"] or p["line"]!="pi0"
                or p["tier"]!="PROVIDER_API_FULL_BYTE_SHA256_READBACK" or not p["file_id"]):
            raise ValueError("Complete checkpoint provider evidence differs: "+name)
        receipts[name]=p
    return dict(status="PI0_SCIENCE_CHILD_PASS_PENDING_EXTERNAL_FINAL_READBACK_AND_RELEASE",
        actual_call_counts=actual,actual_optimizer_updates=4,actual_model_loads=2,
        checkpoint_provider_receipts=receipts,formal_updates=0,native_rollouts=0,
        contract_sha256=sha(root/"CONTRACT.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("counts","accept"));p.add_argument("--root",required=True);p.add_argument("--output")
    a=p.parse_args();result=counts(a.root) if a.command=="counts" else accept(a.root)
    if a.output:write(a.output,result)
    print(json.dumps(result))
