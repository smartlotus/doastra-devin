"""Manual control wrappers using the existing project interpreters and STOP."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import sys

import native_formal_entry as entry


def operate(operation):
    if operation in ("Launch","Resume"):
        entry.configure()
        relay = entry.base.transport.relay_module(entry.ROOT)
        with relay.writer(entry.RUNTIME/"sequence_control"):
            return operate_unlocked(operation)
    return operate_unlocked(operation)


def operate_unlocked(operation):
    entry.configure()
    spec,_ = entry.load()
    runtime = entry.RUNTIME
    sdk = entry.ROOT/".runtime/kaggle_adapter_20261024/venv/Scripts/python.exe"
    stop = runtime/"STOP"
    print("B native calibration:",spec["contract_id"],flush=True)
    print("24episodes / 6sharedroots. Live Windows-to-cloud STOP is unqualified.",flush=True)
    if operation == "Pause":
        if not stop.exists():
            with stop.open("x",encoding="utf8") as stream:
                stream.write("User requested stop of later native submissions at "+datetime.now(timezone.utc).isoformat()+"\n")
        print("Later submissions/publication stopped. A Saved cloud shard continues to its finite boundary.")
        return 0
    if operation == "Resume":
        for stage in spec["shards"]:
            folder = runtime/f"shard_{stage['id']:02d}"
            if (folder/"SAVE_ATTEMPT.json").exists():
                if not (folder/"NATIVE_AUDIT.json").exists():
                    raise RuntimeError("Submitted/uncertain shard must be reconciled before resuming successors")
                entry.accepted_prefix(spec,stage["id"]+1)
        if stop.exists():
            destination = runtime/("STOP_HANDLED_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")+".txt")
            if not stop.resolve().is_relative_to(entry.ROOT.resolve()) or not destination.resolve().is_relative_to(entry.ROOT.resolve()):
                raise ValueError("scoped STOP path escapes workspace")
            stop.rename(destination)
        print("Submission pause handled. Launch explicitly; closed runs are never restarted.")
        return 0
    def invoke(*args):
        return subprocess.run([str(sdk),"-B",str(Path(__file__).with_name("native_formal_entry.py")),*args],cwd=entry.ROOT).returncode
    if operation == "Status":
        return invoke("status")
    for stage in spec["shards"]:
        folder = runtime/f"shard_{stage['id']:02d}"
        if (folder/"NATIVE_AUDIT.json").exists():
            continue
        if operation == "Observe":
            if not (folder/"SAVE_RESPONSE.json").exists():
                print("No Saved shard here; prepared or waiting for free GPU quota.")
                return 0
            return invoke("observe","--shard",str(stage["id"]))
        if (folder/"SAVE_ATTEMPT.json").exists():
            raise RuntimeError("Existing Save intent requires observing the same identity, never resubmission")
        if not (folder/"SHARD_PREPARED.json").exists():
            code = invoke("prepare","--shard",str(stage["id"]))
            if code:
                return code
        return invoke("submit","--shard",str(stage["id"]))
    print("All four audit records exist. Root must verify the aggregate before a scientific completion claim.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("Launch","Status","Observe","Pause","Resume"))
    try:
        raise SystemExit(operate(parser.parse_args().operation))
    except (OSError,ValueError,RuntimeError) as error:
        print(type(error).__name__+": "+str(error),file=sys.stderr)
        raise SystemExit(1)
