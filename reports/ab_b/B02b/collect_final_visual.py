"""Collect the existing final visual Save without enabling compute submission."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2]
ROOT = TASK.parents[1]
RUNTIME = ROOT / ".runtime/ab_b_local_20261110/bottleneck_remaining_visual_001"
CONTRACT_ID = "e62b2f8c367645a6a7a68398370ab09d5c902e407c9924c9a3923b666e9e2f5a"
sys.path[:0] = [str(ROOT), str(TASK / "research/ab_b"),
                str(ROOT / ".runtime/ops_ab_b/research/ab_b")]
import bottleneck_contract as contract


def collect(operation):
    proxy = os.environ.get("AB_B_KAGGLE_PROXY", "http://127.0.0.1:1089")
    for variable in ("HTTP_PROXY", "HTTPS_PROXY", "AB_B_DRIVE_PROXY"):
        os.environ.setdefault(variable, proxy)
    contract.configure("formal")
    contract.RUNTIME = RUNTIME.relative_to(ROOT)
    contract.transport.B02A = contract.RUNTIME
    contract.transport.shard_ref = lambda spec, shard: spec["cloud_ref"]
    spec = json.loads((RUNTIME / "CONTRACT_FROZEN.json").read_bytes())
    if spec["contract_id"] != CONTRACT_ID:
        raise ValueError("final visual contract identity differs")
    target = RUNTIME / "shard_03"
    relay = contract.transport.relay_module(ROOT)
    with relay.writer(RUNTIME / "control_shard_03"):
        if operation == "publish":
            return contract.transport.publish_shard(ROOT, spec, 3, target, True)
        return contract.transport.observe_shard(ROOT, spec, 3, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("publish", "observe"))
    print(json.dumps(collect(parser.parse_args().operation), indent=2))
