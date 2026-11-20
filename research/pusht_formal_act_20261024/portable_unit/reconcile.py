"""GET-only reconciliation of an explicit run's uncertain checkpoint publication."""
import argparse
from pathlib import Path
from .manifest import atomic, read, verify
from .checkpoint_store import receipt_metadata
from .formal_identity import contract
from .provider_persistence import Publisher


def reconcile(root, run_dir):
    root, run_dir = Path(root), Path(run_dir).resolve()
    manifest = verify(root)
    cfg = contract(root, manifest)
    if (run_dir / "OWNER.json").exists():
        raise ValueError("Run owner still exists; reconcile only after actual owner exit")
    status, run = read(run_dir / "STATUS.json"), read(run_dir / "RUN.json")
    if status.get("event") != "PERSISTENCE_UNKNOWN":
        raise ValueError("Only an explicit persistence-unknown run can be reconciled")
    if run["training_contract_id"] != cfg["contract_id"]:
        raise ValueError("Frozen run contract differs")
    receipt = Path(status["last_committed_receipt"]).resolve()
    if receipt.parent != run_dir / "checkpoints":
        raise ValueError("Receipt belongs to another run")
    local = receipt_metadata(receipt, run["identity"])
    publisher = Publisher.from_manifest(root, manifest)
    provider = publisher.reconcile_checkpoint(receipt, run_dir / "RUN.json")
    result = dict(event="PAUSED" if run["mode_family"] == "formal" else "QUALIFICATION_RECONCILED_STOPPED",
        step=local["step"], receipt=str(receipt), provider_receipt=str(provider),
        previous_event="PERSISTENCE_UNKNOWN", reconciliation="GET_ONLY_ORIGINAL_STABLE_ID",
        qualification_replay_authorized=False)
    atomic(run_dir / "RECONCILIATION.json", result)
    atomic(run_dir / "STATUS.json", result, replace=True)
    return result


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(reconcile(args.root, args.run), indent=2))
