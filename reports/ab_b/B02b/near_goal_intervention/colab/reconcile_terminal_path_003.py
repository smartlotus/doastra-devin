"""Deliver the original 003 terminal to its live controller's existing observation path."""
from hashlib import sha256
import json
import time

import operate_native_prefix as operator


def main():
    from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import load_sdk

    load_sdk()
    from colab_cli.state import StateStore

    operator.select_attempt(3)
    run = operator.RUN
    spec = operator.verify_scope()
    provisional = operator.read(run / "WORKER_OPENED.json")
    assignment = operator.read(run / "BINDING.json")
    worker = operator.read(run / "WORKER_PID.json")
    guard = operator.read(run / "guard/OWNER.json")
    session = StateStore(str(run / "private/sessions.json")).get(spec["alias"])
    if session.endpoint != assignment["endpoint"] or session.endpoint != worker["endpoint"]:
        raise ValueError("Original runtime identity differs")
    content = operator.transport.contents(session)
    target = spec["run_id"]
    cutoff = provisional["processing_stop_epoch"] + 70
    original = "content/" + target + "/FINAL.json"
    while time.time() < cutoff:
        if (run / "CONTROLLER_FINAL.json").exists() or operator.lifecycle.process_observation(guard)["status"] != "MATCH":
            return 2
        try:
            source = content._request("GET", original, params={"content": "1"})
        except (FileNotFoundError, RuntimeError):
            time.sleep(min(25, max(0, cutoff-time.time())))
            continue
        raw = source["content"]
        if source["format"] != "text" or not 0 < len(raw) < 64 * 1024:
            raise ValueError("Unexpected compact terminal body")
        value = json.loads(raw)
        if value["terminal"]["contract_id"] != provisional["contract_id"]:
            raise ValueError("Terminal belongs to another computation")
        archive = value["archive"]
        if "sha256" in archive:
            storage = spec["worker_config"]["storage"]
            if archive["file_id"] != storage["id"] or not 0 < archive["bytes"] <= spec["worker_config"]["output_cap_bytes"]:
                raise ValueError("Terminal names an unexpected output archive")
        destination = target + "/FINAL.json"
        try:
            content._request("GET", destination, params={"content": "0"})
        except FileNotFoundError:
            pass
        else:
            raise ValueError("Existing terminal requires independent reconciliation")
        try:
            content._request("GET", target, params={"content": "0"})
        except FileNotFoundError:
            content._request("PUT", target, json_data=dict(type="directory"))
        content._request("PUT", destination, json_data=dict(name="FINAL.json", path=destination,
                                                            type="file", format="text", content=raw))
        accepted = content._request("GET", destination, params={"content": "1"})
        if accepted["content"] != raw:
            raise ValueError("Terminal relay byte readback differs")
        receipt = dict(status="SAME_WORKER_TERMINAL_PATH_RECONCILED", endpoint=session.endpoint,
                       contract_id=provisional["contract_id"], source=original, destination=destination,
                       bytes=len(raw.encode()), sha256=sha256(raw.encode()).hexdigest(),
                       allocation_calls=0, execute_calls=0, observed_epoch=time.time())
        operator.record(run / "TERMINAL_PATH_RECONCILIATION.json", receipt)
        print(json.dumps(receipt))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
